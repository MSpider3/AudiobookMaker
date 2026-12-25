"""
review_report.py
================
One self-contained HTML page about a finished or partly finished book:
what failed, where to listen, and measurements of the final files.

It reads ``generation_progress.json``, the output files, their subtitles and
the kept chunk audio. It loads no model and changes none of them.

Positions come from the subtitle files the run wrote. A line that matches no
cue, or more than one, gets no position.

Run it later with ``python -m audiobook_factory.review_report <folder or progress.json>``.
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import os
import re
import subprocess
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from audiobook_factory import chunk_store
from audiobook_factory.config import _VALID_OUTPUT_FORMATS, AudiobookConfig
from audiobook_factory.filename_sanitizer import _sanitize_base_name, make_safe_filename
from audiobook_factory.narration_quality import continuity, inspect_clip
from audiobook_factory.progress_io import read_progress_file

logger = logging.getLogger(__name__)

_PROGRESS_NAME: str = "generation_progress.json"
_REPORT_SUFFIX: str = " - review.html"
_FILTER: str = "ebur128=peak=true:framelog=verbose"
_LUFS_TOLERANCE: float = 1.0
# Lossy encoding moves peaks a little after mastering.
_PEAK_TOLERANCE_DB: float = 0.5
_WORST_LIMIT: int = 10
# A level at the start of a line, after any "[context @ address]". Tags and titles that
# ffmpeg echoes come after "[info]", so words like "[error]" in them do not match.
_ERROR_LINE = re.compile(r"^(?:\[[^\]\n]* @ [^\]\n]*\] )*\[(?:error|fatal)\]", re.MULTILINE)
_UNSPACED_LANGUAGES: tuple[str, ...] = ("chinese", "japanese", "thai")
_CLIP_REASONS: dict[str, str] = {
    "level_outlier": "much louder or quieter than the rest of the chapter",
    "pitch_outlier": "the voice pitch differs a lot from the rest of the chapter",
    "clipping": "sounds clipped (distorted peaks)",
    "silent": "silent",
    "empty_audio": "no audio",
    "unreadable_audio": "the audio could not be read",
    "nonfinite_audio": "broken audio data",
}
_CUE_TIME = re.compile(r"^(\d+):(\d\d):(\d\d)[,.](\d+) -->")
_LRC_LINE = re.compile(r"^\[(\d+):(\d\d(?:\.\d+)?)\](.*)$")


# ── Final files ──────────────────────────────────────────────────────────────

def _decode(path: str, audio_filter: str) -> subprocess.CompletedProcess:
    """Decodes *path* once with ffmpeg, streaming; nothing is written."""
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-loglevel", "level+info", "-i", path, "-map", "0:a:0"]
    cmd += ["-af", audio_filter] if audio_filter else []
    cmd += ["-progress", "pipe:1", "-f", "null", "-"]
    return subprocess.run(cmd, check=False, capture_output=True, text=True, errors="replace")


def _probe(path: str) -> dict[str, Any]:
    """Container duration, chapter marks, cover and tags, read with ffprobe."""
    cmd = ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-show_chapters", "-of", "json", path]
    data = json.loads(subprocess.run(cmd, check=False, capture_output=True, text=True, errors="replace").stdout or "{}")
    streams = data.get("streams") or []
    tags: dict[str, str] = {}
    for part in (*streams, data.get("format") or {}):  # OGG keeps its tags on the stream
        tags.update({k.lower(): str(v) for k, v in (part.get("tags") or {}).items()})
    chapters = [
        (str((c.get("tags") or {}).get("title", "")), float(c["start_time"]), float(c["end_time"]))
        for c in data.get("chapters") or []
    ]
    return {
        "container_seconds": float((data.get("format") or {}).get("duration") or 0),
        "chapters": chapters,
        "cover": any(s.get("codec_type") == "video" for s in streams),
        "title": tags.get("title", ""),
        "author": tags.get("artist") or tags.get("album_artist", ""),
    }


def _last_float(pattern: str, text: str) -> float | None:
    found = re.findall(pattern, text)
    try:
        return float(found[-1]) if found else None
    except ValueError:
        return None


def measure_file(path: str, lufs: float, true_peak: float) -> dict[str, Any]:
    """Duration, loudness, true peak, decode result and tags of one final file."""
    result: dict[str, Any] = {
        "name": os.path.basename(path), "seconds": None, "lufs": None, "true_peak": None,
        "decodes": False, "marks": 0, "chapters": [], "cover": False, "title": "", "author": "", "notes": [],
    }
    try:
        info = _probe(path)
        run = _decode(path, _FILTER)
        if run.returncode != 0 and "No such filter" in run.stderr:
            result["notes"].append("loudness and peak could not be measured: this ffmpeg has no ebur128 filter")
            run = _decode(path, "")
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        result["notes"].append(f"could not be measured: {exc}")
        return result
    times = re.findall(r"out_time=(\d+):(\d+):([\d.]+)", run.stdout)
    seconds = sum(float(v) * k for v, k in zip(times[-1], (3600, 60, 1))) if times else 0.0
    errors = _ERROR_LINE.search(run.stderr)
    short = seconds < info["container_seconds"] * 0.98 - 0.5
    result.update(info, seconds=seconds or None, marks=len(info["chapters"]),
                  decodes=run.returncode == 0 and seconds > 0 and not errors and not short)
    if not result["decodes"]:
        result["notes"].insert(0, "does not decode completely")
    summary = run.stderr.rpartition("Summary:")[2] if "Summary:" in run.stderr else ""
    result["lufs"] = _last_float(r"\bI:\s+(\S+) LUFS", summary)
    result["true_peak"] = _last_float(r"\bPeak:\s+(\S+) dBFS", summary)
    if result["lufs"] is not None and abs(result["lufs"] - lufs) > _LUFS_TOLERANCE:
        result["notes"].append(f"loudness {result['lufs']:.1f} LUFS; the target is {lufs:g}")
    if result["true_peak"] is not None and result["true_peak"] > true_peak + _PEAK_TOLERANCE_DB:
        result["notes"].append(f"true peak {result['true_peak']:.1f} dBTP; the limit is {true_peak:g}")
    return result


# ── Places to listen to ──────────────────────────────────────────────────────

def _squash(text: Any) -> str:
    return " ".join(str(text or "").split())


def _read_cues(path: str) -> list[tuple[float, str]]:
    """``(start seconds, text)`` of an SRT, VTT or LRC file."""
    with open(path, encoding="utf-8", errors="replace") as fh:
        lines = fh.read().splitlines()
    cues: list[tuple[float, str]] = []
    start: float | None = None
    words: list[str] = []
    for line in [*lines, ""]:
        lrc = _LRC_LINE.match(line)
        timed = _CUE_TIME.match(line)
        if lrc:
            cues.append((int(lrc[1]) * 60 + float(lrc[2]), _squash(lrc[3])))
        elif timed:
            start, words = int(timed[1]) * 3600 + int(timed[2]) * 60 + int(timed[3]) + float(f"0.{timed[4]}"), []
        elif start is not None and line.strip():
            words.append(line)
        elif start is not None:
            cues.append((start, _squash(" ".join(words))))
            start = None
    return cues


def _cues_beside(audio_path: str, config: AudiobookConfig) -> list[tuple[float, str]]:
    """Cues of the subtitle file next to *audio_path*; only types the run exported."""
    stem = os.path.splitext(audio_path)[0]
    for ext, on in ((".srt", config.export_srt), (".vtt", config.export_vtt), (".lrc", config.export_lrc)):
        if on and os.path.isfile(stem + ext):
            return _read_cues(stem + ext)
    return []


def _position(cues: list[tuple[float, str]], needles: list[str]) -> float | None:
    """Start of the one cue that opens one of *needles*; None when none or several do."""
    for needle in filter(None, map(_squash, needles)):
        hits = [start for start, text in cues if text and (needle.startswith(text) or text.startswith(needle))]
        if hits:
            return hits[0] if len(hits) == 1 else None
    return None


def _neutral(style: Any) -> bool:
    name = style if isinstance(style, str) or style is None else style[0]
    return name in (None, "", "neutral")


def _plan(config: AudiobookConfig, entry: dict) -> list[dict[str, Any]]:
    """The chapter's chunks as numbered in the cache, planned from the saved text."""
    from audiobook_factory.chapter_pipeline import _expand_chunks
    from audiobook_factory.chapter_text import _directed_styles, _plan_chapter_chunks
    from audiobook_factory.text_extractor import ExtractedChapter

    chapter = ExtractedChapter(
        num=int(entry["num"]), title=str(entry.get("title", "")), text=str(entry.get("text") or ""),
        sentences=list(entry.get("sentences") or []), narration_cues=entry.get("narration_cues") or {},
    )
    chunks = _plan_chapter_chunks(config, chapter)[2]
    directed = _directed_styles(config, chunks) or [None] * len(chunks)
    speakers = {r.get("id"): r.get("speaker", "") for r in config.narration_script or [] if isinstance(r, dict)}
    owners: list[int] = []
    texts = _expand_chunks([c.text for c in chunks], config.max_len, float(config.pause), owners=owners)[0]
    overrides = chunk_store.resolve_overrides(chunk_store.edits_of(entry, config.max_len), texts)[0]
    recorded = _recorded_plainly(config, chunks)
    plan = []
    for index, (text, owner) in enumerate(zip(texts, owners)):
        chunk = chunks[owner]
        reviewed = bool(getattr(chunk, "reviewed", False))
        plan.append({
            "text": overrides.get(index, text), "planned": text,
            "display": getattr(chunk, "display", ""),
            "row_id": chunk.row_id if reviewed else "",
            "speaker": speakers.get(chunk.row_id, "") if reviewed else "",
            "style": chunk.style if reviewed else "",
            "neutral": _neutral(directed[owner]) and (not reviewed or _neutral(chunk.style)) and recorded[owner],
        })
    return plan


def _recorded_plainly(config: AudiobookConfig, chunks: list) -> list[bool]:
    """False per chunk that the voice palette reads with a recording other than neutral."""
    if config.voice_palette:
        from audiobook_factory import voice_palette

        try:
            return [Path(v[0]).stem == "neutral" for v in voice_palette.line_references(config, chunks)]
        except OSError as exc:  # recordings gone: judge by the directed styles only
            logger.debug("Voice palette not readable for the review report: %s", exc)
    return [True] * len(chunks)


def _clip_flags(temp_dir: str, num: int, plan: list[dict]) -> dict[int, list[str]]:
    """Signal and continuity problems of the kept chunk audio, per chunk index."""
    clips = {}
    for index, chunk in enumerate(plan):
        path = chunk_store.existing_chunk(temp_dir, num, index)
        if path:
            clips[index] = inspect_clip(Path(path))
    # Directed lines may differ on purpose, so they neither count nor get listed.
    continuity([clip for index, clip in clips.items() if plan[index]["neutral"]])
    return {i: [_CLIP_REASONS[f] for f in c["flags"] if f in _CLIP_REASONS] for i, c in clips.items()}


def _places(config: AudiobookConfig, entry: dict, cues: list, notes: list[str]) -> list[dict[str, Any]]:
    """Lines of a chapter worth a listen, in reading order."""
    flags = entry.get("flagged_chunks")
    flags = [f for f in flags if isinstance(f, dict) and chunk_store.is_index(f.get("chunk", ""))] \
        if isinstance(flags, list) else []
    num = str(entry.get("num", ""))
    temp_dir = os.path.join(config.output_dir, chunk_store.CHUNK_DIR_NAME,
                            f"abm_ch{int(num):03d}" if chunk_store.is_index(num) else "none")
    plan: list[dict] = []
    if chunk_store.is_index(num) and (flags or os.path.isdir(temp_dir)):
        try:
            plan = _plan(config, entry)
        except Exception as exc:  # report-only: the stored flags are still listed
            logger.warning("Could not plan chapter %s for the review report: %s", num, exc)
    # A plan that disagrees with what the run stored would name the wrong lines.
    stored = {int(f["chunk"]): str(f.get("text", "")) for f in flags}
    if any(i >= len(plan) or plan[i]["text"][:120] != text for i, text in stored.items()):
        if os.path.isdir(temp_dir):
            notes.append("Kept chunk audio was not checked: it no longer matches the saved text.")
        plan = []
    reasons = _clip_flags(temp_dir, int(num), plan) if plan else {}
    for flag in flags:
        reasons.setdefault(int(flag["chunk"]), []).insert(
            0, f"did not pass the check during the run: {flag.get('reason', '')}")
    places = []
    for index in sorted(i for i, found in reasons.items() if found):
        chunk = plan[index] if plan else {}
        text = chunk.get("display") or chunk.get("text") or stored.get(index, "")
        needles = [chunk["display"]] if chunk.get("display") else \
            [chunk.get("text", stored.get(index, "")), chunk.get("planned", "")]
        places.append({
            "position": _position(cues, needles), "text": text, "reasons": reasons[index],
            "row_id": chunk.get("row_id", ""), "speaker": chunk.get("speaker", ""), "style": chunk.get("style", ""),
        })
    return places


# ── The book ─────────────────────────────────────────────────────────────────

def _load(folder: str, progress_path: str) -> tuple[AudiobookConfig, list[dict]]:
    """Settings and chapter entries of the book in *folder*, from *progress_path*."""
    data = read_progress_file(progress_path)
    settings = data.get("settings")
    settings = dict(settings) if isinstance(settings, dict) else {}
    settings.setdefault("single_file_mode", True)  # unknown: still look for a combined book
    settings["book_title"] = str(settings.get("book_title") or data.get("book_title") or "Audiobook")
    try:
        config = AudiobookConfig.from_dict(settings)
    except (TypeError, ValueError) as exc:
        logger.warning("Saved settings are unusable (%s); using defaults.", exc)
        config = AudiobookConfig(book_title=settings["book_title"], single_file_mode=True)
    config.output_dir = folder  # the saved path may be from another machine
    for name in ("lufs", "true_peak"):
        if not isinstance(getattr(config, name), (int, float)):
            setattr(config, name, getattr(AudiobookConfig, name))
    entries = data.get("chapters")
    entries = [e for e in entries if isinstance(e, dict)] if isinstance(entries, list) else []
    entries.sort(key=lambda e: int(e["num"]) if chunk_store.is_index(e.get("num", "")) else 10**9)
    return config, entries


def _chapter_file(config: AudiobookConfig, entry: dict) -> str:
    """The chapter's own audio file, or "" when there is none."""
    if not chunk_store.is_index(entry.get("num", "")):
        return ""
    for fmt in dict.fromkeys((config.output_format, *_VALID_OUTPUT_FORMATS)):
        try:
            name = make_safe_filename(str(entry.get("title", "")), int(entry["num"]), config.output_dir, f".{fmt}")
        except (ValueError, RuntimeError):
            continue
        if os.path.isfile(os.path.join(config.output_dir, name)):
            return os.path.join(config.output_dir, name)
    return ""


def _combined_file(config: AudiobookConfig, chapter_files: list[str]) -> str:
    """The single-file book, or "". One older than a chapter file is a leftover (as in the pipeline)."""
    newest = max((os.path.getmtime(p) for p in chapter_files if p), default=0.0)
    base = _sanitize_base_name(config.book_title)
    for name in (f"{base}.{config.output_format}", f"{base} (complete).{config.output_format}"):
        path = os.path.join(config.output_dir, name)
        if os.path.isfile(path) and os.path.getmtime(path) >= newest:
            return path
    return ""


def _chapter(config: AudiobookConfig, entry: dict, measured: dict | None, book: dict | None) -> dict[str, Any]:
    """One chapter's row: status, length, speed, error and places to listen to."""
    title = str(entry.get("title", ""))
    marks = [m for m in (book or {}).get("chapters", []) if _squash(m[0]) == _squash(title)]
    mark = marks[0] if len(marks) == 1 else None
    seconds, cues = None, []
    if measured:
        seconds = measured["seconds"]
        cues = _cues_beside(os.path.join(config.output_dir, measured["name"]), config)
    elif mark:
        seconds = mark[2] - mark[1]
    if mark and not cues:  # combining moves the chapter subtitles into the book's file
        cues = [(t - mark[1], text) for t, text in _cues_beside(os.path.join(config.output_dir, book["name"]), config)
                if mark[1] - 0.05 <= t < mark[2] - 0.05]
    status = str(entry.get("status") or "pending")
    words = len(str(entry.get("text") or "").split())
    spaced = str(config.language).lower() not in _UNSPACED_LANGUAGES
    notes: list[str] = []
    # A book without marks (WAV, FLAC) cannot show which chapters it holds.
    in_book = bool(book) and (not book["chapters"] or bool(marks) or not title)
    return {
        "num": entry.get("num", ""), "title": title, "status": status, "seconds": seconds,
        "wpm": words / seconds * 60 if words and seconds and spaced else None,
        "error": str(entry.get("last_error") or "") if status == "failed" else "",
        "no_audio": status == "completed" and not measured and not in_book,
        "places": _places(config, entry, cues, notes), "notes": notes,
    }


def _worst(chapters: list[dict], files: list[dict]) -> list[str]:
    """The worst things first, in plain words."""
    def name(c: dict) -> str:
        return f"Chapter {c['num']} ({c['title']})"

    out = [f"{name(c)} failed" for c in chapters if c["status"] == "failed"]
    out += [f"{name(c)} has no audio yet" for c in chapters
            if c["no_audio"] or c["status"] not in ("completed", "failed")]
    out += [f"{f['name']}: {f['notes'][0]}" for f in sorted(files, key=lambda f: f["decodes"]) if f["notes"]]
    busiest = sorted((c for c in chapters if c["places"]), key=lambda c: -len(c["places"]))
    out += [f"{name(c)}: {len(c['places'])} place(s) to listen to" for c in busiest]
    return out[:_WORST_LIMIT]


def _revisions(entries: list[dict]) -> str:
    """One line when chapters of one model were spoken by different revisions of it, else ""."""
    spoken: dict[str, dict[str, list[str]]] = {}
    for entry in entries:
        model, _, commit = str(entry.get("model_revision") or "").rpartition("@")
        if model:
            spoken.setdefault(model, {}).setdefault(commit[:8], []).append(str(entry.get("num")))
    return "; ".join(
        f"{model} changed between chapters: " + ", ".join(
            f"revision {commit} spoke chapter(s) {', '.join(nums)}" for commit, nums in found.items())
        for model, found in spoken.items() if len(found) > 1
    )


def _palette_rows(folder: str) -> list[tuple[str, str, str]]:
    """The saved comparison of the palette recordings with neutral.wav (see ``voice_palette.compare``)."""
    try:
        with open(os.path.join(folder, "voice", "palette_scores.json"), encoding="utf-8") as fh:
            saved = json.load(fh)
        return [(name, f"{v['score']:.2f}", "may be another speaker" if v["score"] < v["floor"] else "fine")
                for name, v in saved.items()]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return []


def build_report(folder: str, progress_path: str = "") -> dict[str, Any]:
    """Everything the report shows, for the book in *folder*.

    *progress_path* defaults to the folder's ``generation_progress.json``.

    Raises
    ------
    FileNotFoundError, ValueError
        If there is no readable progress file.
    """
    folder = os.path.abspath(folder)
    config, entries = _load(folder, progress_path or os.path.join(folder, _PROGRESS_NAME))
    measure = partial(measure_file, lufs=float(config.lufs), true_peak=float(config.true_peak))
    paths = [_chapter_file(config, entry) for entry in entries]
    combined = _combined_file(config, paths) if config.single_file_mode else ""
    book = measure(combined) if combined else None
    files = [book] if book else []
    chapters = []
    for entry, path in zip(entries, paths):
        measured = measure(path) if path else None
        files += [measured] if measured else []
        chapters.append(_chapter(config, entry, measured, book))
    done = sum(c["status"] == "completed" and not c["no_audio"] for c in chapters)
    failed = sum(c["status"] == "failed" for c in chapters)
    total = book["seconds"] if book else sum(c["seconds"] or 0 for c in chapters)
    mixed, palette = _revisions(entries), _palette_rows(folder) if config.voice_palette else []
    worst = ([mixed] if mixed else []) + [f"{name} {verdict} (voice similarity {score} with neutral.wav)"
                                          for name, score, verdict in palette if verdict != "fine"]
    return {
        "title": config.book_title, "chapters": chapters, "files": files, "combined": book,
        "palette": palette,
        "done": done, "failed": failed, "missing": len(chapters) - done - failed,
        "seconds": total, "places": sum(len(c["places"]) for c in chapters), "worst": (worst + _worst(chapters, files))[:_WORST_LIMIT],
    }


# ── HTML ─────────────────────────────────────────────────────────────────────

_STYLE: str = (
    "body{font-family:system-ui,sans-serif;margin:0 auto;max-width:60em;padding:1em;line-height:1.45}"
    "div.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%}"
    "th,td{border:1px solid #bbb;padding:.3em .5em;text-align:left;vertical-align:top;overflow-wrap:anywhere}"
    "h1,h2,h3,li,p{overflow-wrap:anywhere}"
)


def _e(value: Any) -> str:
    return html.escape(str(value))


def _clock(seconds: float | None) -> str:
    if seconds is None:
        return ""
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes:02d}:{secs:02d}"


def _table(headers: tuple[str, ...], rows: list[tuple]) -> str:
    head = "".join(f"<th>{_e(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{_e(v)}</td>" for v in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><tr>{head}</tr>{body}</table></div>'


def _chapter_html(c: dict) -> str:
    facts = [f"Status: {c['status']}" + (" (audio file not found)" if c["no_audio"] else "")]
    if c["seconds"]:
        facts.append(f"length {_clock(c['seconds'])}")
    if c["wpm"]:
        facts.append(f"{c['wpm']:.0f} words per minute")
    out = f"<h3>Chapter {_e(c['num'])}: {_e(c['title'])}</h3><p>{_e(', '.join(facts))}</p>"
    if c["error"]:
        out += f"<p>Last error: {_e(c['error'])}</p>"
    out += "".join(f"<p>{_e(n)}</p>" for n in c["notes"])
    if c["places"]:
        out += _table(("Time", "Sentence", "Why listen", "Row, speaker, style"), [
            (_clock(p["position"]), p["text"], "; ".join(p["reasons"]),
             ", ".join(filter(None, (p["row_id"], p["speaker"], p["style"]))))
            for p in c["places"]
        ])
    return out


def _files_html(data: dict) -> str:
    def number(value: float | None, unit: str) -> str:
        return "" if value is None else f"{value:.1f} {unit}"

    rows = []
    for f in data["files"]:
        marks = f"{f['marks']} of {len(data['chapters'])}" if f is data["combined"] else ""
        rows.append((
            f["name"], _clock(f["seconds"]), number(f["lufs"], "LUFS"), number(f["true_peak"], "dBTP"),
            "yes" if f["decodes"] else "no", marks, "yes" if f["cover"] else "no",
            f["title"] or "missing", f["author"] or "missing", "; ".join(f["notes"]) or "pass",
        ))
    if not rows:
        return "<p>No final audio files were found.</p>"
    return _table(("File", "Length", "Loudness", "True peak", "Decodes", "Chapter marks", "Cover",
                   "Title tag", "Author tag", "Result"), rows)


def render(data: dict) -> str:
    """The report as one HTML page with no external resources."""
    worst = "".join(f"<li>{_e(w)}</li>" for w in data["worst"]) or "<li>Nothing stands out.</li>"
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>Review: {_e(data['title'])}</title><style>{_STYLE}</style></head><body>"
        f"<h1>{_e(data['title'])}</h1>"
        f"<p>Chapters: {data['done']} done, {data['failed']} failed, {data['missing']} missing. "
        f"Total length: {_clock(data['seconds']) or 'unknown'}. Places to listen to: {data['places']}.</p>"
        f"<h2>Look at these first</h2><ul>{worst}</ul>"
        f"<h2>Chapters</h2>{''.join(map(_chapter_html, data['chapters']))}"
        f"<h2>Final files</h2>{_files_html(data)}"
        + ("<h2>Voice recordings compared with neutral.wav</h2>"
           + _table(("Recording", "Similarity", "Result"), data["palette"]) if data.get("palette") else "") +
        "<p>Loudness and peak are compared with this book's own settings, not with any shop's rules.</p>"
        "</body></html>"
    )


def write_review_report(folder: str, log: Callable[[str], None], progress_path: str = "") -> str | None:
    """Writes ``"<Book> - review.html"`` into *folder*; returns its path, or None. Never raises."""
    try:
        data = build_report(folder, progress_path)
        path = os.path.join(os.path.abspath(folder), _sanitize_base_name(data["title"]) + _REPORT_SUFFIX)
        with open(path + ".tmp", "w", encoding="utf-8", errors="replace") as fh:
            fh.write(render(data))
        os.replace(path + ".tmp", path)
    except Exception as exc:  # report-only: it must never fail a run
        logger.warning("Review report failed: %s", exc)
        log(f"[Pipeline] ⚠ No review report: {exc}")
        return None
    log(f"[Pipeline] Review report: {data['places']} place(s) to listen to - see {os.path.basename(path)}")
    return path


def run_review_report(config: AudiobookConfig, log: Callable[[str], None]) -> str | None:
    """Pipeline hook: writes the report when ``config.review_report`` is on."""
    if not getattr(config, "review_report", False):
        return None
    return write_review_report(config.output_dir, log)


def main(argv: list[str] | None = None) -> int:
    """Makes the report for an existing book."""
    parser = argparse.ArgumentParser(description="Write the HTML review report of a book.")
    parser.add_argument("book", help="the book's output folder or its generation_progress.json")
    target = os.path.abspath(parser.parse_args(argv).book)
    progress_path = target if os.path.isfile(target) else os.path.join(target, _PROGRESS_NAME)
    path = write_review_report(os.path.dirname(progress_path), logger.info, progress_path)
    if path is None:
        print(f"No report written: could not read {progress_path}.")
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    raise SystemExit(main())
