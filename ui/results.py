"""Finished chapters and saved progress, as shown on the page."""
from __future__ import annotations

import html
import os
import shutil
from typing import Any, Callable

import gradio as gr  # type: ignore

from audiobook_factory import chunk_store
from audiobook_factory.progress_io import read_progress_file, write_progress_file
from audiobook_factory.text_extractor import ExtractedChapter
from audiobook_factory.utils import format_hms as _format_hms, is_inside as _is_inside
from ui import book_text, sessions, shared

_RESULT_HEADERS: list[str] = ["#", "Chapter", "Status", "Duration", "Flagged chunks", "Last error"]


def _read_progress(path: str) -> dict[str, Any]:
    """The progress file as a dict (``{}`` when missing or unreadable)."""
    try:
        data = read_progress_file(path)
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, ValueError, OSError):
        return {}


def _chapter_entries(data: dict[str, Any], nums: list[int] | None = None) -> list[dict[str, Any]]:
    entries = [c for c in data.get("chapters") or [] if isinstance(c, dict)]
    if nums:
        wanted = {str(n) for n in nums}
        picked = [c for c in entries if str(c.get("num")) in wanted]
        if picked:
            return picked
    return entries


def _is_completed(entry: dict[str, Any]) -> bool:
    return entry.get("status") in ("completed", "complete")


def _result_rows(entries: list[dict[str, Any]]) -> list[list[Any]]:
    """Table rows: number, title, status, duration, flagged count, last error."""
    rows = []
    for entry in entries:
        duration = entry.get("duration")
        rows.append([
            entry.get("num", ""),
            str(entry.get("title", "")),
            str(entry.get("status", "pending")),
            _format_hms(duration) if duration else "",
            len(entry.get("flagged_chunks") or []),
            str(entry.get("last_error") or "") if not _is_completed(entry) else "",
        ])
    return rows


def _flagged_markdown(entries: list[dict[str, Any]]) -> str:
    """Lists chunks kept after failing verification, with text and reason."""
    lines = []
    for entry in entries:
        for item in entry.get("flagged_chunks") or []:
            if not isinstance(item, dict):
                continue
            text = html.escape(" ".join(str(item.get("text", "")).split()))
            lines.append(
                f"- **Chapter {entry.get('num')}**, chunk {item.get('chunk', '?')} — "
                f"{html.escape(str(item.get('reason', '') or 'failed verification'))}: “{text}”"
            )
    if not lines:
        return ""
    return (
        f"**{len(lines)} chunk(s) kept after failing verification — worth a listen:**\n\n"
        + "\n".join(lines)
        + "\n\n**🩹 Redo flagged chunks** re-synthesizes only these and rebuilds their chapters."
    )


def _result_markdown(
    entries: list[dict[str, Any]],
    *,
    cancelled: bool = False,
    error: str = "",
    out_files: list[str] | None = None,
    finished_run: bool = True,
) -> str:
    """Headline and summary of a run (or of the book's saved progress)."""
    completed = [e for e in entries if _is_completed(e)]
    failed = [e for e in entries if e.get("status") == "failed"]
    total_seconds = sum(float(e.get("duration") or 0) for e in completed)
    summary = f"{len(completed)} completed, {len(failed)} failed, total audio {_format_hms(total_seconds)}"
    if len(entries) > len(completed) + len(failed):
        summary += f", {len(entries) - len(completed) - len(failed)} not done"

    if not finished_run:
        headline = "### 📚 Saved progress for this book"
    elif cancelled:
        headline = f"### ⛔ Cancelled — {len(completed)} of {len(entries)} chapter(s) finished"
    elif error and not completed:
        headline = f"### ❌ Generation failed\n\n{html.escape(error)}"
    elif failed:
        headline = f"### ⚠ {len(failed)} chapter(s) failed"
    elif error:
        headline = f"### ⚠ Finished with an error\n\n{html.escape(error)}"
    elif not completed and not (out_files or []):
        headline = "### ⚠ No output files were generated"
    else:
        headline = "### ✅ Generation complete"
    parts = [headline, summary]
    if failed and finished_run and not cancelled:
        parts.append("Press **Generate** again to retry the failed chapters; finished ones are skipped.")
    flagged = _flagged_markdown(entries)
    if flagged:
        parts.append(flagged)
    return "\n\n".join(parts)


def _chapter_file(output_dir: str, entry: dict[str, Any], fmt: str) -> str | None:
    """The audio file of a completed chapter, when it is on disk."""
    from audiobook_factory.filename_sanitizer import make_safe_filename

    try:
        name = make_safe_filename(str(entry.get("title", "")), int(entry.get("num")), output_dir, f".{fmt}")
    except (TypeError, ValueError):
        return None
    path = os.path.join(output_dir, name)
    return path if os.path.isfile(path) else None


def _player_choices(output_dir: str, data: dict[str, Any], out_files: list[str] | None = None) -> list[tuple[str, str]]:
    """``(label, path)`` of every finished audio file of the book."""
    fmt = str((data.get("settings") or {}).get("output_format") or "")
    formats = [fmt] if fmt else []
    formats += [f for f in shared._OUTPUT_FORMATS if f not in formats]
    paths: list[str] = []
    for entry in _chapter_entries(data):
        if not _is_completed(entry):
            continue
        for candidate in formats:
            path = _chapter_file(output_dir, entry, candidate)
            if path:
                paths.append(path)
                break
    for path in out_files or []:
        if isinstance(path, str) and os.path.isfile(path) and path.lower().endswith(shared._AUDIO_EXTENSIONS):
            paths.append(path)
    seen: set[str] = set()
    choices = []
    for path in paths:
        if path not in seen and _is_inside(path, output_dir):
            seen.add(path)
            choices.append((os.path.basename(path), path))
    return choices


def _redo_choices(data: dict[str, Any]) -> list[tuple[str, int]]:
    """``(label, chapter number)`` of the chapters already completed."""
    choices = []
    for entry in _chapter_entries(data):
        if _is_completed(entry) and chunk_store.is_index(entry.get("num", "")):
            choices.append((f"{entry['num']}. {entry.get('title', '')}", int(entry["num"])))
    return choices


def _progress_html(
    fraction: float,
    *,
    elapsed: float | None = None,
    remaining: float | None = None,
    chapter: int = 0,
    total_chapters: int = 0,
    note: str = "",
) -> str:
    """Progress bar with the chapter counter, elapsed time and ETA."""
    percent = min(100.0, max(0.0, float(fraction) * 100.0))
    facts = [f"{percent:.1f}%"]
    if total_chapters:
        facts.append(f"chapter {min(max(chapter, 1), total_chapters)} of {total_chapters}")
    if elapsed is not None:
        facts.append(f"elapsed {_format_hms(elapsed)}")
    if remaining is not None:
        facts.append(f"about {_format_hms(remaining)} left")
    elif elapsed is not None and 0.0 < percent < 100.0:
        facts.append("estimating time left…")
    if note:
        facts.append(html.escape(note))
    return (
        '<div style="text-align:center;margin-bottom:5px;font-weight:bold;">'
        + " · ".join(facts)
        + f'</div><progress value="{percent:.2f}" max="100" style="width:100%;height:25px;"></progress>'
    )


def _chapters_from_progress(prog_path: str, nums: list[int]) -> list[ExtractedChapter]:
    """Chapters *nums* rebuilt from the text cached in the progress file."""
    wanted = {int(n) for n in nums}
    chapters = []
    for entry in _chapter_entries(_read_progress(prog_path)):
        num = entry.get("num")
        if not chunk_store.is_index(num) or int(num) not in wanted or not str(entry.get("text") or "").strip():
            continue
        chapters.append(ExtractedChapter(
            num=int(num), title=str(entry.get("title", "")),
            text=entry["text"], sentences=list(entry.get("sentences") or []),
            narration_cues=entry.get("narration_cues") or {},
        ))
    return chapters if len(chapters) == len(wanted) else []


def _load_cached_chapters_if_available(
    prog_json_path: str,
    selected_chapters_labels: list[str] | None = None,
    log_fn: Callable[[str], None] | None = None,
    request: Any | None = None,
    session_id: str | None = None,
) -> list[ExtractedChapter] | None:
    """Chapter text cached in a progress file, when it covers the selection.

    Returns None when the file is missing, belongs to another session
    (multi-user mode), has a chapter without text, or lacks a selected
    chapter — the caller then parses the book.
    """
    if not os.path.exists(prog_json_path):
        return None
    if session_id is None and request is not None:
        session_id = sessions._get_session_id(request)
    if session_id is not None and not sessions._owns_progress(prog_json_path, session_id):
        return None
    try:
        data = read_progress_file(prog_json_path)
        ch_list = [c for c in data.get("chapters", []) if isinstance(c, dict)]
        if not ch_list or not all(str(c.get("text") or "").strip() for c in ch_list):
            return None

        selected_titles = book_text._parse_chapter_titles(selected_chapters_labels) if selected_chapters_labels else None
        wanted = {book_text._norm_title(st) for st in selected_titles if st} if selected_titles else None
        if wanted is not None:
            # A substring test made "Chapter 1" also pull in "Chapter 10", and
            # a partial hit silently replaced the selection: only use the cache
            # when it holds every chapter that was asked for.
            cached_titles = {book_text._norm_title(c.get("title", "")) for c in ch_list}
            if not wanted <= cached_titles:
                return None

        chapters = []
        for position, c in enumerate(ch_list, 1):
            title = c.get("title", "")
            if wanted is not None and book_text._norm_title(title) not in wanted:
                continue
            num = c.get("num")
            chapters.append(ExtractedChapter(
                num=int(num) if chunk_store.is_index(num) else position,
                title=title,
                text=c["text"],
                sentences=c.get("sentences") or [],
                narration_cues=c.get("narration_cues") or {},
            ))
        if chapters:
            if log_fn:
                log_fn("📦 Using cached chapter text from progress JSON (skipping book re-parsing).")
            return chapters
    except Exception as e:
        if log_fn:
            log_fn(f"⚠️ Could not load cached text from progress JSON: {e}")
    return None


def _apply_uploaded_progress(upload_path: str, dest_path: str) -> str:
    """Brings an uploaded progress JSON into a book's output folder.

    The upload used to be copied over the destination on every Generate
    click, resetting whatever had been generated since. Now it is copied
    only when the book has no progress file yet; otherwise the destination
    keeps its chapter statuses and only gains what it lacks (cached text,
    chapters it does not know, settings when it has none).

    Returns
    -------
    str
        ``"copied"``, ``"merged"`` or ``"skipped"``.
    """
    if not upload_path or not os.path.isfile(upload_path):
        return "skipped"
    if os.path.realpath(upload_path) == os.path.realpath(dest_path):
        return "skipped"
    if not os.path.exists(dest_path):
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        shutil.copy2(upload_path, dest_path)
        return "copied"
    uploaded = _read_progress(upload_path)
    current = _read_progress(dest_path)
    if not uploaded:
        return "skipped"
    if not current:
        shutil.copy2(upload_path, dest_path)
        return "copied"

    if isinstance(uploaded.get("settings"), dict) and uploaded["settings"]:
        current["settings"] = uploaded["settings"]
    by_title: dict[str, dict[str, Any]] = {}
    for entry in _chapter_entries(current):
        by_title.setdefault(book_text._norm_title(entry.get("title")), entry)
    known_nums = {str(e.get("num")) for e in _chapter_entries(current)}
    chapters = list(_chapter_entries(current))
    for entry in _chapter_entries(uploaded):
        match = by_title.get(book_text._norm_title(entry.get("title")))
        if match is not None:
            for key in ("text", "sentences"):
                if not match.get(key) and entry.get(key):
                    match[key] = entry[key]
            if (not match.get("narration_cues") and entry.get("narration_cues")
                    and match.get("text") == entry.get("text")):
                match["narration_cues"] = entry["narration_cues"]
        elif str(entry.get("num")) not in known_nums:
            chapters.append(entry)
            known_nums.add(str(entry.get("num")))
    chapters.sort(key=lambda e: int(e["num"]) if chunk_store.is_index(e.get("num", "")) else 10**9)
    current["chapters"] = chapters
    for key in ("book_title", "book_path", "voice_file", "cover_image_b64"):
        if not current.get(key) and uploaded.get(key):
            current[key] = uploaded[key]
    write_progress_file(dest_path, current)
    return "merged"


def check_existing_progress(
    book_title: str,
    client_token: str = "",
    request: gr.Request = None,  # type: ignore[assignment]
) -> str:
    """Says whether this book already has progress (nothing across sessions in multi-user mode)."""
    if not book_title or not str(book_title).strip():
        return ""
    prog_path = shared._progress_path(book_title)
    if not os.path.exists(prog_path):
        return ""
    if not sessions._owns_progress(prog_path, sessions._get_session_id(request, client_token)):
        return ""
    try:
        data = read_progress_file(prog_path)
        chapters = data.get("chapters", [])
        completed = sum(1 for c in chapters if c.get("status") in ("completed", "complete"))
        total = len(chapters)
        share = f" ({completed / total * 100:.1f}%)" if total else ""
        return (
            f"### 🔄 Existing Progress Found!\n"
            f"- **Book Title:** {data.get('book_title', book_title)}\n"
            f"- **Progress:** {completed} / {total} chapters generated{share}\n"
            f"Generation will automatically resume from the last completed chapter."
        )
    except Exception as e:
        return f"⚠️ Found progress file but failed to read it: {e}"
