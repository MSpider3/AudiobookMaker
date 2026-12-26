"""Subtitles, and joining finished chapters into one audiobook file with chapter marks."""
from __future__ import annotations

import concurrent.futures
import importlib.util
import logging
import os
import subprocess
import sys
from types import ModuleType
from typing import Callable

import soundfile as sf

from audiobook_factory.config import AudiobookConfig, CancelToken
from audiobook_factory.text_extractor import ExtractedChapter
from audiobook_factory.filename_sanitizer import make_safe_filename
from audiobook_factory.book_metadata import extra_tags
from audiobook_factory.chapter_files import _COVER_FORMATS, _ensure_valid_cover_image, _tag_series
from audiobook_factory.chapter_text import _chapters_with_flags

logger = logging.getLogger(__name__)

# Containers that can carry chapter markers in a combined (single-file) book.
_CHAPTER_MARKER_FORMATS: tuple[str, ...] = ("m4b", "m4a", "mp4", "mov", "mp3", "ogg", "webm")


def _combine_single_file(
    config: AudiobookConfig,
    files: list[str],
    chapter_nums: list[int],
    titles: dict[int, str],
    subtitle_futures: list[tuple[int, concurrent.futures.Future]],
    cancel: CancelToken | None,
    prog_path: str,
    tasks: list[tuple[int, ExtractedChapter]],
    log: Callable[[str], None],
) -> list[str]:
    """Combines chapter audio (and subtitles) into one book; returns the output files.

    Chapter subtitles are awaited first so they exist before they are merged.
    Chapter files are deleted after a successful combine unless chapters still
    have flagged chunks; a chapter's subtitle file of a type is deleted only
    when the book subtitle file of that type was written. On failure the
    chapter files are all kept.
    """
    log("\n[Pipeline] 📦 Combining chapters into a single file...")
    _await_subtitle_futures(subtitle_futures, cancel)
    durations: list[float] = []
    try:
        full_path = _combine_chapters(
            config, files, [titles.get(n, "") for n in chapter_nums], durations_out=durations
        )
        log(f"[Pipeline] 📦 Combined file created: {os.path.basename(full_path)}")
    except Exception as e:
        log(f"[Pipeline] ❌ Failed to combine: {e}")
        return files
    chapter_subs = [
        {ext: path for ext, path in (
            (e, os.path.join(config.output_dir, make_safe_filename(titles.get(n, ""), n, config.output_dir, e)))
            for e in _enabled_subtitle_exts(config)
        ) if os.path.exists(path)}
        for n in chapter_nums
    ]
    book_exts = _write_book_subtitles(config, chapter_subs, durations, full_path)
    for ext in book_exts:
        log(f"[Pipeline] 📝 Book subtitles written: {os.path.basename(os.path.splitext(full_path)[0] + ext)}")
    still_flagged = _chapters_with_flags(prog_path, tasks)
    if still_flagged:
        # "Redo flagged chunks" rebuilds the book from these files.
        log(
            f"[Pipeline] Chapter files kept: chapter(s) {still_flagged} have flagged chunks "
            "that can be redone on their own."
        )
        return [full_path]
    for p in files:
        try:
            os.remove(p)
        except OSError as exc:
            log(
                f"[Pipeline] ⚠ Could not delete chapter file {os.path.basename(p)} ({exc}). "
                "Delete it by hand, or re-runs will not see the book as already complete."
            )
    for subs in chapter_subs:
        for ext in book_exts:
            if ext in subs:
                try:
                    os.remove(subs[ext])
                except OSError as exc:
                    logger.warning("Could not delete chapter subtitle %s: %s", subs[ext], exc)
    return [full_path]


def _enabled_subtitle_exts(config: AudiobookConfig) -> list[str]:
    """Subtitle extensions the config exports."""
    return [e for e, on in ((".lrc", config.export_lrc), (".srt", config.export_srt),
                            (".vtt", config.export_vtt)) if on]


def _combine_script() -> ModuleType:
    """``scripts/combine_book.py``, loaded by path; it stays standalone."""
    script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "scripts", "combine_book.py")
    spec = importlib.util.spec_from_file_location("_combine_book_script", script)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(spec.name, module)   # @dataclass looks its module up in sys.modules
    spec.loader.exec_module(module)
    return module


def _write_book_subtitles(
    config: AudiobookConfig,
    chapter_subs: list[dict[str, str]],
    durations: list[float],
    full_path: str,
) -> list[str]:
    """Merges chapter subtitles into one file per type next to the combined audio.

    Reuses ``scripts/combine_book.py``.
    Never raises: a failure logs a warning and returns no extensions.

    Args:
        chapter_subs: Per chapter (in book order), extension -> existing subtitle path.
        durations: Chapter durations in seconds, as used for the chapter markers.
        full_path: The combined audio file.

    Returns:
        Extensions (e.g. ``".srt"``) for which a book subtitle file was written.
    """
    if not any(chapter_subs) or len(durations) != len(chapter_subs):
        return []
    try:
        module = _combine_script()
        chapters = [
            module.Chapter(number=i, title="", subtitles=subs, seconds=sec)
            for i, (subs, sec) in enumerate(zip(chapter_subs, durations), 1)
        ]
        book = module.Book(title=config.book_title, author=config.author)
        written = module.combine_subtitles(chapters, book, full_path)
        return [os.path.splitext(p)[1] for p in written]
    except Exception as exc:
        logger.warning("Could not combine chapter subtitles into book subtitles: %s", exc)
        return []


def _newest_chapter_file_mtime(
    config: AudiobookConfig, tasks: list[tuple[int, ExtractedChapter]],
) -> float | None:
    """Modification time of the newest per-chapter output file of *tasks*; None when there is none."""
    newest: float | None = None
    for num, chapter in tasks:
        name = make_safe_filename(chapter.title, num, config.output_dir, f".{config.output_format}")
        path = os.path.join(config.output_dir, name)
        if os.path.exists(path):
            newest = max(newest or 0.0, os.path.getmtime(path))
    return newest


def _probe_duration(path: str) -> float:
    """Returns an audio file's duration in seconds (0.0 when it cannot be read)."""
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", path],
            capture_output=True, text=True, timeout=60,
        )
        return float(result.stdout.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    try:
        return float(sf.info(path).duration)
    except Exception:
        return 0.0


def _ffmetadata_escape(value: str) -> str:
    """Escapes a value for an FFMETADATA1 file."""
    out = str(value or "")
    for ch in ("\\", "=", ";", "#"):
        out = out.replace(ch, "\\" + ch)
    out = " ".join(out.splitlines())
    # A backslash ending the line, even an escaped one, joins it with the next.
    return out + " " if out.endswith("\\") else out


def _vorbis_chapter_tags(number: int, start_ms: int, title: str) -> str:
    """The two FFMETADATA1 lines that mark a chapter in an OGG Vorbis file.

    FFmpeg writes a chapter list for Opus but none for Vorbis, where chapters
    are plain tags that it copies like any other.
    """
    seconds, ms = divmod(start_ms, 1000)
    stamp = f"{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}.{ms:03d}"
    return f"CHAPTER{number:03d}={stamp}\nCHAPTER{number:03d}NAME={_ffmetadata_escape(title)}\n"


def _combined_book_path(config: AudiobookConfig) -> str:
    """Path of the single-file audiobook for this config."""
    from audiobook_factory.filename_sanitizer import _sanitize_base_name

    return os.path.join(
        config.output_dir, f"{_sanitize_base_name(config.book_title)}.{config.output_format}"
    )


def _combine_chapters(
    config: AudiobookConfig,
    files: list[str],
    titles: list[str],
    durations_out: list[float] | None = None,
) -> str:
    """Joins chapter files into one audiobook file with chapter markers.

    Audio is stream-copied (no re-encode). Containers that carry chapters
    (M4B/M4A/MP4, MP3, OGG, WebM) get one marker per chapter, so players show
    a navigable chapter list; the cover image and book tags are added too.

    Args:
        config: AudiobookConfig of the run.
        files: Chapter audio files in reading order.
        titles: Chapter titles aligned with ``files``.
        durations_out: If given, filled with each chapter's duration in seconds
            (the span used for its chapter marker).

    Returns:
        Path of the combined file.

    Raises:
        RuntimeError: If FFmpeg fails.
    """
    from audiobook_factory.filename_sanitizer import _sanitize_base_name

    fmt = config.output_format
    work_dir = os.path.join(config.output_dir, ".temp_chunks")
    os.makedirs(work_dir, exist_ok=True)
    list_txt = os.path.join(work_dir, "concat_list.txt")
    meta_txt = os.path.join(work_dir, "concat_meta.txt")
    full_path = _combined_book_path(config)
    if os.path.abspath(full_path) in {os.path.abspath(f) for f in files}:
        full_path = os.path.join(config.output_dir, f"{_sanitize_base_name(config.book_title)} (complete).{fmt}")

    with open(list_txt, "w", encoding="utf-8") as fh:
        for p in files:
            p_safe = os.path.abspath(p).replace('\\', '/')
            fh.write("file '" + p_safe.replace("'", "'\\''") + "'\n")

    with open(meta_txt, "w", encoding="utf-8") as fh:
        fh.write(";FFMETADATA1\n")
        fh.write(f"title={_ffmetadata_escape(config.book_title)}\n")
        fh.write(f"album={_ffmetadata_escape(config.book_title)}\n")
        fh.write(f"artist={_ffmetadata_escape(config.author)}\n")
        fh.write("genre=Audiobook\n")
        for key, value in extra_tags(config):
            fh.write(f"{key}={_ffmetadata_escape(value)}\n")
        start_ms = 0
        padded = _combine_script().packet_seconds if fmt == "mp3" else lambda _path: 0.0
        for number, (p, title) in enumerate(zip(files, titles)):
            end_ms = start_ms + max(1, int(round((padded(p) or _probe_duration(p)) * 1000)))
            title = title or os.path.splitext(os.path.basename(p))[0]
            if fmt == "ogg":
                fh.write(_vorbis_chapter_tags(number, start_ms, title))
            else:
                fh.write("\n[CHAPTER]\nTIMEBASE=1/1000\n")
                fh.write(f"START={start_ms}\nEND={end_ms}\n")
                fh.write(f"title={_ffmetadata_escape(title)}\n")
            if durations_out is not None:
                durations_out.append((end_ms - start_ms) / 1000)
            start_ms = end_ms

    with_chapters = fmt in _CHAPTER_MARKER_FORMATS
    cover = _ensure_valid_cover_image(config.cover_image, work_dir) if fmt in _COVER_FORMATS else ""

    def _build(include_cover: bool) -> list[str]:
        cmd = ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_txt, "-i", meta_txt]
        if include_cover and cover:
            cmd += ["-i", cover]
        cmd += ["-map", "0:a", "-map_metadata", "1"]
        if fmt == "ogg":  # tags belong to the stream, which would keep the first chapter's title
            cmd += ["-map_metadata:s:a", "1:g"]
        cmd += ["-map_chapters", "1"] if with_chapters else ["-map_chapters", "-1"]
        if include_cover and cover:
            cmd += ["-map", "2:v", "-c:v", "copy", "-disposition:v", "attached_pic"]
            if fmt == "mp3":
                cmd += ["-id3v2_version", "3"]
        cmd += ["-c:a", "copy", full_path]
        return cmd

    try:
        try:
            subprocess.run(_build(bool(cover)), check=True, capture_output=True)
        except subprocess.CalledProcessError as exc:
            if not cover:
                raise
            logger.warning(
                "Combining with cover failed (%s); retrying without the cover.",
                (exc.stderr or b"").decode("utf-8", errors="replace")[:200],
            )
            subprocess.run(_build(False), check=True, capture_output=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            "FFmpeg concat failed: " + (exc.stderr or b"").decode("utf-8", errors="replace")[-400:]
        ) from exc
    finally:
        for tmp in (list_txt, meta_txt):
            try:
                os.remove(tmp)
            except OSError:
                pass
    _tag_series(config, full_path, fmt)
    return full_path


def _subtitle_cues(
    tts_jobs: list,
    chunk_durations: list[float],
    default_pause: float,
    post_speed: float = 1.0,
) -> list[tuple[float, float, str]]:
    """Builds (start, end, text) subtitle cues from the synthesized chunks.

    A chunk that packs several sentences is divided among them in proportion
    to their length, which keeps subtitles sentence-sized without forcing the
    TTS model to speak one sentence per call.
    """
    speed = post_speed if post_speed and post_speed > 0 else 1.0
    cues: list[tuple[float, float, str]] = []
    cursor = 0.0
    last_row = None
    for job, duration in zip(tts_jobs, chunk_durations):
        if getattr(job, "row_id", None):
            end = (cursor + duration) / speed
            if job.row_id == last_row:
                cues[-1] = (cues[-1][0], end, job.display)
            else:
                cues.append((cursor / speed, end, job.display))
            last_row = job.row_id
            cursor += duration + job.pause_after
            continue
        if isinstance(job, str):
            sentences: tuple[str, ...] = (job,)
            pause_after = default_pause
        else:
            sentences = tuple(job.sentences) or (job.text,)
            pause_after = job.pause_after
        total_chars = sum(len(s) for s in sentences) or 1
        offset = cursor
        for sentence in sentences:
            share = duration * len(sentence) / total_chars
            cues.append((offset / speed, (offset + share) / speed, sentence))
            offset += share
        cursor += duration + pause_after
    return cues


def _generate_subtitles(
    config: AudiobookConfig,
    chapter: ExtractedChapter,
    idx: int,
    tts_jobs: list,
    chunk_durations: list[float],
    log: Callable[[str], None],
    post_speed: float = 1.0,
) -> None:
    """Generate LRC, SRT, and VTT subtitle files for one chapter.

    Called asynchronously via _subtitle_executor. All three formats are
    written in a single call. Failures are caught per-format and logged as
    warnings — subtitle files are non-critical output.

    Args:
        config: AudiobookConfig controlling which formats to export.
        chapter: ExtractedChapter providing the chapter title.
        idx: Chapter number used in log messages and filename generation.
        tts_jobs: Chunks in chapter order — ``SpeechChunk`` objects, or plain
            strings (each followed by ``config.pause``).
        chunk_durations: Duration in seconds for each chunk in tts_jobs.
        log: Callable for progress reporting.
        post_speed: Time-stretch applied to the chapter after synthesis.
    """
    cues = _subtitle_cues(tts_jobs, chunk_durations, float(config.pause), post_speed)

    # ── Generate LRC timed lyrics ─────────────────────────────────────────
    if config.export_lrc:
        lrc_name = make_safe_filename(chapter.title, idx, config.output_dir, ".lrc")
        lrc_path = os.path.join(config.output_dir, lrc_name)
        try:
            with open(lrc_path, "w", encoding="utf-8") as fh:
                for start, _end, text in cues:
                    m, s = divmod(start, 60)
                    fh.write(f"[{int(m):02d}:{s:05.2f}]{text}\n")
            log(f"  [Ch{idx}] LRC exported → {lrc_name}")
        except Exception as e:
            log(f"  [Ch{idx}] LRC export failed: {e}")

    # ── Generate SRT timed subtitles ──────────────────────────────────────
    if config.export_srt:
        srt_name = make_safe_filename(chapter.title, idx, config.output_dir, ".srt")
        srt_path = os.path.join(config.output_dir, srt_name)
        try:
            from audiobook_factory.utils import seconds_to_srt_time
            with open(srt_path, "w", encoding="utf-8") as fh:
                for i, (start, end, text) in enumerate(cues, 1):
                    fh.write(f"{i}\n{seconds_to_srt_time(start)} --> {seconds_to_srt_time(end)}\n{text}\n\n")
            log(f"  [Ch{idx}] SRT exported → {srt_name}")
        except Exception as e:
            log(f"  [Ch{idx}] SRT export failed: {e}")

    # ── Generate WebVTT timed subtitles ───────────────────────────────────
    if config.export_vtt:
        vtt_name = make_safe_filename(chapter.title, idx, config.output_dir, ".vtt")
        vtt_path = os.path.join(config.output_dir, vtt_name)
        try:
            from audiobook_factory.utils import seconds_to_vtt_time
            with open(vtt_path, "w", encoding="utf-8") as fh:
                fh.write("WEBVTT\n\n")
                for i, (start, end, text) in enumerate(cues, 1):
                    fh.write(f"{i}\n{seconds_to_vtt_time(start)} --> {seconds_to_vtt_time(end)}\n{text}\n\n")
            log(f"  [Ch{idx}] WebVTT exported → {vtt_name}")
        except Exception as e:
            log(f"  [Ch{idx}] WebVTT export failed: {e}")


def _await_subtitle_futures(
    futures: list[tuple[int, concurrent.futures.Future]],
    cancel_token: CancelToken | None = None,
) -> None:
    """Waits for all subtitle generation tasks to complete.

    Cancels pending futures if cancel_token.is_cancelled. Logs warnings
    for timeouts and errors — subtitle files are non-critical output.

    Args:
        futures: List of (chapter_idx, Future) pairs to await.
        cancel_token: Optional token checked before awaiting each future.
    """
    for chapter_num, future in futures:
        if cancel_token is not None and cancel_token.is_cancelled:
            future.cancel()
            continue
        try:
            future.result(timeout=30.0)
        except concurrent.futures.CancelledError:
            pass
        except concurrent.futures.TimeoutError:
            logger.warning(
                "Subtitle generation timed out for chapter %d.", chapter_num
            )
        except Exception as exc:
            logger.warning(
                "Subtitle generation failed for chapter %d: %s", chapter_num, exc
            )
