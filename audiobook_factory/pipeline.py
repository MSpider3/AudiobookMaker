"""
audiobook_factory/pipeline.py
================================
Thread-safe audiobook generation orchestrator.

New in this version
-------------------
- Audiobookshelf-compatible filenames via filename_sanitizer.make_safe_filename()
- preview_mode      — returns chapter stats table without calling TTS
- export_text       — writes a .txt file per chapter alongside the audio
- pronunciation_map — regex search-replace applied to text before TTS
- tts_provider_name — selects which provider to use (currently: "qwen")
- TTS logic delegated to tts_providers.get_tts_provider()
"""
from __future__ import annotations

import asyncio
import atexit
import concurrent.futures
import dataclasses
import hashlib
import json
import logging
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed, CancelledError
from typing import Callable, Any, TYPE_CHECKING

import regex  # third-party; unlike `re` it supports a match timeout
import soundfile as sf

from audiobook_factory import voice_palette

if TYPE_CHECKING:
    from audiobook_factory.tts_providers.base_tts_provider import BaseTTSProvider

logger = logging.getLogger(__name__)

_subtitle_executor: concurrent.futures.ThreadPoolExecutor = (
    concurrent.futures.ThreadPoolExecutor(
        max_workers=2,
        thread_name_prefix="audiobookmaker_subtitles",
    )
)
atexit.register(_subtitle_executor.shutdown, wait=True)

# ── project root & temp folder ────────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent
_TEMP_DIR = _ROOT / "temp"
_TEMP_DIR.mkdir(parents=True, exist_ok=True)

# Re-exported: older code and tests import these names from this module.
from audiobook_factory.config import (  # noqa: F401
    AudiobookConfig,
    CancelToken,
    _CONFIG_SCHEMA_VERSION,
    _MAX_SPEED,
    _MIN_SPEED,
    _RETIRED_PROVIDERS,
    _VALID_OUTPUT_FORMATS,
    _VALID_PARALLEL_MODES,
    _VALID_QUANTIZATION_MODES,
    _VALID_VERIFY_MODES,
    validate as _validate_config,
)
from audiobook_factory.chunk_planner import _chunk  # noqa: F401
from audiobook_factory.notify import notify
from audiobook_factory.session_guard import SessionGuard
from audiobook_factory.credits import add_credit_tasks, is_credit_entry, without_credits
from audiobook_factory.retail_check import run_retail_check
from audiobook_factory.review_report import run_review_report
from audiobook_factory import chunk_store
from audiobook_factory.narration_delivery import Direction, with_emphasis
from audiobook_factory.utils import _check_rust, _cleanup_chunk_files, format_hms as _format_hms  # noqa: F401
from audiobook_factory.text_extractor import ExtractedChapter
from audiobook_factory.text_processing import smart_sentence_splitter
from audiobook_factory.filename_sanitizer import make_safe_filename
from audiobook_factory.book_metadata import export_to_audiobookshelf, looks_like_image as _looks_like_image, extra_tags, tag_mp4_series
from audiobook_factory.progress_io import (
    read_progress_file,
    write_progress_file,
    update_chapter_status,
    update_chapter_chunks,
    update_chapter_fields,
    update_chapter_retry,
    _progress_lock,
    _write_unlocked,
)

_MINIMUM_CHAPTER_WAV_BYTES: int = 10_000

_CANCELLED_ERRORS: tuple[type[BaseException], ...] = (CancelledError, asyncio.CancelledError)
# chapter_pipeline / gpu_pool raise asyncio.CancelledError (a BaseException),
# ThreadPoolExecutor raises concurrent.futures.CancelledError. Both mean "stop".

_CHUNK_CACHE_KEY_FILE: str = "chunk_cache.key"
_VOICE_DIR_NAME: str = "voice"
_CHUNK_NOVOICE_KEY_FILE: str = "chunk_cache_novoice.key"
_NARRATION_CACHE_FILE: str = "narration_chunks.json"
# Sidecar in each chapter temp dir recording what its cached chunk WAVs were
# synthesized from, so a resume never splices in audio made from other
# text, another voice, or different TTS settings.

_BITRATE_FORMATS: tuple[str, ...] = ("mp3", "m4b", "m4a", "aac", "ogg")
# Lossy formats whose bitrate is driven by AudiobookConfig.bitrate_kbps.

_CHAPTER_MARKER_FORMATS: tuple[str, ...] = ("m4b", "m4a", "mp4", "mov", "mp3", "ogg", "webm")
# Containers that can carry chapter markers in a combined (single-file) book.
_COVER_FORMATS: tuple[str, ...] = ("m4b", "m4a", "mp4", "mp3", "flac")
# Containers a cover image can be attached to when combining.

_MAX_PRONUNCIATION_PATTERN_CHARS: int = 200
# Per pattern per call: generous for normal rules on a chapter, short enough that a ReDoS pattern cannot stall a worker.
_PRONUNCIATION_REGEX_TIMEOUT_SEC: float = 1.0
_MAX_TRANSCRIPT_BYTES: int = 64 * 1024

_ETA_REPORT_INTERVAL_SEC: float = 60.0
_ETA_MIN_SHARE: float = 0.02
# Below this share of the work the extrapolation is too noisy to print.
_SUMMARY_MAX_FLAGGED_PER_CHAPTER: int = 5

# A transcript this short may be a file path typed where the words belong.
_MAX_PATH_LIKE_TRANSCRIPT_CHARS: int = 1024
# Narration runs at two to three words a second; outside this range the
# transcript cannot be what is said in the reference clip.
_MIN_TRANSCRIPT_WORDS_PER_SECOND: float = 0.5
_MAX_TRANSCRIPT_WORDS_PER_SECOND: float = 6.0


def _mark_chapter_completed(progress_path: str, chapter_num: int, output_wav_path: str) -> None:
    """Validates chapter output WAV and marks chapter completed in progress JSON.

    Enforces file existence and minimum file size (_MINIMUM_CHAPTER_WAV_BYTES).
    Does not update status if file is missing or corrupted.
    """
    if not output_wav_path or not os.path.exists(output_wav_path):
        logger.warning(
            "[Pipeline] Cannot mark chapter %d completed — file not found: %s",
            chapter_num, output_wav_path,
        )
        return
    size = os.path.getsize(output_wav_path)
    if size < _MINIMUM_CHAPTER_WAV_BYTES:
        logger.warning(
            "[Pipeline] Cannot mark chapter %d completed — WAV size too small (%d < %d bytes): %s",
            chapter_num, size, _MINIMUM_CHAPTER_WAV_BYTES, output_wav_path,
        )
        return
    try:
        update_chapter_status(progress_path, chapter_num, "completed", reset_chunks=True)
    except Exception as exc:
        logger.debug("[Pipeline] Could not update chapter %d status in %s: %s", chapter_num, progress_path, exc)


def _finalize_progress_file(progress_path: str, chapters: list) -> None:
    """Writes top-level generation_summary to progress JSON on run completion."""
    if not os.path.exists(progress_path):
        return
    try:
        with _progress_lock(progress_path):
            data = read_progress_file(progress_path)
            chapter_entries = data.get("chapters", [])
            completed_count = sum(1 for c in chapter_entries if c.get("status") == "completed")
            failed_entries = [c for c in chapter_entries if c.get("status") == "failed"]
            failed_count = len(failed_entries)
            failed_chapters = [c.get("num") for c in failed_entries if c.get("num") is not None]
            total_ch = len(chapter_entries) if chapter_entries else len(chapters)
            all_complete = (completed_count == total_ch and total_ch > 0)

            from datetime import datetime, timezone
            data["generation_summary"] = {
                "total_chapters": total_ch,
                "completed_count": completed_count,
                "failed_count": failed_count,
                "failed_chapters": failed_chapters,
                "all_complete": all_complete,
                "finalized_at": datetime.now(timezone.utc).isoformat(),
            }
            _write_unlocked(progress_path, data)
    except Exception as exc:
        logger.warning("[Pipeline] Could not finalize progress file %s: %s", progress_path, exc)



_MAX_PARALLEL_CHAPTERS: int = 0
# 0 = auto (matches GPU count). >0 = override. Set at module level.

def _get_chapter_parallelism(
    pool: Any,
    config: AudiobookConfig | None = None,
) -> int:
    """Returns the number of chapters to process simultaneously.

    When parallel_mode="chunks": returns 1, meaning one
    chapter is processed at a time with ALL GPUs splitting its chunks
    via Stage A's static contiguous distribution. pinned_device=None
    must be passed to the chapter pipeline for this to take effect.

    When parallel_mode="chapters": returns pool.device_count, meaning
    multiple chapters run simultaneously with each chapter pinned to
    one GPU. Each chapter uses only its assigned GPU.

    When parallel_mode="auto" (default): returns pool.device_count as the
    upper bound; how many GPUs each chapter really gets is decided per
    chapter by ``_gpus_wanted`` (see ``_run_chapters_auto``).

    Args:
        pool: The active ProviderPool with device count information.
        config: AudiobookConfig controlling parallelism mode.
                If None, defaults to "auto" behavior.

    Returns:
        Integer >= 1. Number of concurrent chapter pipelines.
    """
    if pool is None or not hasattr(pool, "device_count") or pool.device_count <= 0:
        return 1

    if _MAX_PARALLEL_CHAPTERS > 0:
        return min(_MAX_PARALLEL_CHAPTERS, pool.device_count)

    parallel_mode = getattr(config, "parallel_mode", "auto")

    if parallel_mode == "chapters":
        logger.info(
            "[pipeline] Chapter-mode: %d chapters simultaneously, "
            "one GPU per chapter.",
            pool.device_count,
        )
        return pool.device_count

    if parallel_mode == "auto":
        logger.info(
            "[pipeline] Auto-mode: up to %d chapters simultaneously; each "
            "chapter gets as many GPUs as it has batches to fill.",
            pool.device_count,
        )
        return pool.device_count

    # Default: "chunks" mode — one chapter at a time, all GPUs
    # split the chapter's chunks across devices.
    logger.info(
        "[pipeline] Chunk-mode: 1 chapter at a time, all %d GPU(s) "
        "splitting chunks via Stage A static distribution.",
        pool.device_count,
    )
    return 1


# ══════════════════════════════════════════════════════════════════════════════
# Pronunciation helper
# ══════════════════════════════════════════════════════════════════════════════

def _apply_pronunciation(text: str, pron_map: dict) -> str:
    """Apply all regex search-replace pairs to *text* before TTS.

    Over-long patterns are treated as literal strings. Other patterns run
    under a per-call timeout (``regex`` package), so a catastrophic pattern
    such as ``(a+)+$`` cannot hang the worker: on timeout it is applied as a
    literal string instead.
    """
    for pattern, replacement in pron_map.items():
        if len(pattern) > _MAX_PRONUNCIATION_PATTERN_CHARS:
            logger.warning("[pipeline] Pronunciation pattern treated as literal (too long): %.60r", pattern)
            text = text.replace(pattern, replacement)
            continue
        try:
            text = regex.sub(pattern, replacement, text, timeout=_PRONUNCIATION_REGEX_TIMEOUT_SEC)
        except TimeoutError:
            logger.warning("[pipeline] Pronunciation pattern timed out; treated as literal: %.60r", pattern)
            text = text.replace(pattern, replacement)
        except regex.error:
            # Treat as literal string if the pattern is invalid.
            text = text.replace(pattern, replacement)
    return text


# ══════════════════════════════════════════════════════════════════════════════
# Preview mode
# ══════════════════════════════════════════════════════════════════════════════

def preview_chapters(
    chapters:   list[ExtractedChapter],
    log_queue:  "queue.Queue[str]",
) -> list[dict]:
    """
    Preview mode — return a list of chapter-info dicts without generating audio.

    Returns
    -------
    List of { "idx", "title", "chars", "words", "sentences" } dicts.
    """
    rows = []
    total_chars = 0

    for idx, ch in enumerate(chapters, 1):
        chars  = len(ch.text)
        words  = len(ch.text.split())
        sents  = len(smart_sentence_splitter(ch.text, 9999))  # count only
        total_chars += chars
        rows.append({
            "idx":       idx,
            "title":     ch.title,
            "chars":     chars,
            "words":     words,
            "sentences": sents,
        })
        log_queue.put(
            f"[Preview] Ch {idx:>3}: {ch.title[:50]:<50} "
            f"| {chars:>7,} chars | {words:>6,} words"
        )

    log_queue.put(f"\n[Preview] Total characters: {total_chars:,}")
    log_queue.put(f"[Preview] Total chapters:   {len(rows)}")
    return rows


# ══════════════════════════════════════════════════════════════════════════════
# Main orchestrator
# ══════════════════════════════════════════════════════════════════════════════

def _chapter_batch_size(pool: Any, config: AudiobookConfig) -> int:
    """How many chunks one GPU synthesizes per provider call, for scheduling.

    An engine that speaks one chunk at a time counts as batch size 1: every
    extra GPU helps it from the second chunk on.
    """
    explicit = int(getattr(config, "batch_size", 0) or 0)
    if explicit > 0:
        return explicit
    try:
        from audiobook_factory.tts_providers import provider_info

        if not provider_info(config.tts_provider_name).supports_batch:
            return 1
    except Exception as exc:
        logger.debug("Could not read provider info for scheduling: %s", exc)
    from audiobook_factory.gpu_pool import GPUDetector

    sizes = [
        GPUDetector.suggest_batch_size(device, config.max_len, getattr(config, "vram_headroom_gb", 2.0))
        for device in getattr(pool, "devices", [])
    ]
    return max(1, min(sizes)) if sizes else 1


def _gpus_wanted(chapter: ExtractedChapter, config: AudiobookConfig, batch_size: int, device_count: int) -> int:
    """How many GPUs a chapter can keep busy.

    A batch takes about the same time whatever its size, so a chapter that
    fits in one batch is no faster on two GPUs than on one; it is better to
    give the second GPU another chapter. A chapter of several batches is
    shared, one GPU per batch up to the number of GPUs.
    """
    from audiobook_factory.chunk_planner import plan_chunks

    if getattr(chapter, "narration_chunks", None) is not None:
        return max(1, min(device_count, -(-len(chapter.narration_chunks) // max(1, batch_size))))
    try:
        chunks = len(plan_chunks(
            chapter.text, getattr(chapter, "sentences", None), config.max_len,
            config.pause, getattr(config, "para_pause", config.pause),
            pack_sentences=getattr(config, "pack_sentences", True),
            narration_pacing=getattr(config, "narration_pacing", False),
        ))
    except Exception as exc:
        logger.debug("Could not count chunks of %r for scheduling: %s", chapter.title, exc)
        return device_count
    return max(1, min(device_count, -(-chunks // max(1, batch_size))))


def _run_chapters_auto(
    tasks: list[tuple[int, ExtractedChapter]],
    devices: list[str],
    wanted: dict[int, int],
    process: Callable[[tuple[int, ExtractedChapter], Any], Any],
    cancel: CancelToken,
    log: Callable[[str], None],
) -> None:
    """Runs chapters with ``parallel_mode="auto"``.

    Free GPUs are handed to the next chapter (in book order) that needs no
    more than are free. A chapter that wants every GPU therefore waits until
    the short ones ahead of and behind it have used the single free GPUs,
    and then runs on all of them: nothing idles next to a long chapter.

    Parameters
    ----------
    tasks : list[tuple[int, ExtractedChapter]]
        Chapters in book order.
    devices : list[str]
        Devices of the provider pool.
    wanted : dict[int, int]
        GPUs each chapter number can keep busy (1..len(devices)).
    process : Callable
        ``process(task, pinned)`` where *pinned* is None for all GPUs, one
        device string, or a tuple of device strings.
    cancel : CancelToken
        Cooperative cancellation.
    log : Callable[[str], None]
        Run log.
    """
    free = list(devices)
    pending = list(tasks)
    state = threading.Condition()
    running = 0

    def _run(task: tuple[int, ExtractedChapter], taken: list[str]) -> None:
        nonlocal running
        pinned: Any = None if len(taken) == len(devices) else taken[0] if len(taken) == 1 else tuple(taken)
        try:
            process(task, pinned)
        except _CANCELLED_ERRORS:
            cancel.cancel()
        except Exception as exc:
            log(f"[Pipeline] Chapter execution error: {exc}")
        finally:
            with state:
                free.extend(taken)
                # Keep the pool's own order so the same GPUs pair up again.
                free.sort(key=devices.index)
                running -= 1
                state.notify_all()

    with ThreadPoolExecutor(max_workers=len(devices)) as executor:
        while not cancel.is_cancelled:
            with state:
                if not pending:
                    break
                task = next((t for t in pending if wanted.get(t[0], 1) <= len(free)), None)
                if task is None:
                    # Every free GPU is too few for what is left; wait for more.
                    state.wait(timeout=0.5)
                    continue
                count = max(1, min(len(devices), wanted.get(task[0], 1)))
                taken = [free.pop(0) for _ in range(count)]
                pending.remove(task)
                running += 1
            executor.submit(_run, task, taken)
        with state:
            while running:
                state.wait(timeout=0.5)


def _transcript_from_file(value: str, voice_file: str = "") -> str | None:
    """Returns the text of *value* when it names a readable text file, else None.

    A transcript field holds the words spoken in the reference clip, but a
    path to a ``.txt`` file is an easy thing to put there instead. Taken
    literally the path becomes the "words" of the clip, and cloning engines
    then cut chunks short, ramble or go silent.

    Only a ``.txt`` file of at most ``_MAX_TRANSCRIPT_BYTES`` that sits in
    the same directory as the voice clip is read (an empty file gives ``""``).
    An existing file that is refused also gives ``""`` with a warning, so the
    path itself never becomes the transcript and the field cannot be used to
    read arbitrary server files. ``None`` means the value is not a file path.
    """
    candidate = value.strip()
    if not candidate or "\n" in candidate or len(candidate) > _MAX_PATH_LIKE_TRANSCRIPT_CHARS:
        return None
    path = os.path.expanduser(candidate)
    if not os.path.isfile(path):
        return None
    try:
        resolved = Path(path).resolve()
        allowed = voice_file and resolved.parent == Path(voice_file).resolve().parent
        if resolved.suffix.lower() != ".txt" or not allowed or resolved.stat().st_size > _MAX_TRANSCRIPT_BYTES:
            logger.warning("[pipeline] Ignoring transcript file %s: must be a .txt (max %d bytes) next to the voice clip.",
                           resolved.name, _MAX_TRANSCRIPT_BYTES)
            return ""
        with open(resolved, encoding="utf-8-sig", errors="replace") as fh:
            return fh.read().strip()
    except OSError:
        return ""


def _clip_seconds(path: str) -> float | None:
    """Duration of an audio file, or None when it cannot be read."""
    try:
        info = sf.info(path)
        return info.frames / float(info.samplerate) if info.samplerate else None
    except Exception:
        return None


def _file_size(value: str) -> int:
    """Size in bytes of the file at *value* (``~`` expanded), or -1 when unreadable."""
    try:
        return os.path.getsize(os.path.expanduser(value.strip()))
    except OSError:
        return -1


def _resolve_voice_transcript(config: AudiobookConfig, log: Callable[[str], None]) -> None:
    """Normalises ``config.voice_transcript`` and warns when it cannot be right.

    A transcript that is really a path to a text file is replaced by that
    file's contents. A transcript whose length does not fit the clip (far too
    few or too many words for its duration) is reported: prompt-based cloning
    aligns the clip with these words, so a wrong transcript ruins every chunk.
    """
    transcript = (getattr(config, "voice_transcript", "") or "").strip()
    if not transcript:
        return
    from_file = _transcript_from_file(transcript, config.voice_file or "")
    if from_file is not None:
        name = os.path.basename(transcript)
        # An accepted but empty .txt is "empty"; any other "" came from a refused file.
        refused = not from_file and not (name.lower().endswith(".txt") and _file_size(transcript) == 0)
        if refused:
            log(
                f"[Pipeline] ⚠ Ignoring the voice transcript file {name}: it must be a .txt of at "
                "most 64 KiB next to the voice clip. Using no transcript."
            )
        else:
            log(
                f"[Pipeline] The voice transcript is a file path; using the text inside "
                f"{name} ({len(from_file.split())} words)."
            )
        config.voice_transcript = transcript = from_file
        if not transcript:
            return

    seconds = _clip_seconds(config.voice_file) if config.voice_file else None
    words = transcript.split()
    # Word counts only mean something for scripts that put spaces between words.
    if not seconds or seconds < 1.0 or not transcript.isascii():
        return
    rate = len(words) / seconds
    if rate < _MIN_TRANSCRIPT_WORDS_PER_SECOND or rate > _MAX_TRANSCRIPT_WORDS_PER_SECOND:
        log(
            f"[Pipeline] ⚠ The voice transcript has {len(words)} word(s) for a "
            f"{seconds:.0f}-second clip. It must be the exact words spoken in the clip; "
            "a transcript that does not match makes cloned speech cut off, ramble or go silent. "
            "Fix it, or clear it to let the engine work without one."
        )


def run_pipeline(
    config:      AudiobookConfig,
    chapters:    list[ExtractedChapter],
    log_queue:   "queue.Queue[str]",
    prog_queue:  "queue.Queue[tuple[int,int]]",
    cancel:      CancelToken | None = None,
) -> list[str]:
    """Run the pipeline and send the optional "done" / "failed" notification (see notify.py)."""
    started = time.monotonic()
    cancel = cancel or CancelToken()
    guard_log = log_queue.put if log_queue is not None else logger.info
    guard = SessionGuard(cancel, config.output_dir, guard_log)  # no-op off Kaggle/Colab
    guard.start()
    outcome: dict[str, list[int]] = {}
    try:
        files = _run_pipeline(config, chapters, log_queue, prog_queue, cancel, outcome=outcome)
    except Exception as exc:  # cancellation is a BaseException and is not reported
        if not config.preview_mode and not cancel.is_cancelled:
            notify("failed", f"Audiobook failed: {config.book_title}", f"{type(exc).__name__}: {str(exc)[:300]}")
        raise
    finally:
        guard.finish()
    # Here so that stopped and early-return runs get one too; after the guard has saved progress.
    if not config.preview_mode:
        run_review_report(config, guard_log)
    # A cancelled run returns normally with the files saved so far: not "done".
    if config.preview_mode or cancel.is_cancelled:
        return files
    failed = outcome.get("failed_chapters", [])
    elapsed = _format_hms(time.monotonic() - started)
    if failed or not files:
        notify(
            "partial", f"Audiobook incomplete: {config.book_title}",
            f"{len(failed)} chapter(s) failed {failed[:20]}; {len(files)} file(s) in {elapsed}",
        )
    else:
        notify("done", f"Audiobook done: {config.book_title}", f"{len(files)} file(s) in {elapsed}")
    return files


def _run_pipeline(
    config:      AudiobookConfig,
    chapters:    list[ExtractedChapter],
    log_queue:   "queue.Queue[str]",
    prog_queue:  "queue.Queue[tuple[int,int]]",
    cancel:      CancelToken | None = None,
    outcome:     dict[str, list[int]] | None = None,
) -> list[str]:
    """
    Run the full audiobook generation pipeline.

    Returns list of output file paths (one per chapter).
    In preview_mode returns an empty list (no audio files generated).
    ``outcome``, if given, receives ``failed_chapters``: chapters of this run
    without an output file.
    """
    _validate_config(config)

    numbered = _number_chapters(without_credits(chapters))
    if config.narration_script is not None or config.contextual_pronunciation or config.narration_dictionary:
        from .narration_book import plan_book

        planned = plan_book(numbered, config)
        numbered = [(num, dataclasses.replace(chapter, num=num, narration_chunks=planned.get(num)))
                    for num, chapter in numbered]

    rebuild_only = _is_rebuild_only(config)  # re-mastering kept chunks: no clip, no model
    if config.voice_palette and not rebuild_only:
        voice_palette.check(config)

    from audiobook_factory.preflight import run_preflight_checks, PreflightError

    recommended_dtype = "float16"
    check_clip = bool(config.voice_file) and not rebuild_only and not config.voice_palette
    try:
        preflight = run_preflight_checks(
            voice_ref=config.voice_file if check_clip else None,
            check_voice_ref=check_clip,
            cpu_only=_wants_cpu(config),
        )
        recommended_dtype = preflight.recommended_dtype
    except PreflightError as exc:
        for error in exc.result.errors:
            logger.error("[Pipeline] Pre-flight failed: %s", error)
        raise

    if cancel is None:
        cancel = CancelToken()

    def log(msg: str):
        log_queue.put(msg)
        logger.info(msg)

    def progress(cur: float, total: int):
        prog_queue.put((cur, float(total)))

    os.makedirs(config.output_dir, exist_ok=True)
    total = len(chapters)

    # ── Preview mode ──────────────────────────────────────────────────────────
    if config.preview_mode:
        log(f"[Pipeline] Preview mode — {total} chapter(s)")
        preview_chapters(chapters, log_queue)
        progress(total, total)
        return []

    from audiobook_factory.tts_providers import get_tts_provider, provider_info

    engine = provider_info(config.tts_provider_name)
    # Providers that change speed themselves get config.speed; for the rest
    # the finished chapter is time-stretched while it is encoded.
    post_speed = 1.0 if engine.supports_speed else _clamp_speed(config.speed)

    _resolve_voice_transcript(config, log)
    # After the transcript: a transcript .txt must sit next to the original clip.
    if not rebuild_only:
        config = _stash_voice_clip(config, log)
        config = _stash_cover_image(config, log)
    saved_voice: dict[str, str] = {}  # what the user chose, when the palette takes its place for this run
    if config.voice_palette:
        if not rebuild_only:
            config = voice_palette.stash(config, log)
            if config.verify_voice:
                voice_palette.compare(config, log)
        saved_voice = {"voice_file": config.voice_file, "voice_transcript": config.voice_transcript}
        config = voice_palette.reference(config)  # neutral.wav is also the identity for voice checks

    log(f"[Pipeline] Starting — {total} chapter(s)")
    log(f"[Pipeline] Output  : {config.output_dir}")
    log(f"[Pipeline] Format  : {config.output_format}")
    log(f"[Pipeline] Engine  : {engine.display_name}")
    if not engine.commercial_use:
        log(f"[Pipeline] ⚠ {engine.display_name} weights are licensed {engine.license} — non-commercial use only.")
    if config.narration_script is not None:
        unreviewed = [str(num) for num, chapter in numbered if chapter.narration_chunks is None]
        if unreviewed:
            log(f"[Pipeline] No reviewed rows for chapter(s) {', '.join(unreviewed)}: narrating them without a script.")
    if config.pronunciation_map:
        log(f"[Pipeline] Pronunciation fixes: {len(config.pronunciation_map)}")
        from audiobook_factory.pronunciation_book import validate_rules
        for warning in validate_rules(config.pronunciation_map, [c.text for c in chapters]):
            log(f"[Pipeline] ⚠ {warning}")
    if config.export_text:
        log("[Pipeline] Text export: enabled")

    # ── Progress tracking setup ───────────────────────────────────────────────
    progress_name = "generation_progress.json"
    prog_path_out = os.path.join(config.output_dir, progress_name)
    prog_path_tmp = os.path.join(str(_TEMP_DIR), progress_name)

    if config.force_reprocess:
        log("[Pipeline] 🔄 Force reprocess enabled. Clearing old progress.")
        for p in [prog_path_out, prog_path_tmp]:
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError as exc:
                    logger.debug("Could not remove %s: %s", p, exc)

    # ── Build per-chapter tasks ───────────────────────────────────────────────
    # Chapters reloaded from a progress file already hold earlier credit entries
    # (number 0 would make _number_chapters renumber the whole book).
    tasks = add_credit_tasks(numbered, config)
    total = len(tasks)
    redo = {int(n) for n in (getattr(config, "redo_chapters", None) or []) if re.fullmatch(r"-?[0-9]+", str(n).strip())}

    from dataclasses import asdict
    settings_dict = {}
    try:
        settings_dict = dict(asdict(config))
        # One-shot instructions describe this run, not the book: saved back
        # they would wipe or redo finished chapters on every later resume.
        settings_dict.update(force_reprocess=False, redo_chapters=[], redo_flagged=False, redo_chunks={},
                             preview_mode=False, **saved_voice)
    except Exception as e:
        logger.warning("Error serializing config: %s", e)

    try:
        previous = read_progress_file(prog_path_out)
    except (FileNotFoundError, ValueError):
        previous = {}

    progress_data = dict(previous)
    progress_data["book_title"] = previous.get("book_title") or config.book_title
    progress_data["book_path"] = previous.get("book_path") or getattr(config, "book_path", "")
    progress_data["voice_file"] = previous.get("voice_file") or saved_voice.get("voice_file", config.voice_file)
    # The settings of the latest run win, so a later CLI resume uses them.
    progress_data["settings"] = settings_dict or previous.get("settings") or {}
    if settings_dict and previous.get("book_title") == config.book_title:
        from .narration_book import retain_rows

        # A run on some chapters must not discard the other chapters' edits.
        settings_dict["narration_script"] = retain_rows(
            (previous.get("settings") or {}).get("narration_script"),
            settings_dict.get("narration_script"), {num for num, _ in numbered},
        )
    narration_keys = _narration_keys(config, tasks)
    progress_data["chapters"] = _reconcile_chapter_entries(previous.get("chapters", []), tasks, narration_keys)
    if rebuild_only and narration_keys:
        # A lost reference or a new pause changes the publication key. The
        # speech-only key still has to match before we touch saved progress.
        requested = chunk_store.normalize_redo(config.redo_chunks)
        for num, chapter in tasks:
            if num in requested and (problem := _flagged_redo_problem(config, chapter, num, [])):
                log(f"  [Ch{num}] Can't rebuild narration: {problem}.")
                return []
    try:
        write_progress_file(prog_path_out, progress_data)
    except OSError as e:
        logger.warning("Error writing progress json: %s", e)

    # Sync to temp for user visibility
    try:
        write_progress_file(prog_path_tmp, progress_data)
    except OSError as exc:
        logger.debug("Could not sync progress to temp: %s", exc)

    status_by_num: dict[int, str] = {
        int(entry["num"]): entry.get("status", "pending") for entry in progress_data["chapters"]
        if chunk_store.is_index(entry.get("num", ""))
    }

    # Chapter number → flagged chunk indices to re-synthesize in this run.
    redo_flagged: dict[int, list[int]] = {}
    if getattr(config, "redo_flagged", False) and not config.force_reprocess:
        run_nums = {num for num, _ in tasks} - redo
        for entry in progress_data["chapters"]:
            indices = _flagged_chunk_indices(entry)
            if indices and entry.get("num") in run_nums and entry.get("status") == "completed":
                redo_flagged[int(entry["num"])] = indices
        if redo_flagged:
            log("[Pipeline] 🩹 Redoing flagged chunks: " + ", ".join(
                f"chapter {num} ({len(indices)})" for num, indices in sorted(redo_flagged.items())
            ))
        else:
            log("[Pipeline] No flagged chunks to redo in the chapters of this run.")
    # The chunk editor names chunks (or a chapter to rebuild, with an empty list) itself.
    if not config.force_reprocess:
        done = {int(e["num"]) for e in progress_data["chapters"]
                if chunk_store.is_index(e.get("num", "")) and e.get("status") == "completed"}
        wanted_nums = {n for n, _ in tasks} - redo
        for num, indices in chunk_store.normalize_redo(getattr(config, "redo_chunks", None)).items():
            if num in wanted_nums and (num in done or (rebuild_only and num in narration_keys)):
                redo_flagged[num] = sorted(set(redo_flagged.get(num, [])) | set(indices))
        if redo_flagged and not getattr(config, "redo_flagged", False):
            log("[Pipeline] 🩹 Remaking chunks: " + ", ".join(
                f"chapter {num} ({len(idx) or 'rebuild'})" for num, idx in sorted(redo_flagged.items())
            ))

    # A finished single-file book has no per-chapter files left (they are
    # removed once combined); without this check a re-run would see every
    # chapter as "completed but missing" and synthesize the whole book again.
    # Chapter files kept for a later flagged-chunk redo don't count while the
    # book is newer than all of them; a newer chapter file means a stale book.
    # A chunk redo or edit rebuilds the book, so it never takes this shortcut.
    if config.single_file_mode and not config.force_reprocess and not redo and not redo_flagged:
        combined_path = _combined_book_path(config)
        newest_chapter = _newest_chapter_file_mtime(config, tasks)
        if os.path.exists(combined_path) and all(
            status_by_num.get(num) == "completed" for num, _ in tasks
        ) and (
            newest_chapter is None
            or newest_chapter <= os.path.getmtime(combined_path)
        ):
            if newest_chapter is not None:
                run_nums = {num for num, _ in tasks}
                flagged_count = sum(
                    len(_flagged_chunk_indices(e)) for e in progress_data["chapters"] if e.get("num") in run_nums
                )
                log(
                    f"[Pipeline] Chapter files are kept because {flagged_count} chunk(s) are flagged; "
                    "--redo-flagged (or 'Redo flagged chunks') retries them."
                )
            log(f"[Pipeline] ⏩ Already complete: {os.path.basename(combined_path)}")
            progress(total, total)
            return [combined_path]

    # A chunk redo of a combined single-file book rebuilds every chapter from its
    # kept chunks (the chapter files are gone). A chapter with neither (chunks
    # deleted by "Finish book", an archive saved without chunks, a book made
    # before chunks were kept) would be re-synthesized whole, so nothing starts.
    if config.single_file_mode and not config.force_reprocess and not redo and redo_flagged \
            and os.path.exists(_combined_book_path(config)):
        unrebuildable = [
            num for num, chapter in tasks
            if not os.path.exists(os.path.join(config.output_dir, make_safe_filename(
                chapter.title, num, config.output_dir, f".{config.output_format}")))
            and _flagged_redo_problem(config, chapter, num, redo_flagged.get(num, [])) is not None
        ]
        if unrebuildable:
            log(
                "[Pipeline] ⚠ Can't remake chunks: chapter(s) "
                + ", ".join(str(num) for num in unrebuildable)
                + " of the combined book have neither a chapter file nor kept chunks, so the book can't be "
                "rebuilt from them. Redo the whole chapter(s) instead."
            )
            progress(total, total)
            return [_combined_book_path(config)]

    # ── Shared TTS Provider / GPU Pool Setup ──────────────────────────────────
    from audiobook_factory.chunk_verifier import ChunkVerifier
    from audiobook_factory.gpu_pool import GPUPoolManager

    # Free the Voice Studio's cached preview model (if any) before the
    # real generation run claims GPU memory for its own provider pool —
    # a leftover preview model from a different engine can otherwise
    # starve the pool warmup of VRAM.
    _cleanup_preview_provider()
    pool = None if rebuild_only else GPUPoolManager.instance().get_pool(
        provider_name=config.tts_provider_name,
        provider_factory=lambda dev: get_tts_provider(
            config.tts_provider_name, config, device=dev, dtype_override=recommended_dtype
        ),
        min_vram_gb=engine.min_vram_gb,
        gpu_count_override=config.gpu_count,
        # Taken with the pool so another engine cannot evict it before the run starts.
        begin_job=True,
        # A second book on the same engine with another model/precision must reload.
        load_key=_pool_load_key(config, recommended_dtype),
        cpu_only=_wants_cpu(config),
    )
    if pool is not None:
        log(f"[Pipeline] Devices : {', '.join(pool.devices)}")
    else:
        log("[Pipeline] Rebuild only: the TTS engine is not loaded.")

    verifier: Any = None
    subtitle_futures: list[tuple[int, concurrent.futures.Future]] = []
    # Until the run ends the pool stays loaded, even between chapters
    # (begin_job was taken by get_pool above); end_job runs in the finally below.
    try:
        verifier = ChunkVerifier(
            mode=getattr(config, "verify_chunks", "duration"),
            language=config.language,
            speed=config.speed if engine.supports_speed else 1.0,
            asr_model=getattr(config, "verify_asr_model", "openai/whisper-large-v3-turbo"),
            max_error_rate=getattr(config, "verify_max_wer", 0.3),
            # Preset-only engines don't clone the clip, so comparing with it would flag every chunk.
            voice_file=(config.voice_file or None) if engine.supports_voice_clone and not rebuild_only else None,
            check_voice=bool(getattr(config, "verify_voice", False)),
            min_voice_similarity=getattr(config, "verify_min_voice_similarity", 0.5),
        )
        if verifier.enabled:
            log(f"[Pipeline] Chunk verification: {verifier.mode}")

        output_files: list[str] = []
        output_order: dict[str, int] = {}
        _lock = threading.Lock()

        def _sort_outputs() -> None:
            # Filenames are "Chapter 10 - …", which sorts before "Chapter 2 - …"
            # lexicographically, so order by chapter number instead.
            output_files.sort(key=lambda p: (output_order.get(p, 0), p))

        subtitle_futures_lock = threading.Lock()

        positions = {num: position for position, (num, _) in enumerate(tasks, 1)}
        chapter_progress = {num: 0.0 for num, _ in tasks}
        eta = _EtaTracker(
            {
                num: max(1, len(chapter.text or "") or sum(len(s) for s in (chapter.sentences or [])))
                for num, chapter in tasks
                if status_by_num.get(num) != "completed" or config.force_reprocess or num in redo
                or num in redo_flagged
            },
            log,
        )

        def _update_chapter_prog(num, frac):
            with _lock:
                chapter_progress[num] = frac
                sum_frac = sum(chapter_progress.values())
                progress(sum_frac, total)
                eta.update(num, frac)

        def _process(num_chapter, pinned_device: str | tuple[str, ...] | None = None):
            num, chapter = num_chapter
            position = positions[num]
            if cancel.is_cancelled:
                return None

            ch_status = status_by_num.get(num, "pending")
            forced = config.force_reprocess or num in redo
            redo_chunks = redo_flagged.get(num) if not forced else None
            if redo_chunks is None and ch_status == "completed" and not forced and config.single_file_mode:
                # Chapter files of a combined single-file book are gone; the kept chunks rebuild one.
                gone = make_safe_filename(chapter.title, num, config.output_dir, f".{config.output_format}")
                if not os.path.exists(os.path.join(config.output_dir, gone)) \
                        and _flagged_redo_problem(config, chapter, num, []) is None:
                    redo_chunks = []
            if redo_chunks is not None:
                problem = _flagged_redo_problem(config, chapter, num, redo_chunks)
                if problem:
                    log(
                        f"  [Ch{num}] ⚠ Can't redo flagged chunk(s) {redo_chunks}: {problem}. "
                        f"Redo the whole chapter instead (CLI: --redo {num})."
                    )
                    redo_chunks = None

            if ch_status == "completed" and not forced and redo_chunks is None:
                log(f"[Chapter {position}/{total}] ⏩ Already completed. Skipping.")
                _update_chapter_prog(num, 1.0)
                # Find the existing file to return its path
                safe_name = make_safe_filename(chapter.title, num, config.output_dir, f".{config.output_format}")
                existing_path = os.path.join(config.output_dir, safe_name)
                if os.path.exists(existing_path):
                    with _lock:
                        output_files.append(existing_path)
                        output_order[existing_path] = num
                    return existing_path
                # File is missing — check user's preference
                if not getattr(config, "regen_missing", True):
                    log(f"  [Ch{num}] ⚠ Warning: Marked 'completed' but file not found. Skipping (regen_missing=False).")
                    return None
                log(f"  [Ch{num}] ⚠ Warning: Marked 'completed' but file not found. Re-generating.")

            if pool is None and redo_chunks is None:
                log(f"  [Ch{num}] ⏩ Rebuild-only run (no TTS engine): leaving this chapter alone.")
                return None
            log(f"\n[Chapter {position}/{total}] '{chapter.title}'")
            if redo_chunks:
                log(f"  [Ch{num}] 🩹 Re-synthesizing flagged chunk(s) {redo_chunks}; the rest comes from the cache.")
            elif redo_chunks is not None:
                log(f"  [Ch{num}] 🔧 Rebuilding the chapter from its kept chunks.")
            if forced and ch_status == "completed":
                for p in [prog_path_out, prog_path_tmp]:
                    update_chapter_status(p, num, "pending", reset_chunks=True)
            try:
                path = _process_chapter_with_retry(
                    config=config,
                    chapter=chapter,
                    idx=num,
                    total=total,
                    log=log,
                    cancel=cancel,
                    pool=pool,
                    prog_cb=lambda f: _update_chapter_prog(num, f),
                    pinned_device=pinned_device,
                    subtitle_futures=subtitle_futures,
                    subtitle_futures_lock=subtitle_futures_lock,
                    prog_path_out=prog_path_out,
                    prog_path_tmp=prog_path_tmp,
                    verifier=verifier,
                    post_speed=post_speed,
                    discard_cache=forced,
                    redo_chunks=redo_chunks,
                )
                if path:
                    with _lock:
                        if path not in output_files:
                            output_files.append(path)
                        output_order[path] = num
                    status_by_num[num] = "completed"
                    log(f"[Chapter {position}/{total}] ✅ → {os.path.basename(path)}")
                return path
            finally:
                _update_chapter_prog(num, 1.0)

        max_parallel = _get_chapter_parallelism(pool, config)
        if max_parallel > 1 and config.parallel_mode == "auto":
            batch_size = _chapter_batch_size(pool, config)
            wanted = {
                num: _gpus_wanted(chapter, config, batch_size, len(pool.devices)) for num, chapter in tasks
            }
            alone = sum(1 for count in wanted.values() if count == 1)
            log(
                f"[Pipeline] 🚀 Automatic GPU sharing: {alone} short chapter(s) take one GPU each, "
                f"{len(wanted) - alone} longer one(s) are split across GPUs (about {batch_size} chunks per batch)."
            )
            _run_chapters_auto(tasks, list(pool.devices), wanted, _process, cancel, log)
        elif max_parallel > 1:
            log(f"[Pipeline] 🚀 Inter-chapter parallelism active: processing up to {max_parallel} chapters simultaneously...")
            devices = pool.devices if pool else []
            with ThreadPoolExecutor(max_workers=max_parallel) as executor:
                futures = {}
                for i, t in enumerate(tasks):
                    if cancel.is_cancelled:
                        break
                    pinned = devices[i % len(devices)] if devices else None
                    fut = executor.submit(_process, t, pinned)
                    futures[fut] = t

                for future in as_completed(futures):
                    t = futures[future]
                    try:
                        future.result()
                    except _CANCELLED_ERRORS:
                        cancel.cancel()
                        break
                    except Exception as exc:
                        log(f"[Pipeline] Chapter execution error: {exc}")
        else:
            for t in tasks:
                if cancel.is_cancelled:
                    log("[Pipeline] ⛔ Cancelled.")
                    break
                _process(t, pinned_device=None)

        if not cancel.is_cancelled:
            progress(total, total)

        if cancel.is_cancelled:
            log(f"\n[Pipeline] ⛔ Cancelled — {len(output_files)} file(s) saved.")
            _sort_outputs()
            return output_files

        # ── End-of-Run Retry Pass ─────────────────────────────────────────────────
        if getattr(config, "retry_failed_at_end", True) and not cancel.is_cancelled:
            try:
                curr_prog = read_progress_file(prog_path_out)
                failed_nums = {
                    int(c["num"]) for c in curr_prog.get("chapters", [])
                    if c.get("status") == "failed" and chunk_store.is_index(c.get("num", ""))
                }
                failed_tasks = [t for t in tasks if t[0] in failed_nums]
                if failed_tasks:
                    log(f"\n[Pipeline] 🔄 End-of-run retry pass starting for {len(failed_tasks)} failed chapter(s)...")
                    for t in failed_tasks:
                        if cancel.is_cancelled:
                            break
                        for p in [prog_path_out, prog_path_tmp]:
                            update_chapter_status(p, t[0], "pending")
                        status_by_num[t[0]] = "pending"
                        _process(t, pinned_device=None)
            except Exception as exc:
                logger.warning("[Pipeline] End-of-run retry pass encountered error: %s", exc)

        _sort_outputs()
        _log_run_summary(prog_path_out, tasks, log)

        # ── Single File Mode (Combine all chapters) ───────────────────────────────
        # Credits of an earlier run (since switched off) are not book chapters finished elsewhere.
        credit_nums = {
            int(e["num"]) for e in progress_data["chapters"]
            if chunk_store.is_index(e.get("num", "")) and is_credit_entry(e.get("title", ""), e.get("num"), e.get("text", ""))
        }
        missing = _chapters_missing_output(
            {n: s for n, s in status_by_num.items() if n not in credit_nums}, tasks, output_order,
        )
        if config.single_file_mode and len(output_files) > 1 and missing:
            logger.warning(
                "[Pipeline] Not combining: chapter(s) %s did not finish; keeping the %d chapter file(s).",
                missing, len(output_files),
            )
            log(f"[Pipeline] ⚠ Single-file output skipped: chapter(s) {missing} missing or failed. Chapter files kept.")
        elif config.single_file_mode and len(output_files) > 1:
            output_files = _combine_single_file(
                config, output_files, [output_order.get(p, 0) for p in output_files],
                {num: chapter.title for num, chapter in tasks},
                subtitle_futures, cancel, prog_path_out, tasks, log,
            )

        if outcome is not None:
            outcome["failed_chapters"] = sorted({num for num, _ in tasks} - set(output_order.values()))
        run_retail_check(config, output_files, log)
        _export_if_complete(config, output_files, missing, log)
        log(f"\n[Pipeline] ✅ Complete — {len(output_files)} file(s) generated.")
        return output_files

    finally:
        if pool is not None:
            pool.end_job()
        for p in [prog_path_out, prog_path_tmp]:
            _finalize_progress_file(p, chapters)
        _await_subtitle_futures(subtitle_futures, cancel)
        if verifier is not None:
            for line in verifier.mismatches.report_lines():
                log(f"[Pipeline] {line}")
            verifier.close()


def _export_if_complete(
    config: AudiobookConfig, files: list[str], missing: list[int], log: Callable[[str], None],
) -> None:
    """Audiobookshelf export of a finished book only: a partial book would look complete there."""
    if not str(config.abs_library_dir or "").strip():
        return
    if missing or not files:
        log(f"[Pipeline] ⚠ Audiobookshelf export skipped: the book is incomplete (chapter(s) {missing} missing).")
        return
    export_to_audiobookshelf(config, files, log)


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


def _write_book_subtitles(
    config: AudiobookConfig,
    chapter_subs: list[dict[str, str]],
    durations: list[float],
    full_path: str,
) -> list[str]:
    """Merges chapter subtitles into one file per type next to the combined audio.

    Reuses ``scripts/combine_book.py`` (loaded by path; it stays standalone).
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
        import importlib.util

        script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              "scripts", "combine_book.py")
        spec = importlib.util.spec_from_file_location("_combine_book_script", script)
        module = importlib.util.module_from_spec(spec)
        sys.modules.setdefault(spec.name, module)   # @dataclass looks its module up in sys.modules
        spec.loader.exec_module(module)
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


def _chapters_missing_output(
    status_by_num: dict[int, str],
    tasks: list[tuple[int, ExtractedChapter]],
    output_order: dict[str, int],
) -> list[int]:
    """Chapters a combined book would silently lack.

    Every chapter of this run must have an output file. A chapter outside
    this run that is marked completed means this is a subset run of a larger
    book, so combining would overwrite the whole book with part of it. Stale
    pending entries from an earlier, different selection don't count.
    """
    produced = set(output_order.values())
    run_nums = {num for num, _ in tasks}
    finished_elsewhere = {n for n, status in status_by_num.items() if n not in run_nums and status == "completed"}
    return sorted((run_nums - produced) | finished_elsewhere)


def _clamp_speed(speed: Any) -> float:
    """Returns a playback speed FFmpeg's atempo filter accepts in one stage."""
    try:
        value = float(speed or 1.0)
    except (TypeError, ValueError):
        return 1.0
    return min(_MAX_SPEED, max(_MIN_SPEED, value))


def _number_chapters(chapters: list[ExtractedChapter]) -> list[tuple[int, ExtractedChapter]]:
    """Pairs each chapter with the number used for its file, tags and progress entry.

    The extractor's own ``num`` is kept when it is usable, so a run over a
    subset of a book (chapters 50–60) writes "Chapter 50 - …" rather than
    renumbering from 1 and colliding with an earlier run. Falls back to the
    position in the list when the numbers are missing, repeated or not
    positive integers.
    """
    nums = [getattr(chapter, "num", None) for chapter in chapters]
    usable = all(isinstance(n, int) and not isinstance(n, bool) and n > 0 for n in nums)
    if usable and len(set(nums)) == len(nums):
        return list(zip(nums, chapters))
    return list(enumerate(chapters, 1))


def _title_key(title: str) -> str:
    """Normalises a chapter title for matching progress entries across runs."""
    from audiobook_factory.utils import normalize_chapter_title_for_matching

    _, core = normalize_chapter_title_for_matching(title or "")
    return " ".join((core or "").split())


def _narration_keys(config: AudiobookConfig, tasks: list) -> dict[int, str]:
    """Detect edits before completed chapter and single-file shortcuts."""
    if config.narration_script is None and not (
            config.contextual_pronunciation or config.narration_dictionary or config.voice_palette):
        return {}
    voice = _chunk_cache_fingerprint(config, _review_settings(config))
    output = [config.output_format, config.bitrate_kbps, config.channels, config.sample_rate,
              config.lufs, config.true_peak, config.export_srt, config.export_lrc, config.export_vtt,
              config.export_text, config.author, config.book_title, config.narrator, config.narration_pacing,
              config.series, config.series_index, config.year, config.description, config.single_file_mode]
    if config.cover_image and os.path.isfile(config.cover_image):
        output.append(hashlib.sha256(Path(config.cover_image).read_bytes()).hexdigest())
    keys = {}
    for num, chapter in tasks:
        chunks = _plan_chapter_chunks(config, chapter)[2]
        if config.narration_script is not None and not (chunks and getattr(chunks[0], "row_id", None)) \
                and not is_credit_entry(chapter.title, chapter.num, chapter.text) and not config.voice_palette:
            continue  # a classic chapter of a partly reviewed book
        plan = [(c.text, c.pause_after, getattr(c, "row_id", None), getattr(c, "display", None),
                 getattr(c, "takes", 1), getattr(c, "take", None)) for c in chunks]
        payload = [voice, output, num, chapter.title, plan, _line_keys(config, chunks)]
        keys[num] = hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()
    return keys


def _reconcile_chapter_entries(
    previous: list[dict],
    tasks: list[tuple[int, ExtractedChapter]],
    narration_keys: dict[int, str] | None = None,
) -> list[dict]:
    """Rebuilds the progress file's chapter list for the chapters of this run.

    Status is carried over only from an earlier entry with the *same title*,
    preferring the one that also has the same number. Matching on number
    alone would let "chapter 3 of another selection (or another book) is
    done" skip a chapter that was never generated. Earlier entries for
    chapters outside this run are kept so a subset run does not erase the
    record of the rest of the book.
    """
    by_key: dict[str, list[dict]] = {}
    for entry in previous:
        if isinstance(entry, dict):
            by_key.setdefault(_title_key(entry.get("title", "")), []).append(entry)

    used: set[int] = set()
    reconciled: list[dict] = []
    for num, chapter in tasks:
        candidates = [e for e in by_key.get(_title_key(chapter.title), []) if id(e) not in used]
        match = next((e for e in candidates if str(e.get("num")) == str(num)), None)
        if match is None and candidates:
            match = candidates[0]
        entry = {
            "num": num,
            "title": chapter.title,
            "status": "pending",
            "completed_chunks": [],
            "text": chapter.text,
            "sentences": chapter.sentences,
        }
        if getattr(chapter, "narration_cues", None):
            entry["narration_cues"] = chapter.narration_cues
        if narration_keys and num in narration_keys:
            entry["narration_key"] = narration_keys[num]
        if match is not None:
            used.add(id(match))
            entry["status"] = match.get("status", "pending")
            for key in ("retry_count", "last_error", "duration", "flagged_chunks", "chunk_edits"):
                if key in match:
                    entry[key] = match[key]
            if str(match.get("num")) == str(num):
                entry["completed_chunks"] = list(match.get("completed_chunks", []))
            if narration_keys is not None and match.get("narration_key") != entry.get("narration_key"):
                entry.update(status="pending", completed_chunks=[])
        reconciled.append(entry)

    taken = {str(num) for num, _ in tasks}
    for entry in previous:
        if isinstance(entry, dict) and id(entry) not in used and str(entry.get("num")) not in taken:
            reconciled.append(entry)
            taken.add(str(entry.get("num")))
    reconciled.sort(key=lambda e: (int(e["num"]) if chunk_store.is_index(e.get("num", "")) else 10**9))
    return reconciled


class _EtaTracker:
    """Estimates time remaining from the share of text already synthesized.

    Chapters are weighted by their length, since "3 of 10 chapters done"
    says little when chapter lengths differ tenfold. Not thread-safe: the
    caller serialises ``update``.
    """

    def __init__(self, weights: dict[int, int], log: Callable[[str], None]) -> None:
        self._weights = weights
        self._total = float(sum(weights.values())) or 1.0
        self._done: dict[int, float] = {num: 0.0 for num in weights}
        self._log = log
        self._started = time.monotonic()
        self._last_report = self._started

    def update(self, num: int, fraction: float) -> None:
        """Records a chapter's progress and logs an estimate once a minute."""
        if num not in self._done:
            return
        self._done[num] = max(0.0, min(1.0, float(fraction)))
        now = time.monotonic()
        if now - self._last_report < _ETA_REPORT_INTERVAL_SEC:
            return
        share = sum(self._weights[n] * f for n, f in self._done.items()) / self._total
        if share < _ETA_MIN_SHARE or share >= 1.0:
            return
        self._last_report = now
        elapsed = now - self._started
        remaining = elapsed * (1.0 - share) / share
        self._log(
            f"[Pipeline] ⏱ {share * 100:.1f}% of remaining text done — "
            f"elapsed {_format_hms(elapsed)}, about {_format_hms(remaining)} left."
        )


def _log_run_summary(
    progress_path: str,
    tasks: list[tuple[int, ExtractedChapter]],
    log: Callable[[str], None],
) -> None:
    """Logs which chapters failed and which chunks were kept despite failing verification."""
    try:
        data = read_progress_file(progress_path)
    except (FileNotFoundError, ValueError):
        return
    wanted = {str(num) for num, _ in tasks}
    entries = [c for c in data.get("chapters", []) if str(c.get("num")) in wanted]
    failed = [c for c in entries if c.get("status") == "failed"]
    flagged = [(c, c.get("flagged_chunks") or []) for c in entries if c.get("flagged_chunks")]
    if not failed and not flagged:
        return
    log("\n[Pipeline] ── Summary ──")
    for c in failed:
        log(f"[Pipeline] ❌ Chapter {c.get('num')} '{c.get('title', '')}' failed: {c.get('last_error') or 'unknown error'}")
    for c, chunks in flagged:
        log(
            f"[Pipeline] ⚠ Chapter {c.get('num')} '{c.get('title', '')}': {len(chunks)} chunk(s) "
            f"kept after failing verification — worth a listen:"
        )
        for item in chunks[:_SUMMARY_MAX_FLAGGED_PER_CHAPTER]:
            log(f"[Pipeline]     “{str(item.get('text', ''))[:70]}” ({item.get('reason', '')})")
    if failed:
        log(f"[Pipeline] Re-run to retry the {len(failed)} failed chapter(s); finished chapters are skipped.")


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
    return out.replace("\n", " ")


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
        for p, title in zip(files, titles):
            end_ms = start_ms + max(1, int(round(_probe_duration(p) * 1000)))
            fh.write("\n[CHAPTER]\nTIMEBASE=1/1000\n")
            fh.write(f"START={start_ms}\nEND={end_ms}\n")
            fh.write(f"title={_ffmetadata_escape(title or os.path.splitext(os.path.basename(p))[0])}\n")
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


def _tag_series(config: AudiobookConfig, path: str, fmt: str) -> None:
    """Series tags for mp4-family files; a failure only loses the tag."""
    try:
        tag_mp4_series(config, path, fmt)
    except Exception as exc:
        logger.warning("Could not write the series tags to %s: %s", os.path.basename(path), exc)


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


# ══════════════════════════════════════════════════════════════════════════════
# Chapter processing & retries
# ══════════════════════════════════════════════════════════════════════════════

def _process_chapter_with_retry(
    config: AudiobookConfig,
    chapter: ExtractedChapter,
    idx: int,
    total: int,
    log: Callable[[str], None],
    cancel: CancelToken,
    provider: Any = None,
    pool: Any = None,
    prog_cb: Callable[[float], None] | None = None,
    pinned_device: str | tuple[str, ...] | None = None,
    subtitle_futures: list | None = None,
    subtitle_futures_lock: Any = None,
    completed_chunks: list[int] | None = None,
    prog_path_out: str | None = None,
    prog_path_tmp: str | None = None,
    verifier: Any = None,
    post_speed: float = 1.0,
    discard_cache: bool = False,
    redo_chunks: list[int] | None = None,
) -> str | None:
    """Wraps _process_chapter with automatic retry logic and backoff.

    Retries up to config.max_chapter_retries times. Clears CUDA cache before retrying.
    Updates progress JSON with retry count and error messages on failure.
    With ``redo_chunks`` (an empty list rebuilds from the cache) only those chunks are re-synthesized, on every
    attempt; the cache is never discarded, so it never becomes a whole-chapter redo.
    """
    max_attempts = max(1, config.max_chapter_retries + 1)
    last_error: Exception | None = None

    for attempt in range(1, max_attempts + 1):
        if cancel.is_cancelled:
            break

        if attempt > 1:
            backoff = min(30, 5 * (attempt - 1))
            log(f"  [Ch{idx}] 🔄 Retry attempt {attempt}/{max_attempts} after {backoff}s backoff...")
            deadline = time.monotonic() + backoff
            while time.monotonic() < deadline and not cancel.is_cancelled:
                time.sleep(0.25)
            import gc
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

        # Attempts resume from whatever earlier attempts (or an earlier run)
        # left in the chunk cache; the last retry starts clean in case a
        # cached chunk is the problem.
        fresh = discard_cache if attempt == 1 else attempt == max_attempts
        if redo_chunks is not None:
            fresh = False

        try:
            path = _process_chapter(
                config, chapter, idx, total, log, cancel, pool=pool,
                prog_cb=prog_cb,
                pinned_device=pinned_device,
                subtitle_futures=subtitle_futures,
                subtitle_futures_lock=subtitle_futures_lock,
                fresh=fresh,
                verifier=verifier,
                post_speed=post_speed,
                redo_chunks=redo_chunks,
            )

            if path and os.path.exists(path) and os.path.getsize(path) >= _MINIMUM_CHAPTER_WAV_BYTES:
                for p in [prog_path_out, prog_path_tmp]:
                    if p:
                        _mark_chapter_completed(p, idx, path)
                return path
            else:
                msg = f"Output file missing or under size threshold ({_MINIMUM_CHAPTER_WAV_BYTES} bytes)"
                if path is None and last_error is None and not _chapter_has_text(chapter):
                    # Nothing to narrate is not a failure worth retrying.
                    return None
                last_error = RuntimeError(msg)
                log(f"  [Ch{idx}] ⚠ Attempt {attempt} failed: {msg}")
        except _CANCELLED_ERRORS:
            log(f"  [Ch{idx}] ⛔ Cancelled.")
            return None
        except Exception as exc:
            if cancel.is_cancelled:
                log(f"  [Ch{idx}] ⛔ Cancelled.")
                return None
            logger.exception("[Ch%d] Attempt %d failed", idx, attempt)
            last_error = exc
            log(f"  [Ch{idx}] ❌ Attempt {attempt} failed with error: {exc}")

        if cancel.is_cancelled:
            return None

        # Persist retry details to progress JSON
        for p in [prog_path_out, prog_path_tmp]:
            if p:
                try:
                    update_chapter_retry(p, idx, attempt, str(last_error or "Unknown error"))
                except Exception as e:
                    logger.debug("Could not write retry status to %s: %s", p, e)

    if cancel.is_cancelled:
        return None
    log(f"[Chapter {idx}/{total}] ❌ Failed after {max_attempts} attempts.")
    return None


def _chapter_has_text(chapter: ExtractedChapter) -> bool:
    """Returns True if the chapter contains anything to synthesize."""
    if any((s or "").strip() for s in (chapter.sentences or [])):
        return True
    return bool((chapter.text or "").strip())


def _is_rebuild_only(config: AudiobookConfig) -> bool:
    """True when the run only re-masters chapters from kept chunks (every ``redo_chunks`` list is empty): no TTS needed."""
    redo = chunk_store.normalize_redo(getattr(config, "redo_chunks", None))
    return bool(redo) and not any(redo.values()) and not (
        config.force_reprocess or getattr(config, "redo_chapters", None) or getattr(config, "redo_flagged", False)
    )


def _voice_gone(config: AudiobookConfig) -> bool:
    """A narrator clip is set but its file no longer exists."""
    return bool(config.voice_file) and not os.path.isfile(config.voice_file)


def _stash_voice_clip(config: AudiobookConfig, log: Callable[[str], None]) -> AudiobookConfig:
    """Copies the narrator clip into ``<book>/voice/`` and points the config at the copy.

    Uploads and queue copies live in temp folders that a reboot wipes, which would
    make Remake of an older book impossible. The original stays if the copy fails.
    """
    source = config.voice_file
    if not source or not os.path.isfile(source):
        return config
    try:
        decodes = sf.info(source).frames > 0
    except Exception:
        decodes = False
    if not decodes:  # never copy an arbitrary file into a folder the UI serves
        log("[Pipeline] ⚠ The voice clip is not readable audio; it is not copied into the book folder.")
        return config
    target = os.path.join(config.output_dir, _VOICE_DIR_NAME, os.path.basename(source))
    if os.path.abspath(source) == os.path.abspath(target):
        return config
    try:
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copyfile(source, target)
    except OSError as exc:
        logger.warning("Could not copy the voice clip into the book folder: %s", exc)
        log(f"[Pipeline] ⚠ Could not keep a copy of the voice clip in the book folder ({exc}); Remake may need the original.")
        return config
    return dataclasses.replace(config, voice_file=target)


def _stash_cover_image(config: AudiobookConfig, log: Callable[[str], None]) -> AudiobookConfig:
    """Copies the cover image into ``<book>/voice/`` like the narrator clip, so a later Remake keeps it."""
    source = config.cover_image
    if not source or not os.path.isfile(source):
        return config
    if not _looks_like_image(source):  # never copy an arbitrary file into a folder the UI serves
        log("[Pipeline] ⚠ The cover image is not a JPEG/PNG/GIF/WebP file; it is not copied into the book folder.")
        return config
    target = os.path.join(config.output_dir, _VOICE_DIR_NAME, "cover" + os.path.splitext(source)[1].lower())
    if os.path.abspath(source) == os.path.abspath(target):
        return config
    try:
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copyfile(source, target)
    except OSError as exc:
        logger.warning("Could not copy the cover image into the book folder: %s", exc)
        return config
    return dataclasses.replace(config, cover_image=target)


def _directed_styles(config: AudiobookConfig, chunks: list) -> list[Direction | None] | None:
    """Freeze supported dialogue direction and word stress in reading order before dispatch."""
    options = getattr(config, "tts_options", None) or {}
    if options.get("emotion_mode") != "directed" and options.get("dialogue_delivery") != "directed":
        return None
    from audiobook_factory.tts_providers.registry import canonical_name

    name = canonical_name(config.tts_provider_name)
    if name == "qwen" and options.get("dialogue_delivery") == "directed":
        from audiobook_factory.tts_providers.qwen_provider import supports_dialogue_direction
        if not supports_dialogue_direction(config.tts_model_name, config.language):
            return None
    elif name != "indextts" or options.get("emotion_mode") != "directed":
        return None
    if chunks and getattr(chunks[0], "reviewed", False):
        styles = [chunk.style for chunk in chunks]
    else:
        from audiobook_factory.narration_continuity import dialogue_styles
        styles = dialogue_styles([c.text for c in chunks], [c.paragraph_end for c in chunks])
    if name == "qwen":  # IndexTTS has no word-level control
        styles = [with_emphasis(style, c.text, c.emphasis) for style, c in zip(styles, chunks)]
    return styles if any(styles) else None


def _line_keys(config: AudiobookConfig, chunks: list) -> list | None:
    """Per-chunk cache parts: the direction and, with a palette, the recording that speaks the line."""
    styles = _directed_styles(config, chunks)
    if not config.voice_palette or (_is_rebuild_only(config) and _voice_gone(config)):
        return styles
    voices = voice_palette.line_references(config, chunks)
    # Hash each recording once, not once per line.
    digests = {path: voice_palette.digest(voice) for path, voice in {v[0]: v for v in voices}.items()}
    return [[styles[i] if styles else None, digests[voice[0]]] for i, voice in enumerate(voices)]


def _review_settings(config: AudiobookConfig) -> list[str]:
    """Changes that affect physical splits or which takes pass verification."""
    return [json.dumps(["reviewed", config.max_len, config.sample_rate, config.verify_chunks,
                        config.verify_max_retries, config.verify_asr_model, config.verify_max_wer,
                        config.verify_voice, config.verify_min_voice_similarity])]


def _cache_inputs(config: AudiobookConfig, chunks: list, styles: list[Direction | None] | None) -> list[str]:
    """Keep classic keys stable and include take choices in both reviewed keys."""
    if chunks and getattr(chunks[0], "row_id", None):
        return _review_settings(config) + [
            json.dumps([c.text, styles[i] if styles else None, c.takes, c.take])
            for i, c in enumerate(chunks)
        ]
    return [c.text for c in chunks] if styles is None else [
        json.dumps([c.text, style]) for c, style in zip(chunks, styles)
    ]


def _chunk_cache_fingerprint(config: AudiobookConfig, tts_jobs: list[str], with_voice: bool = True) -> str:
    """Hashes everything that determines what a chapter's chunk WAVs sound like.

    Cached chunks are only reusable when the chunk text, the narrator voice
    and the TTS settings are all unchanged.
    """
    voice_digest = ""
    # With a palette each line carries its own recording (_line_keys), so one change keeps the rest.
    clip, words = ("", "") if config.voice_palette else (config.voice_file, config.voice_transcript)
    for source in (getattr(config, "voice_preset", ""), clip):
        if with_voice and source and os.path.exists(source):
            try:
                with open(source, "rb") as vf:
                    voice_digest += hashlib.sha256(vf.read()).hexdigest()
            except OSError as exc:
                logger.debug("Could not hash voice source %s: %s", source, exc)
    payload = json.dumps(
        [
            tts_jobs, voice_digest, words,
            config.tts_provider_name, config.tts_model_name,
            config.tts_instruct, config.tts_timbre, config.language,
            config.temperature, config.top_p, config.top_k,
            config.repetition_penalty, config.speed, config.nfe_step,
            config.seed, config.quantization,
            sorted((str(k), str(v)) for k, v in (getattr(config, "tts_options", None) or {}).items()),
        ] + ([extra] if (extra := _provider_cache_extra(config)) else []),  # only when set: old keys stay valid
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _provider_cache_extra(config: AudiobookConfig) -> str:
    """The engine's run-time choice that changes the audio (see ``BaseTTSProvider.cache_key_extra``)."""
    try:
        from audiobook_factory.tts_providers import provider_class
        return provider_class(config.tts_provider_name).cache_key_extra(config)
    except Exception as exc:  # an unknown engine fails later, with a clearer message
        logger.debug("No cache-key extra for %s: %s", config.tts_provider_name, exc)
        return ""


def _cache_key_stale(
    config: AudiobookConfig, tts_jobs: list[str], stored_key: str, redo_chunks: list[int] | None,
    key: str = "", temp_dir: str = "",
) -> bool:
    """True when the cached chunks no longer match.

    A rebuild whose clip is gone can't hash the voice, so only the voice part is
    trusted: the key without the voice digest (stored next to it) must still match.
    """
    if redo_chunks == [] and _voice_gone(config):
        try:
            with open(os.path.join(temp_dir, _CHUNK_NOVOICE_KEY_FILE), encoding="utf-8") as fh:
                return fh.read().strip() != _chunk_cache_fingerprint(config, tts_jobs, with_voice=False)
        except OSError:
            return True
    return stored_key != (key or _chunk_cache_fingerprint(config, tts_jobs))


def _pool_load_key(config: AudiobookConfig, dtype: str) -> tuple:
    """What a loaded job pool depends on besides the engine name (``get_pool(load_key=...)``).

    Engine options are in it whole: some only act when the model loads (higgs
    ``dtype``, indextts ``use_deepspeed``, fish ``low_ram_load``...) and the
    options carry no such marker. A book that differs only in a sampling
    option therefore reloads too: slower, never the wrong model.
    """
    from audiobook_factory.tts_providers.registry import canonical_name

    options = json.dumps(config.tts_options or {}, sort_keys=True, default=str)
    return (canonical_name(config.tts_provider_name), config.tts_model_name, config.quantization,
            dtype, config.gpu_count, options, _wants_cpu(config))


def _wants_cpu(config: AudiobookConfig) -> bool:
    """``device="cpu"`` (``--device cpu``): run on the CPU even when GPUs are visible."""
    return str(getattr(config, "device", "") or "").strip().lower() == "cpu"


def _load_key_matches(held: Any, config: AudiobookConfig) -> bool:
    """True when a pool's load key fits *config*, ignoring the dtype slot.

    Callers outside ``run_pipeline`` (the API worker, the voice preview) do not
    know the preflight's dtype choice, which is the same for every book on a
    machine. A pool with no key (hand-built) fits anything.
    """
    if not (isinstance(held, tuple) and len(held) == 7):
        return True
    wanted = _pool_load_key(config, "")
    return held[:3] + held[4:] == wanted[:3] + wanted[4:]


def _chapter_temp_dir(config: AudiobookConfig, idx: int) -> str:
    """The chapter's chunk cache directory."""
    return os.path.join(config.output_dir, ".temp_chunks", f"abm_ch{idx:03d}")


def _plan_chapter_chunks(config: AudiobookConfig, chapter: ExtractedChapter) -> tuple[str, list[str] | None, list]:
    """Speech text of a chapter and its TTS chunk plan.

    Returns:
        ``(text, sentences, chunks)``: the prepared chapter text, the
        prepared sentence list (only when the chapter has no text) and the
        planned chunks.
    """
    from audiobook_factory.chunk_planner import plan_chunks

    if getattr(chapter, "narration_chunks", None) is not None:
        return chapter.text, chapter.sentences, chapter.narration_chunks
    if (config.narration_script is not None or config.contextual_pronunciation or config.narration_dictionary
            ) and not is_credit_entry(chapter.title, chapter.num, chapter.text):
        from .narration_book import plan_book

        planned = plan_book([(chapter.num, chapter)], config)
        if chapter.num in planned:
            return chapter.text, chapter.sentences, planned[chapter.num]
    text = _prepare_speech_text(chapter.text or "", config)
    sentences = None
    if not text.strip() and chapter.sentences:
        sentences = [_prepare_speech_text(s, config) for s in chapter.sentences if s and s.strip()]
    chunks = plan_chunks(
        text, sentences, config.max_len,
        pause=float(config.pause),
        para_pause=float(getattr(config, "para_pause", config.pause)),
        pack_sentences=bool(getattr(config, "pack_sentences", True)),
        narration_pacing=getattr(config, "narration_pacing", False),
        narration_cues=getattr(chapter, "narration_cues", None),
        source_text=chapter.text,
    )
    return text, sentences, chunks


def _flagged_chunk_indices(entry: Any) -> list[int]:
    """Chunk indices listed in a progress entry's ``flagged_chunks``."""
    if not isinstance(entry, dict):
        return []
    return sorted({
        int(item["chunk"]) for item in (entry.get("flagged_chunks") or [])
        if isinstance(item, dict) and chunk_store.is_index(item.get("chunk", ""))
    })


def _chapters_with_flags(progress_path: str, tasks: list[tuple[int, ExtractedChapter]]) -> list[int]:
    """Numbers of this run's chapters whose progress entry lists flagged chunks."""
    try:
        entries = read_progress_file(progress_path).get("chapters", [])
    except (FileNotFoundError, ValueError):
        return []
    run_nums = {num for num, _ in tasks}
    return sorted(int(e["num"]) for e in entries if e.get("num") in run_nums and _flagged_chunk_indices(e))


def _flagged_redo_problem(
    config: AudiobookConfig, chapter: ExtractedChapter, idx: int, redo_chunks: list[int],
) -> str | None:
    """Why the given chunks of a chapter can't be redone alone, or None when they can.

    An empty ``redo_chunks`` asks whether the chapter can be rebuilt from its kept chunks.

    The chunk texts are not stored: they are planned again from the chapter
    text, and the cache key proves the cached chunks were made from that same
    plan, voice and TTS settings. Every chunk that is not redone must be cached.
    """
    from audiobook_factory.chapter_pipeline import _expand_chunks, _validate_chunk_file

    temp_dir = _chapter_temp_dir(config, idx)
    try:
        with open(os.path.join(temp_dir, _CHUNK_CACHE_KEY_FILE), encoding="utf-8") as kf:
            stored_key = kf.read().strip()
    except OSError:
        return "its chunk cache is gone"
    # The key hashes the planned text, never an edit (see chunk_store), so edits can't invalidate it.
    chunks = _plan_chapter_chunks(config, chapter)[2]
    tts_jobs = [c.text for c in chunks]
    cache_inputs = _cache_inputs(config, chunks, _line_keys(config, chunks))
    # Chunk files and flag indices are numbered after the chapter pipeline's own split.
    chunk_count = len(_expand_chunks(tts_jobs, config.max_len, float(config.pause))[0])
    if (redo_chunks == [] and _voice_gone(config)
            and not os.path.exists(os.path.join(temp_dir, _CHUNK_NOVOICE_KEY_FILE))):
        return "the voice clip is gone and these chunks were kept before clip-free rebuilds existed; put the clip back to rebuild"
    if _cache_key_stale(config, cache_inputs, stored_key, redo_chunks, temp_dir=temp_dir) or (redo_chunks and max(redo_chunks) >= chunk_count):
        return "its text, voice or TTS settings changed since the chunks were cached"
    wanted = set(redo_chunks)
    missing = [
        i for i in range(chunk_count)
        if i not in wanted and not _validate_chunk_file(chunk_store.existing_chunk(temp_dir, idx, i) or "")
    ]
    if missing:
        return f"{len(missing)} cached chunk(s) are missing"
    return None


def _prune_chapter_temp_dir(temp_dir: str, idx: int, keep_chunks: bool) -> None:
    """Removes a chapter's temp directory, optionally keeping resumable chunks.

    Args:
        temp_dir: The chapter's `.temp_chunks/abm_chNNN` directory.
        idx: Chapter number used in chunk filenames.
        keep_chunks: When True, chunk files and their cache key survive: an
            interrupted chapter resumes from them, and a finished one keeps
            them for the chunk editor until the book is finished.
    """
    if not keep_chunks:
        shutil.rmtree(temp_dir, ignore_errors=True)
        return
    kept = 0
    try:
        for name in os.listdir(temp_dir):
            if chunk_store.is_chunk_file(name, idx):
                kept += 1
            elif name not in (_CHUNK_CACHE_KEY_FILE, _CHUNK_NOVOICE_KEY_FILE, _NARRATION_CACHE_FILE, "narration_takes"):
                target = os.path.join(temp_dir, name)
                if os.path.isdir(target):
                    shutil.rmtree(target, ignore_errors=True)
                else:
                    os.remove(target)
    except OSError as exc:
        logger.debug("Could not prune %s: %s", temp_dir, exc)
    if kept == 0:
        shutil.rmtree(temp_dir, ignore_errors=True)


def _encoder_args(config: AudiobookConfig) -> list[str]:
    """Builds FFmpeg output-side sample-rate, channel, codec and bitrate args.

    `-ar`/`-ac` are emitted as *output* options: filters such as loudnorm
    upsample internally and FFmpeg keeps that rate unless told otherwise.
    Format presets that carry their own quality (`-q:a`) or bitrate are
    stripped for bitrate-driven formats, because libmp3lame and libvorbis
    ignore `-b:a` whenever `-q:a` is present.
    """
    from audiobook_factory.ffmpeg_utils import get_format_settings

    preset = list(get_format_settings(config.output_format)[0])
    args = ["-ar", str(int(config.sample_rate)), "-ac", str(int(getattr(config, "channels", 1) or 1))]
    if config.output_format not in _BITRATE_FORMATS:
        return args + preset

    codec_args: list[str] = []
    skip_next = False
    for token in preset:
        if skip_next:
            skip_next = False
            continue
        if token in ("-q:a", "-b:a"):
            skip_next = True
            continue
        codec_args.append(token)
    return args + codec_args + ["-b:a", f"{int(getattr(config, 'bitrate_kbps', 64) or 64)}k"]


def _tag_mp3(path: str, chapter: ExtractedChapter, config: AudiobookConfig, idx: int) -> None:
    """Writes ID3 tags onto an MP3 produced by the Rust encoder.

    The Rust fast path writes a bare MPEG stream, so without this the file
    carries no title/author/album/track for audiobook players to read.
    """
    from mutagen.id3 import ID3, TALB, TCOM, TCON, TDRC, TIT2, TPE1, TRCK, TXXX

    tags = ID3()
    tags.add(TIT2(encoding=3, text=chapter.title))
    tags.add(TPE1(encoding=3, text=config.author))
    tags.add(TALB(encoding=3, text=config.book_title))
    tags.add(TRCK(encoding=3, text=str(idx)))
    tags.add(TCON(encoding=3, text="Audiobook"))
    # The same frames ffmpeg writes for these keys (other keys become TXXX).
    frames = {"composer": TCOM, "date": TDRC}
    for key, value in extra_tags(config):
        frame = frames.get(key)
        tags.add(frame(encoding=3, text=value) if frame else TXXX(encoding=3, desc=key, text=value))
    tags.save(path, v2_version=3)


def _ensure_valid_cover_image(raw_cover: str | None, work_dir: str) -> str:
    """Returns a cover image path FFmpeg can embed, converting if necessary.

    JPEG and PNG are used as they are; anything else is converted to JPEG in
    ``work_dir``. Returns ``""`` when there is no usable cover.
    """
    if not raw_cover or not os.path.exists(raw_cover):
        return ""
    try:
        if os.path.splitext(raw_cover)[1].lower() in (".jpg", ".jpeg", ".png"):
            return raw_cover
        from PIL import Image
        img = Image.open(raw_cover)
        if img.mode in ("RGBA", "P", "LA"):
            img = img.convert("RGB")
        os.makedirs(work_dir, exist_ok=True)
        conv_path = os.path.join(work_dir, "cover_converted.jpg")
        img.save(conv_path, format="JPEG", quality=95)
        return conv_path
    except Exception as exc:
        logger.warning("Cover image conversion failed (%s). Using original.", exc)
        return raw_cover


def _get_cover_flags(fmt: str, include_cover: bool) -> list[str]:
    """Returns the FFmpeg stream-mapping flags that attach a cover image (input 1)."""
    if not include_cover:
        return []
    f = (fmt or "").lower()
    if f == "mp3":
        return ["-map", "0:a", "-map", "1:v", "-c:v", "copy", "-disposition:v", "attached_pic", "-id3v2_version", "3"]
    if f in ("m4b", "m4a", "mp4", "flac"):
        return ["-map", "0:a", "-map", "1:v", "-c:v", "copy", "-disposition:v", "attached_pic"]
    return ["-map", "0:a", "-map", "1:v", "-c:v", "copy"]


def _encode_chapter(
    master_wav: str,
    out_path: str,
    config: AudiobookConfig,
    chapter: ExtractedChapter,
    idx: int,
    valid_cover: str,
    post_speed: float,
    normalized: bool,
    log: Callable[[str], None],
) -> None:
    """Encodes a mastered chapter WAV to the requested output format.

    The WAV is already loudness-normalised by the chapter pipeline, so this
    step only converts: sample rate, channels, codec, tags, cover and, when
    the TTS engine cannot change speed itself, a pitch-preserving
    time-stretch. Loudness is applied here only if mastering could not do it.

    Raises:
        RuntimeError: If FFmpeg fails.
    """
    fmt = config.output_format
    native_rate = sf.info(master_wav).samplerate
    channels = int(getattr(config, "channels", 1) or 1)
    needs_convert = native_rate != int(config.sample_rate) or channels != 1
    has_cover = bool(valid_cover and os.path.exists(valid_cover))

    filters: list[str] = []
    if abs(post_speed - 1.0) > 1e-3:
        filters.append(f"atempo={post_speed:.4f}")
    if not normalized:
        filters.append(f"loudnorm=I={config.lufs}:TP={config.true_peak}:LRA=11")

    if not has_cover and not needs_convert and not filters:
        if fmt == "wav":
            shutil.copyfile(master_wav, out_path)
            return
        if fmt == "mp3" and _check_rust():
            import audiobook_rust as _audiobook_rust  # fresh local import
            try:
                # Loudness is re-measured here but the gain comes out at ~0 dB:
                # the input is already at target.
                _audiobook_rust.master_audio(
                    [master_wav], out_path, 0.0, int(native_rate),
                    float(config.lufs), float(config.true_peak),
                    int(getattr(config, "bitrate_kbps", 64)),
                )
                try:
                    _tag_mp3(out_path, chapter, config, idx)
                except Exception as tag_err:
                    log(f"  [Ch{idx}] ⚠ Could not write MP3 tags: {tag_err}")
                return
            except Exception as rust_err:
                log(f"  [Ch{idx}] ⚠ Rust MP3 encode failed ({rust_err}). Falling back to FFmpeg.")

    def _build_cmd(include_cover: bool) -> list[str]:
        cmd = ["ffmpeg", "-y", "-i", master_wav]
        if include_cover:
            cmd += ["-i", valid_cover]
        if filters:
            cmd += ["-af", ",".join(filters)]
        cmd += _encoder_args(config)
        cmd += _get_cover_flags(fmt, include_cover)
        cmd += [
            "-metadata", f"title={chapter.title}",
            "-metadata", f"artist={config.author}",
            "-metadata", f"album={config.book_title}",
            "-metadata", f"track={idx}",
            "-metadata", "genre=Audiobook",
            *[a for k, v in extra_tags(config) for a in ("-metadata", f"{k}={v}")],
            out_path,
        ]
        return cmd

    try:
        subprocess.run(_build_cmd(has_cover), check=True, capture_output=True)
    except subprocess.CalledProcessError as e:
        stderr_log = e.stderr.decode("utf-8", errors="replace") if e.stderr else str(e)
        if not has_cover:
            raise RuntimeError(f"FFmpeg encoding failed: {stderr_log[-600:]}")
        log(f"  [Ch{idx}] ⚠ Cover embedding failed ({stderr_log[:200]}). Retrying without cover image...")
        try:
            subprocess.run(_build_cmd(False), check=True, capture_output=True)
        except subprocess.CalledProcessError as e2:
            stderr_log2 = e2.stderr.decode("utf-8", errors="replace") if e2.stderr else str(e2)
            raise RuntimeError(f"FFmpeg encoding failed: {stderr_log2[-600:]}")
    _tag_series(config, out_path, fmt)


def _prepare_speech_text(text: str, config: AudiobookConfig, *, contextual: bool = True) -> str:
    """Applies the user's pronunciation fixes, then written-form → spoken-form rules."""
    if config.pronunciation_map:
        text = _apply_pronunciation(text, config.pronunciation_map)
    if contextual and (config.contextual_pronunciation or config.narration_dictionary):
        from .narration_pronunciation import resolve_pronunciation
        text = resolve_pronunciation(text, config.language, config.narration_dictionary)
    if getattr(config, "normalize_speech_text", True):
        try:
            from audiobook_factory.speech_text import normalize_for_speech
            text = normalize_for_speech(text, config.language)
        except ImportError:
            pass
        except Exception as exc:
            logger.warning("Speech text normalisation failed (%s); using the text as extracted.", exc)
    return text


def _process_chapter(
    config:  AudiobookConfig,
    chapter: ExtractedChapter,
    idx:     int,
    total:   int,
    log:     Callable,
    cancel:  CancelToken,
    provider: "BaseTTSProvider" = None,
    pool: Any = None,
    prog_cb: Callable[[float], None] = None,
    pinned_device: str | tuple[str, ...] | None = None,
    subtitle_futures: list[tuple[int, concurrent.futures.Future]] | None = None,
    subtitle_futures_lock: threading.Lock | None = None,
    completed_chunks: list[int] | None = None,
    fresh: bool = False,
    verifier: Any = None,
    post_speed: float = 1.0,
    redo_chunks: list[int] | None = None,
) -> str | None:
    """Generate audio for one chapter. Returns output file path.

    Args:
        config: AudiobookConfig of the run.
        chapter: The chapter to narrate.
        idx: Chapter number (file name, tags, progress entry, chunk cache).
        total: Number of chapters in the run, for log messages.
        log: Log callback.
        cancel: Cancellation token.
        provider: Unused; kept for call compatibility.
        pool: ProviderPool supplying one TTS provider per device.
        prog_cb: Receives this chapter's progress as a 0–1 fraction.
        pinned_device: Restrict synthesis to one device (chapter-parallel mode).
        subtitle_futures: Shared list collecting async subtitle jobs.
        subtitle_futures_lock: Lock guarding ``subtitle_futures``.
        completed_chunks: Unused; the chunk cache on disk is authoritative.
        fresh: Discard cached chunks and synthesize the whole chapter.
        verifier: Optional ChunkVerifier.
        post_speed: Time-stretch applied while encoding (1.0 = none).
        redo_chunks: Re-synthesize only these chunks and take the rest from
            the chunk cache (see ``_flagged_redo_problem``); an empty list
            re-masters the chapter from its cached chunks alone.
    """
    from audiobook_factory.chapter_pipeline import _expand_chunks, run_chapter_pipeline

    temp_dir = _chapter_temp_dir(config, idx)
    os.makedirs(temp_dir, exist_ok=True)
    resume = redo_chunks is not None or (
        getattr(config, "resume_incomplete_chunks", True) and not config.force_reprocess and not fresh
    )

    def _clear_chunk_cache() -> int:
        return chunk_store.clear_chunks(temp_dir, idx)

    if not resume:
        _clear_chunk_cache()
        shutil.rmtree(os.path.join(temp_dir, "narration_takes"), ignore_errors=True)

    prog_path_out = os.path.join(config.output_dir, "generation_progress.json")
    flagged: list[dict] = []
    flagged_lock = threading.Lock()

    # Both are read in the `finally` below, so they must exist even when the
    # body raises or returns before reaching the subtitle / encode stages.
    sub_future: concurrent.futures.Future | None = None
    chapter_done = False
    carried: list[dict] = []

    def _all_flags() -> list[dict]:
        with flagged_lock:
            again = {f["chunk"] for f in flagged}
            return sorted([f for f in carried if f["chunk"] not in again] + flagged, key=lambda f: f["chunk"])

    try:
        text, sentences, chunks = _plan_chapter_chunks(config, chapter)

        # ── Export text if requested ──────────────────────────────────────────
        if config.export_text:
            txt_name = make_safe_filename(chapter.title, idx, config.output_dir, ".txt")
            txt_path = os.path.join(config.output_dir, txt_name)
            try:
                with open(txt_path, "w", encoding="utf-8") as fh:
                    fh.write(f"{chapter.title}\n{'─' * 60}\n\n{text or ' '.join(sentences or [])}")
                log(f"  [Ch{idx}] Text exported → {txt_name}")
            except OSError as e:
                log(f"  [Ch{idx}] Text export failed: {e}")

        if not chunks:
            log(f"  [Ch{idx}] No text to synthesise — skipping.")
            return None

        tts_jobs = [c.text for c in chunks]
        log(f"  [Ch{idx}] {len(tts_jobs)} TTS chunks…")

        # ── Validate the chunk cache against what is about to be synthesized ──
        styles = _directed_styles(config, chunks)
        line_keys = _line_keys(config, chunks)
        cache_inputs = _cache_inputs(config, chunks, line_keys)
        cache_key = _chunk_cache_fingerprint(config, cache_inputs)
        cache_key_path = os.path.join(temp_dir, _CHUNK_CACHE_KEY_FILE)
        stored_key = ""
        try:
            with open(cache_key_path, encoding="utf-8") as kf:
                stored_key = kf.read().strip()
        except OSError:
            pass
        stale = _cache_key_stale(config, cache_inputs, stored_key, redo_chunks, cache_key, temp_dir)
        if stale and pool is None:
            raise RuntimeError(f"Chapter {idx}: its kept chunks no longer match and no TTS engine is loaded; nothing was deleted.")
        if not _voice_gone(config):
            try:
                with open(os.path.join(temp_dir, _CHUNK_NOVOICE_KEY_FILE), "w", encoding="utf-8") as kf:
                    kf.write(_chunk_cache_fingerprint(config, _cache_inputs(config, chunks, styles), with_voice=False))
            except OSError as exc:
                logger.debug("Could not write the voice-free cache key: %s", exc)
        takes = [(c.takes, c.take) for c in chunks] if getattr(chunks[0], "row_id", None) else []
        moved: dict[int, int] = {}
        if takes and not _voice_gone(config):
            from .narration_book import reconcile_cache

            # A valid manifest can narrow chapter invalidation to individual chunks.
            stale, moved = reconcile_cache(
                Path(temp_dir) / _NARRATION_CACHE_FILE, idx, stored_key, cache_key,
                _chunk_cache_fingerprint(config, _review_settings(config)), chunks, line_keys, config.max_len, redo_chunks,
                key_file=Path(cache_key_path),
                edited=chunk_store.edits_of(chunk_store._entry(prog_path_out, idx)),
            )
        if stale:
            removed = _clear_chunk_cache()
            if removed and resume:
                log(
                    f"  [Ch{idx}] Cached chunks were made from different text, voice or "
                    f"TTS settings — discarding {removed} and re-synthesizing."
                )
        elif redo_chunks:
            chunk_store.remove_chunks(temp_dir, idx, redo_chunks)
        # A chunk whose audio is reused keeps its verification flag, at its new index if it moved.
        taken = set(moved.values()) - moved.keys()  # slots now holding speech from another index
        saved_flags = chunk_store.entry_flags(prog_path_out, idx)
        carried = [
            {**flag, "chunk": index} for flag in saved_flags
            if (was := int(flag["chunk"])) not in taken
            and chunk_store.existing_chunk(temp_dir, idx, index := moved.get(was, was))
        ]
        if carried != saved_flags:
            # Before the cache key makes the moved chunks reusable: an interrupted run must not leave a flag on another line.
            update_chapter_fields(prog_path_out, idx, {"flagged_chunks": carried})
        if stored_key != cache_key and not _voice_gone(config):
            try:
                with open(cache_key_path, "w", encoding="utf-8") as kf:
                    kf.write(cache_key)
            except OSError as exc:
                logger.warning("[Ch%d] Could not write chunk cache key: %s", idx, exc)

        # ── Synthesis ─────────────────────────────────────────────────────────
        voice_bytes = b""
        if config.voice_file and os.path.exists(config.voice_file):
            try:
                with open(config.voice_file, "rb") as vf:
                    voice_bytes = vf.read()
            except Exception as exc:
                log(f"  [Ch{idx}] Warning: Could not read voice_file bytes: {exc}")

        def _chunks_done(indices: list[int]) -> None:
            update_chapter_chunks(prog_path_out, idx, indices)

        chunk_texts = _expand_chunks(tts_jobs, config.max_len, float(config.pause))[0]
        # Edits from the chunk editor apply after planning: the cache key above hashed the plan only.
        overrides, stale = chunk_store.resolve_overrides(
            chunk_store.edits_of(chunk_store._entry(prog_path_out, idx), config.max_len), chunk_texts,
        )
        if stale:
            log(f"  [Ch{idx}] Dropping edit(s) of chunk(s) {stale}: the chapter text changed since they were made.")
            chunk_store.drop_stale_edits(prog_path_out, idx, stale)

        def _chunk_flagged(chunk_index: int, reason: str) -> None:
            spoken = overrides.get(chunk_index, chunk_texts[chunk_index])
            with flagged_lock:
                flagged.append({"chunk": chunk_index, "reason": reason, "text": spoken[:120]})
            log(f"  [Ch{idx}] ⚠ Chunk {chunk_index} kept despite failing verification: {reason}")

        chapter_wav_path = os.path.join(temp_dir, "chapter_mastered.wav")
        master_info: dict = {}
        run_config = config
        if takes or redo_chunks is not None:
            run_config = dataclasses.replace(
                config, narration_pacing=config.narration_pacing or bool(takes),
                resume_incomplete_chunks=config.resume_incomplete_chunks or redo_chunks is not None,
            )
        chunk_durations = run_chapter_pipeline(
            sentences=tts_jobs,
            voice_ref=voice_bytes,
            out_wav_path=chapter_wav_path,
            out_dir=temp_dir,
            chapter_index=idx,
            # A redo always resumes from the cache, whatever resume_incomplete_chunks says.
            config=run_config,
            pool=pool,
            cancel_token=cancel,
            log_callback=log,
            progress_callback=prog_cb,
            pinned_device=pinned_device,
            completed_chunks=None if resume else [],
            chunk_pauses=[c.pause_after for c in chunks],
            **({"chunk_styles": styles, "keep_edited_styles": getattr(chunks[0], "reviewed", False)} if styles else {}),
            **({"chunk_takes": takes} if any(count > 1 for count, _ in takes) else {}),
            **({"chunk_voices": voice_palette.line_references(config, chunks)} if config.voice_palette and not _voice_gone(config) else {}),
            verifier=verifier,
            chunks_completed_cb=_chunks_done,
            chunk_flagged_cb=_chunk_flagged,
            master_info=master_info,
            chunk_text_overrides=overrides,
        )

        if cancel.is_cancelled:
            return None
        if not os.path.exists(chapter_wav_path):
            log(f"  [Ch{idx}] ❌ No audio was produced. Skipping.")
            return None

        if master_info.get("timeline"):
            from audiobook_factory.narration_edges import timeline_chunks

            chunks = timeline_chunks(chunks, master_info["timeline"])

        # ── Generate Subtitles Asynchronously ─────────────────────────────────
        if config.export_lrc or config.export_srt or config.export_vtt:
            if subtitle_futures is not None and subtitle_futures_lock is not None:
                sub_future = _subtitle_executor.submit(
                    _generate_subtitles,
                    config, chapter, idx, chunks, chunk_durations, log, post_speed,
                )
                with subtitle_futures_lock:
                    subtitle_futures.append((idx, sub_future))
            else:
                _generate_subtitles(config, chapter, idx, chunks, chunk_durations, log, post_speed)

        # ── Encode ────────────────────────────────────────────────────────────
        safe_name  = make_safe_filename(chapter.title, idx, config.output_dir,
                                        f".{config.output_format}")
        out_path   = os.path.join(config.output_dir, safe_name)
        _encode_chapter(
            chapter_wav_path, out_path, config, chapter, idx,
            _ensure_valid_cover_image(config.cover_image, temp_dir),
            post_speed, bool(master_info.get("normalized", True)), log,
        )

        audio_seconds = (sum(chunk_durations) + sum(c.pause_after for c in chunks)) / (post_speed or 1.0)
        update_chapter_fields(prog_path_out, idx, {
            "duration": round(audio_seconds, 2),
            "flagged_chunks": _all_flags(),
        })
        log(f"  [Ch{idx}] 🎧 {_format_hms(audio_seconds)} of audio.")

        chapter_done = True
        return out_path

    finally:
        if sub_future is not None:
            try:
                sub_future.result(timeout=30.0)
            except Exception as exc:
                logger.warning("[Ch%d] Subtitle future failed: %s", idx, exc)
        # An unfinished chapter keeps its chunks so the next attempt or run
        # resumes from them instead of re-synthesizing the whole chapter; a
        # finished one keeps them for the chunk editor, until "Finish book".
        keep_chunks = chapter_done or (
            not config.force_reprocess
            and getattr(config, "resume_incomplete_chunks", True)
        )
        if keep_chunks and not chapter_done and flagged:
            # The next run reuses these chunks, so it must still know they failed verification.
            update_chapter_fields(prog_path_out, idx, {"flagged_chunks": _all_flags()})
        _prune_chapter_temp_dir(temp_dir, idx, keep_chunks)


# ── Voice Studio preview provider cache ─────────────────────────────────────
# preview_tts() is called on every "Preview voice" click in the Voice Studio
# tab and is separate from the GPUPoolManager pool used by run_pipeline().
# Previously it called get_tts_provider() fresh on every single call and
# never released the result, so each preview click (and every provider
# switch in the dropdown) permanently loaded another full model onto the
# GPU. Repeated previews, or previewing more than one TTS engine in the
# same session, eventually exhausted VRAM. Cache one instance and clean up
# the old one whenever the requested provider changes.
_preview_provider_cache: dict[str, Any] = {"name": None, "provider": None, "key": None}
# Held for a whole preview, not just the cache lookup: one model must not be
# called from two threads, and a job's cleanup must wait for a running preview.
_preview_cache_lock = threading.RLock()
_PREVIEW_POOL_WAIT_SEC: float = 10.0


def _cleanup_preview_provider() -> None:
    """Releases the cached Voice Studio preview provider, if any."""
    with _preview_cache_lock:
        provider = _preview_provider_cache.get("provider")
        if provider is not None:
            try:
                provider.cleanup()
            except Exception as exc:
                logger.warning("[preview_tts] Error cleaning up cached preview provider: %s", exc)
        _preview_provider_cache["provider"] = None
        _preview_provider_cache["name"] = None
        _preview_provider_cache["key"] = None


atexit.register(_cleanup_preview_provider)


def _preview_chunks(text: str, config: AudiobookConfig) -> list:
    """The chunks a test text is spoken in, planned like a chapter's."""
    from audiobook_factory.chunk_planner import plan_chunks

    try:
        return plan_chunks(
            text, None, config.max_len, config.pause, getattr(config, "para_pause", config.pause),
            pack_sentences=getattr(config, "pack_sentences", True),
            narration_pacing=getattr(config, "narration_pacing", False),
        )
    except Exception as exc:
        logger.debug("[preview_tts] Could not plan chunks (%s); speaking the text in one piece.", exc)
        return []


def _join_preview_audio(
    parts: list[bytes | str], pauses: list[float], out_path: str, *, paced: bool = False,
) -> None:
    """Writes the chunk audio of a preview, with its pauses, as one WAV file."""
    import io

    import numpy as np

    pieces: list[Any] = []
    rate = 0
    previous_tail = 0.0
    for index, part in enumerate(parts):
        data, part_rate = sf.read(io.BytesIO(part) if isinstance(part, (bytes, bytearray)) else part, dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        rate = rate or part_rate
        if paced:
            from audiobook_factory.narration_edges import edge_padding, remaining_gap

            leading, trailing = edge_padding(data, part_rate)
        if index:
            gap = float(pauses[index - 1])
            if paced:
                gap = remaining_gap(gap, previous_tail, leading / part_rate)
            pieces.append(np.zeros(int(rate * max(0.0, gap)), dtype=np.float32))
        if paced:
            previous_tail = trailing / part_rate
        pieces.append(data)
    sf.write(out_path, np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32), rate or 24000)


class _Deadline:
    """Cancel token that fires after *seconds* (for ``ProviderPool.acquire``)."""

    def __init__(self, seconds: float) -> None:
        self._end = time.monotonic() + seconds

    @property
    def is_cancelled(self) -> bool:
        return time.monotonic() >= self._end


def _pool_for_preview(provider_name: str, config: AudiobookConfig | None = None) -> Any:
    """The idle job pool of *provider_name* to borrow a model from, or None.

    With *config*, a pool loaded with another model size or engine options is
    not borrowed (the preview would speak with the wrong model): it is freed
    like another engine's pool and the caller loads its own.

    Refuses while any pool is synthesizing: a preview would then load a
    second copy of a model, or share a GPU with the job, and run out of
    memory. Idle pools of other engines are freed so their weights do not
    sit next to the preview model.
    """
    from audiobook_factory.gpu_pool import GPUPoolManager

    manager = GPUPoolManager.instance()
    pools = manager.all_pools()
    # Includes a pool still loading, which all_pools() leaves out.
    busy = manager.busy_providers()
    if busy:
        raise RuntimeError(
            f"A book is being generated with {', '.join(busy)}. Test the voice after it finishes "
            "(a preview now would load a second copy of the model)."
        )
    for name in pools:
        if name != provider_name:
            try:
                manager.evict(name)
            except RuntimeError as exc:
                raise RuntimeError(f"A book is being generated with {name}. Test the voice after it finishes.") from exc
    pool = pools.get(provider_name)
    if pool is not None and config is not None and not _load_key_matches(getattr(pool, "load_key", None), config):
        try:
            manager.evict(provider_name)
        except RuntimeError as exc:
            raise RuntimeError(f"A book is being generated with {provider_name}. Test the voice after it finishes.") from exc
        return None
    return pool


def _cached_preview_provider(config: AudiobookConfig) -> Any:
    """The one cached preview model, (re)created for *config* if needed.

    The caller holds ``_preview_cache_lock``.
    """
    from audiobook_factory.tts_providers import get_tts_provider

    provider = _preview_provider_cache.get("provider")
    cached_name = _preview_provider_cache.get("name")
    current_key = (
        config.tts_provider_name,
        getattr(config, "tts_model_name", getattr(config, "tts_model_variant", "")),
        getattr(config, "quantization", ""),
    )
    if provider is None or _preview_provider_cache.get("key") != current_key or cached_name != config.tts_provider_name:
        if provider is not None:
            logger.info(
                "[preview_tts] Switching preview provider %s -> %s: freeing previous model.",
                cached_name, config.tts_provider_name,
            )
            try:
                provider.cleanup()
            except Exception as exc:
                logger.warning("[preview_tts] Error cleaning up previous preview provider: %s", exc)
        provider = get_tts_provider(config.tts_provider_name, config)
        _preview_provider_cache.update(provider=provider, name=config.tts_provider_name, key=current_key)
    else:
        # The cached instance still holds the config it was built with;
        # without this, edited sampling settings, language, instruct text or
        # transcript are ignored until the model itself changes.
        provider.config = config
    return provider


def _speak_preview(provider: Any, text: str, config: AudiobookConfig, out_path: str) -> None:
    """Synthesizes *text* with *provider* into *out_path*."""
    chunks = _preview_chunks(text, config)
    if len(chunks) <= 1:
        provider.synthesize(text, config.voice_file, out_path)
        return
    # Long test text is cut like a chapter: one call for several paragraphs
    # runs past the engine's length budget.
    voice_bytes = b""
    if config.voice_file and os.path.isfile(config.voice_file):
        with open(config.voice_file, "rb") as vf:
            voice_bytes = vf.read()
    results = provider.synthesize_batch(
        texts=[chunk.text for chunk in chunks], voice_ref=voice_bytes, return_bytes=True,
    )
    _join_preview_audio([audio for audio, _ in results], [c.pause_after for c in chunks], out_path,
                        paced=getattr(config, "narration_pacing", False))


def preview_tts(text: str, config: AudiobookConfig) -> bytes | None:
    """
    Generate a short TTS preview and return raw WAV bytes.
    Used by the Voice Studio tab.

    Borrows the model of an idle job pool of the same engine when there is
    one; otherwise reuses a single cached provider, freeing the previous
    one's GPU memory when the requested provider name or variant changes.
    Refuses while a book is being generated. Previews run one at a time.
    """
    if not text.strip():
        return None
    if config.voice_palette:
        voice_palette.check(config)
        config = voice_palette.reference(config)

    with tempfile.TemporaryDirectory(dir=str(_TEMP_DIR)) as tmp:
        out_path = os.path.join(tmp, "preview.wav")
        with _preview_cache_lock:
            pool = _pool_for_preview(config.tts_provider_name, config)
            if pool is not None:
                try:
                    provider = pool.acquire(cancel_token=_Deadline(_PREVIEW_POOL_WAIT_SEC))
                except _CANCELLED_ERRORS as exc:
                    raise RuntimeError("A book is being generated. Test the voice after it finishes.") from exc
                try:
                    provider.config = config
                    _speak_preview(provider, text.strip(), config, out_path)
                finally:
                    pool.release(provider)
            else:
                try:
                    _speak_preview(_cached_preview_provider(config), text.strip(), config, out_path)
                except Exception as e:
                    logger.warning("[preview_tts] Error: %s", e)
                    # The cached provider may be in a bad state (e.g. OOM
                    # mid-load): drop it so the next preview starts clean.
                    _cleanup_preview_provider()
                    raise
        if os.path.exists(out_path):
            with open(out_path, "rb") as f:
                return f.read()
    return None
