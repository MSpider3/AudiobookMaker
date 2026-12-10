from __future__ import annotations

import os
import json
import re
import subprocess
import sys
import shutil
import tempfile
import logging

logger = logging.getLogger(__name__)


def seconds_to_srt_time(seconds):
    """Converts seconds to SRT timestamp format (HH:MM:SS,ms)."""
    ms = int(seconds * 1000)
    minutes, seconds = divmod(ms // 1000, 60)
    hours, minutes = divmod(minutes, 60)
    ms = ms % 1000
    return f"{hours:02d}:{minutes:02d}:{seconds % 60:02d},{ms:03d}"


def seconds_to_vtt_time(seconds):
    """Converts seconds to WebVTT timestamp format (HH:MM:SS.mmm)."""
    ms = int(seconds * 1000)
    minutes, seconds = divmod(ms // 1000, 60)
    hours, minutes = divmod(minutes, 60)
    ms = ms % 1000
    return f"{hours:02d}:{minutes:02d}:{seconds % 60:02d}.{ms:03d}"


def normalize_chapter_title_for_matching(title: str):
    if not title:
        return None, ""
    cleaned = re.sub(r'\(~[\d,]+\s*words\)', '', str(title)).strip().lower()
    num_match = re.search(r'^(?:chapter|chap|ch\.?)?\s*(\d+)\b', cleaned, re.IGNORECASE)
    ch_num = int(num_match.group(1)) if num_match else None
    core_text = re.sub(r'^(?:chapter|chap|ch\.?)?\s*\d+[:.\-\s]*', '', cleaned).strip()
    return ch_num, core_text or cleaned


def format_hms(seconds: float | None) -> str:
    """Formats a duration as H:MM:SS (``—`` when unknown)."""
    if seconds is None:
        return "—"
    try:
        seconds = int(max(0.0, float(seconds)))
    except (TypeError, ValueError):
        return "—"
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+!|~-])")


def md_escape(value: object) -> str:
    """*value* as plain text in Gradio Markdown: no links, images (``![x](url)`` fetches the URL) or HTML."""
    text = " ".join(str(value).split())
    # HTML entities, not backslashes: a renderer that passes raw HTML through ignores "\<".
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return _MD_SPECIAL.sub(r"\\\1", text)


def is_inside(path: str, base: str) -> bool:
    """True when the resolved *path* is *base* or lies beneath it."""
    path = os.path.realpath(path)
    base = os.path.realpath(base)
    return path == base or path.startswith(base + os.sep)


# The Rust extension is looked up at call time, not import time: on
# Kaggle/Colab it may be compiled after this module was first imported, and
# checking on each chapter finds the fresh .so without a kernel restart.
def _check_rust() -> bool:
    """Return True if audiobook_rust.master_audio is importable right now."""
    try:
        import importlib
        importlib.invalidate_caches()
        import audiobook_rust
        return hasattr(audiobook_rust, "master_audio")
    except ImportError:
        return False


def _cleanup_chunk_files(paths: list[str | None]) -> None:
    """Removes temporary chunk WAV files. Logs warnings for failures.

    Thread-safe. Safe to call with an empty list or paths that no longer exist.
    """
    for path in paths:
        if not path:
            continue
        try:
            if os.path.exists(path):
                os.remove(path)
        except OSError as exc:
            logger.warning("Failed to remove temp chunk file %s: %s", path, exc)


_DONE_PREFIX = "__DONE__::"


def encode_done_message(files=None) -> str:
    """Builds the log-queue sentinel that carries a run's output file list.

    The list is JSON-encoded: joining paths with a comma broke on any book or
    chapter title containing one ("The Lion, the Witch and the Wardrobe").
    """
    return _DONE_PREFIX + json.dumps(list(files or []))


def decode_done_message(msg: str):
    """Returns the file list from a done sentinel, or None if `msg` is not one."""
    if not isinstance(msg, str) or not msg.startswith(_DONE_PREFIX):
        return None
    payload = msg[len(_DONE_PREFIX):]
    if not payload:
        return []
    try:
        files = json.loads(payload)
    except ValueError:
        return [payload]
    return [f for f in files if isinstance(f, str)] if isinstance(files, list) else []
