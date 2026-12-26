"""The narrator clip, its transcript and the cover: found, checked and kept with the book."""
from __future__ import annotations

import dataclasses
import logging
import os
import shutil
from pathlib import Path
from typing import Callable

import soundfile as sf

from audiobook_factory.config import AudiobookConfig
from audiobook_factory.book_metadata import looks_like_image as _looks_like_image


logger = logging.getLogger(__name__)

_VOICE_DIR_NAME: str = "voice"
_MAX_TRANSCRIPT_BYTES: int = 64 * 1024

# A transcript this short may be a file path typed where the words belong.
_MAX_PATH_LIKE_TRANSCRIPT_CHARS: int = 1024

# Narration runs at two to three words a second; outside this range the
# transcript cannot be what is said in the reference clip.
_MIN_TRANSCRIPT_WORDS_PER_SECOND: float = 0.5
_MAX_TRANSCRIPT_WORDS_PER_SECOND: float = 6.0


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
