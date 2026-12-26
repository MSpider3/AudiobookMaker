"""The chunk cache as the user sees it: kept chunks, text edits, "finish book".

A chapter's chunk audio lives in ``<output>/.temp_chunks/abm_chNNN`` as
``chunk_ch_<chapter>_<index>.flac`` (older caches hold ``.wav``; both are read).
Chunks are kept after a chapter is finished so a single chunk can be edited and
remade, until the user finishes the book and deletes them.

Edited text is stored per chapter in the progress file under ``chunk_edits``
(``{"<index>": {"original": planned text, "text": edited text}}``). It is applied
*after* chunks are planned and never enters the chunk-cache fingerprint, so an
edit cannot invalidate the other chunks. An edit whose ``original`` no longer
matches the planned chunk (the chapter text changed) is stale and is dropped.

Takes are other readings of one chunk, kept as
``narration_takes/<index>/<take>.wav`` in the chapter folder. The one in the
book is simply the chunk file, so choosing a take writes it there and nothing
about the choice has to be saved anywhere else.
"""
from __future__ import annotations

import io
import logging
import os
import re
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from audiobook_factory.progress_io import read_progress_file, update_chapter_fields

logger = logging.getLogger(__name__)

CHUNK_DIR_NAME: str = ".temp_chunks"
_CHAPTER_DIR_RE = re.compile(r"^abm_ch(\d+)$", re.ASCII)
_PREFERRED_EXT: str = ".flac"
_CHUNK_EXTS: tuple[str, ...] = (".flac", ".wav")
_EDITS_KEY: str = "chunk_edits"
_MAX_EDIT_FACTOR: int = 4   # an edit may be at most this many times the chunk limit
# Edits are a read-modify-write of one progress key; two UI clicks must not lose one.
_EDITS_LOCK = threading.Lock()
TAKES_DIR_NAME: str = "narration_takes"
TAKE_NUMBERS: tuple[int, ...] = (1, 2, 3)


class EditRefused(RuntimeError):
    """The book is being generated, so its chunks cannot be edited or deleted now."""


# ── Files ─────────────────────────────────────────────────────────────────────

def chunk_filename(chapter: int, index: int, ext: str = _PREFERRED_EXT) -> str:
    """File name of one chunk."""
    return f"chunk_ch_{chapter}_{index}{ext}"


def existing_chunk(out_dir: str, chapter: int, index: int) -> str | None:
    """Path of the chunk file on disk (FLAC first, then an old WAV), or None."""
    for ext in _CHUNK_EXTS:
        path = os.path.join(out_dir, chunk_filename(chapter, index, ext))
        if os.path.exists(path):
            return path
    return None


def encode_chunk(data: bytes) -> tuple[bytes, str]:
    """Provider WAV bytes as FLAC (24-bit, lossless enough to re-master), with the file extension.

    Bytes soundfile cannot decode are returned unchanged with ``.wav``, so the
    chunk is still kept and fails later where it always did.
    """
    try:
        import numpy as np
        import soundfile as sf

        samples, rate = sf.read(io.BytesIO(data), dtype="float32")
        buffer = io.BytesIO()
        sf.write(buffer, np.clip(samples, -1.0, 1.0), rate, format="FLAC", subtype="PCM_24")
        return buffer.getvalue(), _PREFERRED_EXT
    except Exception as exc:
        logger.debug("Chunk kept as WAV, FLAC encoding failed: %s", exc)
        return data, ".wav"


def write_chunk(out_dir: str, chapter: int, index: int, data: bytes) -> str:
    """Writes a chunk so a file on disk is always a complete chunk; returns its path.

    The chunk cache treats an existing file as finished work, so a crash
    mid-write must never leave a truncated file under the final name. A chunk
    of the other format (an old WAV) is removed so the new one is the only copy.
    """
    payload, ext = encode_chunk(data)
    path = os.path.join(out_dir, chunk_filename(chapter, index, ext))
    tmp_path = f"{path}.part"
    with open(tmp_path, "wb") as fh:
        fh.write(payload)
    os.replace(tmp_path, path)
    for other in _CHUNK_EXTS:
        if other != ext:
            _remove(os.path.join(out_dir, chunk_filename(chapter, index, other)))
    return path


def remove_chunks(out_dir: str, chapter: int, indices: list[int]) -> None:
    """Deletes these chunks (either format)."""
    for index in indices:
        for ext in _CHUNK_EXTS:
            _remove(os.path.join(out_dir, chunk_filename(chapter, index, ext)))


def clear_chunks(out_dir: str, chapter: int) -> int:
    """Deletes every chunk and unfinished write of a chapter; returns the count."""
    prefix = f"chunk_ch_{chapter}_"
    removed = 0
    try:
        for name in os.listdir(out_dir):
            if name.startswith(prefix) and name.endswith((*_CHUNK_EXTS, ".part")):
                _remove(os.path.join(out_dir, name))
                removed += 1
    except OSError as exc:
        logger.warning("Could not clear chunk files in %s: %s", out_dir, exc)
    return removed


def is_chunk_file(name: str, chapter: int) -> bool:
    """True for a finished chunk file of this chapter."""
    return name.startswith(f"chunk_ch_{chapter}_") and name.endswith(_CHUNK_EXTS)


def _remove(path: str) -> None:
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except OSError as exc:
        logger.warning("Failed to remove chunk file %s: %s", path, exc)


def finish_book(output_dir: str, *, running: bool = False) -> int:
    """Deletes the kept chunks of a book; returns the number of chapter folders removed.

    Only ``.temp_chunks/abm_chNNN`` folders go: never the book, the chapter
    files, subtitles or the progress file. Chapters the progress file lists as
    not completed keep theirs: they resume from those chunks.

    Raises:
        EditRefused: The book is being generated.
    """
    if running:
        raise EditRefused("This book is being generated; wait for it to finish first.")
    root = os.path.join(output_dir, CHUNK_DIR_NAME)
    removed = 0
    try:
        names = os.listdir(root)
    except OSError:
        return 0
    try:
        listed = read_progress_file(os.path.join(output_dir, "generation_progress.json")).get("chapters", [])
        unfinished = {str(c.get("num")) for c in listed if isinstance(c, dict) and c.get("status") != "completed"}
    except (FileNotFoundError, ValueError):
        unfinished = set()  # no progress file: nothing to resume, delete all
    for name in names:
        target = os.path.join(root, name)
        match = _CHAPTER_DIR_RE.match(name)
        if match and str(int(match.group(1))) in unfinished:
            continue
        if match and os.path.isdir(target) and not os.path.islink(target):
            shutil.rmtree(target, ignore_errors=True)
            removed += 1
    try:
        os.rmdir(root)  # only when nothing else is in it
    except OSError:
        pass
    return removed


# ── Takes ─────────────────────────────────────────────────────────────────────

def chapter_dir(output_dir: str, chapter: int) -> str:
    """The chunk folder of one chapter."""
    return os.path.join(output_dir, CHUNK_DIR_NAME, f"abm_ch{chapter:03d}")


def take_path(out_dir: str, index: int, take: int) -> str:
    """File of one take of one chunk."""
    return os.path.join(out_dir, TAKES_DIR_NAME, str(int(index)), f"{int(take)}.wav")


def drop_takes(out_dir: str, indices: list[int] | None = None) -> None:
    """Deletes the takes of these chunks (all of the chapter's when None): their words or voice changed."""
    root = os.path.join(out_dir, TAKES_DIR_NAME)
    for target in [root] if indices is None else [os.path.join(root, str(int(i))) for i in indices]:
        shutil.rmtree(target, ignore_errors=True)


def _same_audio(take_file: str, chunk_file: str) -> bool:
    """True when *take_file*, stored as a chunk, would sound exactly like *chunk_file*."""
    try:
        import numpy as np
        import soundfile as sf

        with open(take_file, "rb") as fh:
            stored = sf.read(io.BytesIO(encode_chunk(fh.read())[0]), dtype="float32")
        kept = sf.read(chunk_file, dtype="float32")
    except (ImportError, OSError, RuntimeError, ValueError):
        return False
    return stored[1] == kept[1] and np.array_equal(stored[0], kept[0])


def take_in_book(out_dir: str, chapter: int, index: int) -> int | None:
    """Number of the take whose audio the book has now, or None."""
    chunk = existing_chunk(out_dir, chapter, index)
    if not chunk:
        return None
    return next((t for t in TAKE_NUMBERS
                 if os.path.isfile(path := take_path(out_dir, index, t)) and _same_audio(path, chunk)), None)


def keep_take(out_dir: str, chapter: int, index: int) -> int | None:
    """Saves the audio now in the book as a take, unless it already is one; returns its number."""
    if (found := take_in_book(out_dir, chapter, index)) is not None:
        return found
    chunk = existing_chunk(out_dir, chapter, index)
    free = next((t for t in TAKE_NUMBERS if not os.path.exists(take_path(out_dir, index, t))), None)
    if not chunk or free is None:
        return None
    import soundfile as sf

    path = take_path(out_dir, index, free)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    samples, rate = sf.read(chunk, dtype="float32")
    sf.write(f"{path}.part", samples, rate, format="WAV", subtype="PCM_24")
    os.replace(f"{path}.part", path)
    return free


@dataclass(frozen=True)
class TakeInfo:
    """One take as the editor shows it."""

    take: int
    path: str
    duration: float | None
    flags: list[str]     # from narration_quality.inspect_clip
    in_book: bool


def list_takes(out_dir: str, chapter: int, index: int) -> list[TakeInfo]:
    """The takes kept for a chunk, by number."""
    from audiobook_factory.narration_quality import inspect_clip

    current = take_in_book(out_dir, chapter, index)
    found = []
    for take in TAKE_NUMBERS:
        path = take_path(out_dir, index, take)
        if os.path.isfile(path):
            report = inspect_clip(Path(path))
            found.append(TakeInfo(take, path, report["duration"], report["flags"], take == current))
    return found


def use_take(prog_path: str, out_dir: str, chapter: int, index: int, take: int) -> None:
    """Makes a take the chunk's audio. Nothing is spoken; the chapter must be rebuilt afterwards.

    The chunk's "failed verification" flag goes too: the user has judged this
    audio, and "redo flagged" must not replace it.

    Raises:
        ValueError: There is no such take, or it cannot be played.
    """
    from audiobook_factory.narration_quality import inspect_clip

    path = take_path(out_dir, index, take)
    if take not in TAKE_NUMBERS or not os.path.isfile(path):
        raise ValueError("That take is not there any more; press Refresh.")
    if set(inspect_clip(Path(path))["flags"]) - {"clipping"}:
        raise ValueError("That take has no usable sound.")
    with open(path, "rb") as fh:
        write_chunk(out_dir, chapter, index, fh.read())
    flags = entry_flags(prog_path, chapter)
    if any(int(f["chunk"]) == index for f in flags):
        update_chapter_fields(prog_path, chapter, {"flagged_chunks": [f for f in flags if int(f["chunk"]) != index]})


# ── Edits ─────────────────────────────────────────────────────────────────────

def is_index(value: Any) -> bool:
    """True when ``str(value)`` is plain ASCII digits (``'\u00b2'.isdigit()`` is True but ``int()`` rejects it)."""
    text = str(value).strip()
    return text.isascii() and text.isdecimal()


def normalize_redo(raw: Any) -> dict[int, list[int]]:
    """``config.redo_chunks`` as ``{chapter: sorted chunk indices}``; junk entries are ignored.

    An empty list means "rebuild the chapter from its chunks" (no chunk is remade).
    """
    out: dict[int, list[int]] = {}
    if not isinstance(raw, dict):
        return out
    for key, value in raw.items():
        if not is_index(key):
            continue
        items = value if isinstance(value, (list, tuple, set)) else []
        out[int(key)] = sorted({int(i) for i in items if is_index(i)})
    return out


def edits_of(entry: Any, max_len: int | None = None) -> dict[int, dict[str, str]]:
    """The valid ``chunk_edits`` of a progress entry, keyed by chunk index.

    With *max_len*, an edit longer than ``max_len * 4`` characters is ignored (and logged).
    """
    raw = entry.get(_EDITS_KEY) if isinstance(entry, dict) else None
    edits: dict[int, dict[str, str]] = {}
    if not isinstance(raw, dict):
        return edits
    for key, value in raw.items():
        if (
            is_index(key) and isinstance(value, dict)
            and isinstance(value.get("original"), str) and isinstance(value.get("text"), str)
            and value["text"].strip()
        ):
            if max_len and len(value["text"]) > max_len * _MAX_EDIT_FACTOR:
                logger.warning("Ignoring chunk edit %s: %d characters is too long.", key, len(value["text"]))
                continue
            edits[int(key)] = {"original": value["original"], "text": value["text"]}
    return edits


def resolve_overrides(
    edits: dict[int, dict[str, str]], planned_texts: list[str],
) -> tuple[dict[int, str], list[int]]:
    """Splits edits into ``({index: text to speak}, [stale indices])``.

    An edit is current only while the chunk it was made on is still planned.
    """
    current: dict[int, str] = {}
    stale: list[int] = []
    for index, edit in edits.items():
        if 0 <= index < len(planned_texts) and planned_texts[index] == edit["original"]:
            current[index] = edit["text"]
        else:
            stale.append(index)
    return current, sorted(stale)


def drop_stale_edits(prog_path: str, chapter: int, stale: list[int]) -> None:
    """Removes stale edits from the progress file, under its existing lock."""
    if not stale:
        return
    with _EDITS_LOCK:
        entry = _entry(prog_path, chapter)
        kept = {str(i): e for i, e in edits_of(entry).items() if i not in stale}
        update_chapter_fields(prog_path, chapter, {_EDITS_KEY: kept})


def _entry(prog_path: str, chapter: int) -> dict[str, Any]:
    try:
        chapters = read_progress_file(prog_path).get("chapters", [])
    except (FileNotFoundError, ValueError):
        return {}
    return next((c for c in chapters if isinstance(c, dict) and str(c.get("num")) == str(chapter)), {})


def entry_flags(prog_path: str, chapter: int) -> list[dict[str, Any]]:
    """The ``flagged_chunks`` stored for a chapter."""
    flags = _entry(prog_path, chapter).get("flagged_chunks") or []
    return [f for f in flags if isinstance(f, dict) and is_index(f.get("chunk", ""))]


def save_edit(
    prog_path: str, chapter: int, index: int, original: str, text: str,
    *, max_len: int, pause: float, running: bool = False,
) -> None:
    """Stores edited text for one chunk. Saving the original text again removes the edit.

    Raises:
        EditRefused: The book is being generated.
        ValueError: The text is empty, or longer than one chunk may be (a split
            would shift the numbering of every later chunk).
    """
    from audiobook_factory.chapter_pipeline import _expand_chunks

    if running:
        raise EditRefused("This book is being generated; wait for it to finish before editing chunks.")
    text = (text or "").strip()
    if not text:
        raise ValueError("A chunk can't be empty.")
    if len(text) > max_len * _MAX_EDIT_FACTOR:
        raise ValueError(f"Too long: a chunk edit may have at most {max_len * _MAX_EDIT_FACTOR} characters.")
    if text != original and len(_expand_chunks([text], max_len, pause)[0]) != 1:
        raise ValueError(f"Too long for one chunk (the limit is {max_len} characters); shorten it.")
    with _EDITS_LOCK:
        edits = {str(i): e for i, e in edits_of(_entry(prog_path, chapter), max_len).items()}
        if text == original:
            edits.pop(str(index), None)
        else:
            edits[str(index)] = {"original": original, "text": text}
        update_chapter_fields(prog_path, chapter, {_EDITS_KEY: edits})


# ── Listing ───────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ChunkInfo:
    """One chunk as the editor shows it."""

    index: int
    planned: str     # text the chapter plan gives this chunk
    text: str        # text that is spoken (the edit, when there is one)
    edited: bool
    flag: str        # why verification flagged it, "" when it did not
    audio: str       # kept audio file, "" when none is on disk


def list_chunks(
    config: Any, entry: dict[str, Any], planner: Callable[[Any, Any], list[str]] | None = None,
) -> list[ChunkInfo]:
    """The chunks of a chapter, flagged ones first, then in reading order.

    Args:
        config: AudiobookConfig of the book (``output_dir``, ``max_len``...).
        entry: The chapter's progress entry (text, flags, edits).
        planner: ``planner(config, chapter) -> planned chunk texts``; defaults to
            the pipeline's own plan (a parameter so tests need no pipeline).
    """
    from audiobook_factory.text_extractor import ExtractedChapter

    num = int(entry["num"])
    chapter = ExtractedChapter(
        num=num, title=str(entry.get("title", "")),
        text=str(entry.get("text") or ""), sentences=list(entry.get("sentences") or []),
        narration_cues=entry.get("narration_cues") or {},
    )
    planned = (planner or planned_chunk_texts)(config, chapter)
    overrides, _stale = resolve_overrides(edits_of(entry, config.max_len), planned)
    flags = {int(f["chunk"]): str(f.get("reason", "")) for f in (entry.get("flagged_chunks") or [])
             if isinstance(f, dict) and is_index(f.get("chunk", ""))}
    temp_dir = chapter_dir(config.output_dir, num)
    chunks = [
        ChunkInfo(
            index=i, planned=text, text=overrides.get(i, text), edited=i in overrides,
            flag=flags.get(i, ""), audio=existing_chunk(temp_dir, num, i) or "",
        )
        for i, text in enumerate(planned)
    ]
    return sorted(chunks, key=lambda c: (not c.flag, c.index))


def planned_chunk_texts(config: Any, chapter: Any) -> list[str]:
    """Chunk texts as numbered in the chunk cache and in ``flagged_chunks``."""
    from audiobook_factory.chapter_pipeline import _expand_chunks
    from audiobook_factory.chapter_text import _plan_chapter_chunks

    jobs = [c.text for c in _plan_chapter_chunks(config, chapter)[2]]
    return _expand_chunks(jobs, config.max_len, float(config.pause))[0]
