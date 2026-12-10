"""Pack and unpack the files a resumed AudiobookMaker run needs.

Notebook sessions (Kaggle, Colab) lose their disk. Everything resume reads
lives under the output root (default ``audiobook_output``): each book's
``generation_progress.json``, finished chapter files and the ``.temp_chunks``
chunks (kept for the chunk editor; unfinished chapters resume from them). This module zips that tree (minus model
weights and the HF cache) and restores it safely.
"""
from __future__ import annotations

import fnmatch
import json
import os
import stat
import zipfile
from datetime import datetime

PROGRESS_FILE_NAME: str = "generation_progress.json"
ARCHIVE_NAME: str = "abm_progress.zip"
# Model weights and the HF cache live outside the output root, so no directory
# is excluded by name (a book called "models" must be packed); only weight files.
MANIFEST_NAME: str = ".abm_archive.json"
_EXCLUDED_FILES: frozenset[str] = frozenset({MANIFEST_NAME, ".abm_ui_secret"})
_EXCLUDED_PATTERNS: tuple[str, ...] = (
    "*.safetensors", "*.bin", "*.pt", "*.pth", "*.ckpt", "*.gguf", "*.onnx",
)


def _excluded(name: str) -> bool:
    return name in _EXCLUDED_FILES or any(fnmatch.fnmatch(name.lower(), p) for p in _EXCLUDED_PATTERNS)


def _ascii_int(value: object) -> int | None:
    """``int(value)`` for plain ASCII digits only; None for anything else (e.g. '\u00b2')."""
    text = str(value)
    return int(text) if text.isascii() and text.isdecimal() else None


def _finished_chunk_dirs(root: str) -> list[str]:
    """Chunk folders (``.temp_chunks/abm_chNNN``) of chapters whose progress status is completed."""
    finished: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        if PROGRESS_FILE_NAME not in filenames:
            continue
        try:
            with open(os.path.join(dirpath, PROGRESS_FILE_NAME), encoding="utf-8") as fh:
                chapters = json.load(fh).get("chapters", [])
        except (OSError, ValueError):
            continue  # unreadable progress: keep every chunk
        for entry in chapters:
            num = _ascii_int(entry.get("num")) if isinstance(entry, dict) and entry.get("status") == "completed" else None
            if num is not None:
                finished.append(os.path.join(dirpath, ".temp_chunks", f"abm_ch{num:03d}"))
    return finished


def pack(output_root: str, archive_path: str, include_chunks: bool = True, book_dir: bool = False) -> int:
    """Zip ``output_root`` into ``archive_path``; returns the archive size in bytes.

    Args:
        include_chunks: False leaves out the chunks of finished chapters (they
            can no longer be edited after a restore); the chunk cache of
            unfinished chapters is always packed so they still resume.
        book_dir: ``output_root`` is one book folder. Members are stored under
            its folder name and the manifest records its parent, so a fresh
            session restores into ``<out>/<Book>`` (not into ``<out>``).
    """
    root = os.path.abspath(output_root)
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Nothing to save: {root} does not exist.")
    archive_abs = os.path.abspath(archive_path)
    os.makedirs(os.path.dirname(archive_abs), exist_ok=True)
    tmp = archive_abs + ".part"
    skip_dirs = () if include_chunks else tuple(d + os.sep for d in _finished_chunk_dirs(root))
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        prefix = os.path.basename(root) if book_dir else ""
        manifest_root = os.path.dirname(root) if book_dir else root
        zf.writestr(MANIFEST_NAME, json.dumps({"output_root": manifest_root}))
        for dirpath, dirnames, filenames in os.walk(root):
            for fname in filenames:
                full = os.path.join(dirpath, fname)
                if full == archive_abs or full == tmp or _excluded(fname):
                    continue
                if os.path.islink(full) or full.startswith(skip_dirs):
                    continue
                zf.write(full, os.path.join(prefix, os.path.relpath(full, root)))
    os.replace(tmp, archive_abs)
    return os.path.getsize(archive_abs)


def read_manifest(archive_path: str) -> str:
    """Output root recorded by ``pack``, or "" for archives without a manifest."""
    with zipfile.ZipFile(archive_path) as zf:
        try:
            return str(json.loads(zf.read(MANIFEST_NAME)).get("output_root", ""))
        except (KeyError, ValueError, AttributeError):
            return ""


def validate_member_name(name: str) -> None:
    """Raise ValueError for names that could escape the destination (zip-slip)."""
    normalised = name.replace("\\", "/")
    parts = normalised.split("/")
    if (
        not normalised
        or normalised.startswith("/")
        or (len(normalised) > 1 and normalised[1] == ":")
        or ".." in parts
        or "\x00" in normalised
    ):
        raise ValueError(f"Unsafe path in archive: {name!r}")


def unpack(archive_path: str, output_root: str) -> dict[str, list[str]]:
    """Extract into ``output_root``; never overwrites a file that is newer.

    The whole archive is validated before anything is written. Returns
    ``{"restored": [...], "skipped_newer": [...]}`` (relative names).
    """
    root = os.path.abspath(output_root)
    restored: list[str] = []
    skipped: list[str] = []
    with zipfile.ZipFile(archive_path) as zf:
        infos = zf.infolist()
        for info in infos:
            validate_member_name(info.filename)
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ValueError(f"Symlink in archive refused: {info.filename!r}")
            target = os.path.abspath(os.path.join(root, info.filename))
            if os.path.commonpath([root, target]) != root:
                raise ValueError(f"Unsafe path in archive: {info.filename!r}")
        for info in infos:
            if info.is_dir() or info.filename == MANIFEST_NAME:
                continue
            target = os.path.join(root, info.filename)
            archived_time = datetime(*info.date_time).timestamp()
            if os.path.exists(target) and os.path.getmtime(target) > archived_time + 2:
                skipped.append(info.filename)
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as dst:
                dst.write(src.read())
            os.utime(target, (archived_time, archived_time))
            restored.append(info.filename)
    return {"restored": restored, "skipped_newer": skipped}


def summarize(output_root: str) -> list[str]:
    """One line per book: chapters done / pending, from generation_progress.json."""
    lines: list[str] = []
    for dirpath, dirnames, filenames in os.walk(output_root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        if PROGRESS_FILE_NAME not in filenames:
            continue
        path = os.path.join(dirpath, PROGRESS_FILE_NAME)
        try:
            with open(path, encoding="utf-8") as fh:
                chapters = json.load(fh).get("chapters", [])
        except (OSError, ValueError) as exc:
            lines.append(f"{path}: unreadable ({exc})")
            continue
        done = sum(1 for c in chapters if c.get("status") == "completed")
        lines.append(
            f"{os.path.relpath(dirpath, output_root)}: "
            f"{done} chapters done, {len(chapters) - done} pending"
        )
    return lines
