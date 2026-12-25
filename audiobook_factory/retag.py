"""
retag.py
========
Rewrites the cover or the tags of finished audio files without re-speaking or
re-encoding them. Every file is written next to itself and swapped in
atomically, so a failure or Ctrl+C leaves the original whole.

The command line prints through ``say(kind, message)``; kind is ``info``,
``ok``, ``warn`` or ``err``.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Iterable

from .book_metadata import extra_tags, looks_like_image
from .config import _VALID_OUTPUT_FORMATS, AudiobookConfig
from .filename_sanitizer import _sanitize_base_name, make_safe_filename
from .chapter_files import _COVER_FORMATS, _ensure_valid_cover_image, _get_cover_flags

Say = Callable[[str, str], None]

# mutagen edits the tags in place, so chapters, lyrics, pictures and audio are not rewritten.
_MUTAGEN_FORMATS: tuple[str, ...] = ("mp3", "m4a", "m4b", "mp4", "flac", "ogg")
# mutagen cannot write these; ffmpeg copies their streams into a new file.
_REMUX_FORMATS: tuple[str, ...] = ("wav", "webm", "mov")
_PNG_MAGIC: bytes = b"\x89PNG\r\n\x1a\n"


class RetagError(Exception):
    """A problem to report to the user in one message."""


def _extension(path: str) -> str:
    return os.path.splitext(path)[1].lstrip(".").lower()


def _audio_files(folder: str) -> list[str]:
    found = []
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if not name.startswith(".") and os.path.isfile(path) and _extension(name) in _VALID_OUTPUT_FORMATS:
            found.append(path)
    return found


def _check_ready(config: AudiobookConfig, purpose: str) -> None:
    if not os.path.isdir(config.output_dir):
        raise RetagError(f"Output directory does not exist: {config.output_dir}")
    if shutil.which("ffmpeg") is None:
        raise RetagError(f"ffmpeg was not found on PATH; it is needed to {purpose}.")


def _run_ffmpeg(command: list[str], out_path: str) -> None:
    result = subprocess.run(command, check=False, capture_output=True)
    if result.returncode != 0 or not os.path.isfile(out_path) or os.path.getsize(out_path) == 0:
        raise RuntimeError(result.stderr.decode("utf-8", errors="replace").strip()[-300:])


def _replace_each(paths: list[str], folder: str, write: Callable[[str, str, str], None],
                  done: str, failed: str, say: Say) -> int:
    """``write(source, new, work_dir)`` makes each new file, which then replaces its source."""
    count = 0
    work_dir = tempfile.mkdtemp(prefix=".abm_retag_", dir=folder)
    try:
        for path in paths:
            name = os.path.basename(path)
            new = os.path.join(work_dir, name)
            try:
                write(path, new, work_dir)
                os.replace(new, path)
            except OSError as exc:
                say("warn", f"  ⚠️  Failed {name}: {exc}")
            except Exception as exc:  # ffmpeg and mutagen errors: go on with the other files
                say("warn", f"  ⚠️  {failed} {name}: {exc}")
            else:
                say("ok", f"  ✓ {done}: {name}")
                count += 1
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    return count


# ── --embed-cover-only ───────────────────────────────────────────────────────

def embed_cover(config: AudiobookConfig, say: Say) -> int:
    """Embeds ``config.cover_image`` into the audio files in ``config.output_dir``.

    Audio is stream-copied; an existing embedded picture is replaced.

    Returns:
        0 when every file that can carry a cover got one, 1 otherwise.
    """
    if not config.cover_image or not os.path.isfile(config.cover_image):
        raise RetagError(
            "No cover image found. Pass --cover-image /path/to/cover.jpg "
            "(or put cover.jpg in the output directory)."
        )
    _check_ready(config, "embed the cover")

    candidates: list[str] = []
    for path in _audio_files(config.output_dir):
        if _extension(path) in _COVER_FORMATS:
            candidates.append(path)
        else:
            say("warn", f"  ⚠️  Skipped {os.path.basename(path)}: this format cannot carry a cover image.")
    if not candidates:
        raise RetagError(
            f"No audio files that can carry a cover ({', '.join(_COVER_FORMATS)}) in {config.output_dir}"
        )

    say("info", f"🎨 Embedding cover image ({config.cover_image}) into {len(candidates)} file(s) "
                f"in {config.output_dir}...")

    def _write(path: str, new: str, work_dir: str) -> None:
        cover = _ensure_valid_cover_image(config.cover_image, work_dir)
        _run_ffmpeg(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-i", cover, "-c:a", "copy",
                     *_get_cover_flags(_extension(path), True), new], new)

    embedded = _replace_each(candidates, config.output_dir, _write,
                             "Embedded cover into", "Could not embed cover into", say)
    if embedded == len(candidates):
        say("ok", f"🎉 Done! Embedded the cover image into {embedded} audio file(s).")
        return 0
    say("err", f"❌ Embedded the cover into {embedded} of {len(candidates)} audio file(s).")
    return 1


# ── --update-tags-only ───────────────────────────────────────────────────────

def _tag_values(config: AudiobookConfig) -> dict[str, str]:
    """The tags the pipeline writes; an empty value removes the tag."""
    values = {"artist": config.author, "album": config.book_title, "genre": "Audiobook",
              "composer": "", "series": "", "series-part": "", "date": "", "description": ""}
    values.update(extra_tags(config))
    return values


def _tag_id3(path: str, values: dict[str, str], cover: bytes, keep_cover: bool) -> None:
    from mutagen.id3 import APIC, ID3, TALB, TCOM, TCON, TDRC, TIT2, TPE1, TXXX, ID3NoHeaderError

    try:
        tags = ID3(path)
    except ID3NoHeaderError:
        tags = ID3()
    old_version = tags.version[1]
    frames = {"title": TIT2, "artist": TPE1, "album": TALB, "genre": TCON, "composer": TCOM, "date": TDRC}
    for key, value in values.items():
        frame = frames.get(key)
        tags.delall(frame.__name__ if frame else f"TXXX:{key}")
        if value:
            tags.add(frame(encoding=3, text=value) if frame else TXXX(encoding=3, desc=key, text=value))
    if cover and not (keep_cover and tags.getall("APIC")):
        tags.delall("APIC")
        mime = "image/png" if cover.startswith(_PNG_MAGIC) else "image/jpeg"
        tags.add(APIC(encoding=3, mime=mime, type=3, desc="Cover", data=cover))
    if old_version == 3:
        tags.update_to_v23()
    tags.save(path, v2_version=3 if old_version == 3 else 4)


def _tag_mp4(path: str, values: dict[str, str], cover: bytes, keep_cover: bool) -> None:
    from mutagen.mp4 import MP4, MP4Cover, MP4FreeForm

    atoms = {"title": "\xa9nam", "artist": "\xa9ART", "album": "\xa9alb", "genre": "\xa9gen",
             "composer": "\xa9wrt", "date": "\xa9day", "description": "desc"}
    mp4 = MP4(path)
    if mp4.tags is None:
        mp4.add_tags()
    for key, value in values.items():
        atom = atoms.get(key, f"----:com.apple.iTunes:{key}")
        mp4.tags.pop(atom, None)
        if value:
            mp4.tags[atom] = [value] if key in atoms else [MP4FreeForm(value.encode("utf-8"))]
    if cover and not (keep_cover and mp4.tags.get("covr")):
        kind = MP4Cover.FORMAT_PNG if cover.startswith(_PNG_MAGIC) else MP4Cover.FORMAT_JPEG
        mp4.tags["covr"] = [MP4Cover(cover, imageformat=kind)]
    mp4.save()


def _tag_vorbis(path: str, values: dict[str, str], cover: bytes, keep_cover: bool) -> None:
    import mutagen
    from mutagen.flac import FLAC, Picture

    audio = mutagen.File(path)
    if audio is None:
        raise RuntimeError("not a FLAC or Ogg file")
    if audio.tags is None:
        audio.add_tags()
    for key, value in values.items():
        if key in audio.tags:
            del audio.tags[key]
        if value:
            audio.tags[key] = [value]
    if cover and isinstance(audio, FLAC) and not (keep_cover and audio.pictures):
        picture = Picture()
        picture.type, picture.data = 3, cover
        picture.mime = "image/png" if cover.startswith(_PNG_MAGIC) else "image/jpeg"
        audio.clear_pictures()
        audio.add_picture(picture)
    audio.save()


def _write_tags(path: str, new: str, values: dict[str, str], cover: bytes, keep_cover: bool) -> None:
    fmt = _extension(path)
    if fmt in _REMUX_FORMATS:
        metadata = [a for k, v in values.items() for a in ("-metadata", f"{k}={v}")]
        _run_ffmpeg(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-map", "0", "-c", "copy",
                     "-map_metadata", "0", "-map_chapters", "0", *metadata, new], new)
        return
    shutil.copy2(path, new)
    tag = _tag_id3 if fmt == "mp3" else _tag_vorbis if fmt in ("flac", "ogg") else _tag_mp4
    tag(new, values, cover, keep_cover)


def _cover_bytes(config: AudiobookConfig, say: Say) -> bytes:
    """The cover as JPEG or PNG bytes; b"" when there is none to write."""
    if not config.cover_image or not os.path.isfile(config.cover_image):
        return b""
    with tempfile.TemporaryDirectory() as work_dir:
        path = _ensure_valid_cover_image(config.cover_image, work_dir)
        # mutagen stores any bytes, so a JSON must not get an arbitrary file embedded this way.
        if looks_like_image(path):
            with open(path, "rb") as fh:
                data = fh.read()
            if data.startswith((_PNG_MAGIC, b"\xff\xd8\xff")):
                return data
    say("warn", f"  ⚠️  Not a usable cover image, existing covers are kept: {config.cover_image}")
    return b""


def _book_files(config: AudiobookConfig, chapters: Iterable[tuple[int, str]],
                titles: Iterable[str]) -> tuple[list[str], list[str], list[str]]:
    """``(chapter files, combined books, other audio)`` of the output folder."""
    chapter_names = {
        make_safe_filename(title, num, config.output_dir, f".{fmt}")
        for num, title in chapters for fmt in _VALID_OUTPUT_FORMATS
    }
    book_stems = {_sanitize_base_name(t) + end for t in titles if t for end in ("", " (complete)")}
    singles: list[str] = []
    books: list[str] = []
    others: list[str] = []
    for path in _audio_files(config.output_dir):
        name = os.path.basename(path)
        if name in chapter_names:
            singles.append(path)
        elif os.path.splitext(name)[0] in book_stems:
            books.append(path)
        else:
            others.append(path)
    return singles, books, others


def update_tags(config: AudiobookConfig, chapters: Iterable[tuple[int, str]], old_titles: Iterable[str],
                keep_cover: bool, say: Say) -> int:
    """Writes this run's book tags and cover into the book's finished files.

    Chapter files keep their own title and track number.

    Args:
        config: The run's settings.
        chapters: ``(number, title)`` of the book's chapters, which name its files.
        old_titles: Book titles used before, which name an earlier combined file.
        keep_cover: Only add the cover to files that have none.
        say: Prints a message.

    Returns:
        0 when every file of the book was updated, 1 otherwise.
    """
    _check_ready(config, "update the tags")
    singles, books, others = _book_files(config, chapters, [config.book_title, *old_titles])
    for path in others:
        say("warn", f"  ⚠️  Left alone, not a file of this book: {os.path.basename(path)}")
    # Combined books last: they stay newer than chapter files, so the next run does not rebuild them.
    paths = []
    for path in singles + books:
        if _extension(path) in _MUTAGEN_FORMATS + _REMUX_FORMATS:
            paths.append(path)
        else:
            say("warn", f"  ⚠️  Skipped {os.path.basename(path)}: this format cannot carry tags.")
    if not paths:
        raise RetagError(f"No audio files of this book that can carry tags in {config.output_dir}")

    values = _tag_values(config)
    cover = _cover_bytes(config, say)
    say("info", f"🏷️  Updating tags of {len(paths)} file(s) in {config.output_dir}...")

    def _write(path: str, new: str, work_dir: str) -> None:
        extra = {"title": config.book_title} if path in books else {}
        _write_tags(path, new, {**values, **extra}, cover, keep_cover)

    updated = _replace_each(paths, config.output_dir, _write, "Updated", "Could not update", say)
    stem = _sanitize_base_name(config.book_title)
    for path in books:
        name, ext = os.path.splitext(os.path.basename(path))
        if name not in (stem, f"{stem} (complete)"):
            say("warn", f"  ℹ️  {name}{ext} keeps its old name; the next run looks for {stem}{ext}, "
                        "so rename it to avoid a rebuild.")
    if updated == len(paths):
        say("ok", f"🎉 Done! Updated {updated} audio file(s).")
        return 0
    say("err", f"❌ Updated {updated} of {len(paths)} audio file(s).")
    return 1
