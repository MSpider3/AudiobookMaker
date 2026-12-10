"""
audiobook_factory/book_metadata.py
==================================
Book tags beyond title and author: EPUB metadata pre-fill, the extra audio
tags, and the Audiobookshelf folder export.

Audiobookshelf reads these audio tags (advplyr/audiobookshelf,
server/utils/prober.js and server/scanner/AudioFileScanner.js):
composer = narrator, series / series-part, date = year, description.
Its ``metadata.json`` keys are in server/utils/abmetadataGenerator.js.
"""
from __future__ import annotations

import html
import json
import logging
import os
import re
import shutil
import xml.etree.ElementTree as ET
import zipfile
from typing import Callable

from audiobook_factory.filename_sanitizer import _sanitize_base_name

logger = logging.getLogger(__name__)

_NS: dict[str, str] = {
    "dc": "http://purl.org/dc/elements/1.1/",
    "opf": "http://www.idpf.org/2007/opf",
    "cnt": "urn:oasis:names:tc:opendocument:xmlns:container",
}
_NARRATOR_ROLE: str = "nrt"
_MP4_FORMATS: frozenset[str] = frozenset({"m4b", "m4a", "mp4", "mov"})
_MAX_OPF_BYTES: int = 5_000_000
# Audio tags (not metadata.json) are capped: a huge -metadata value bloats every file.
_MAX_TAG_CHARS: int = 4000


def _text(el: ET.Element | None) -> str:
    return " ".join("".join(el.itertext()).split()) if el is not None else ""


def _clean_index(raw: str) -> str:
    """'2.0' -> '2'; '1.5' stays."""
    raw = raw.strip()
    return raw[:-2] if re.fullmatch(r"\d+\.0+", raw) else raw


def _read_capped(zf: zipfile.ZipFile, name: str) -> bytes:
    """A member's bytes; zipfile never inflates past the declared size, so capping it bounds memory."""
    info = zf.getinfo(name)
    if info.file_size > _MAX_OPF_BYTES:
        raise ValueError(f"{name} declares {info.file_size} bytes (limit {_MAX_OPF_BYTES})")
    return zf.read(info)


def _publication_year(root: ET.Element) -> str:
    """Year of the ``opf:event="publication"`` date, else of the first usable dc:date.

    Years below 1000 are placeholders (calibre writes 0101-01-01 for "unknown").
    """
    dates = root.findall(".//dc:date", _NS)
    event = f"{{{_NS['opf']}}}event"
    published = [d for d in dates if (d.get(event) or "").strip().lower() == "publication"]
    for el in published + dates:
        match = re.match(r"\d{4}", _text(el))
        if match and int(match.group()) >= 1000:
            return match.group()
    return ""


def read_epub_metadata(path: str) -> dict[str, str]:
    """Reads narrator, series, series_index, year and description from an EPUB.

    Returns only the keys that are present; any problem gives ``{}``.
    Understands calibre ``<meta name>`` series, EPUB3 ``belongs-to-collection``
    with ``group-position``, ``dc:date``, ``dc:description`` and the ``nrt``
    role on ``dc:contributor``/``dc:creator`` (``opf:role`` or a refinement).
    """
    try:
        with zipfile.ZipFile(path) as zf:
            container = ET.fromstring(_read_capped(zf, "META-INF/container.xml"))
            rootfile = container.find(".//cnt:rootfile", _NS)
            if rootfile is None:
                return {}
            root = ET.fromstring(_read_capped(zf, rootfile.get("full-path", "")))
    except Exception as exc:  # corrupt, encrypted or oversized: the tags are only a pre-fill
        logger.debug("No EPUB metadata in %s: %s", path, exc)
        return {}

    out: dict[str, str] = {}
    metas = root.findall(".//opf:meta", _NS)
    refines: dict[str, dict[str, str]] = {}
    for m in metas:
        target = (m.get("refines") or "").lstrip("#")
        if target and m.get("property"):
            refines.setdefault(target, {})[m.get("property")] = _text(m)

    for m in metas:
        name = (m.get("name") or "").lower()
        if name == "calibre:series" and m.get("content"):
            out["series"] = m.get("content", "").strip()
        elif name == "calibre:series_index" and m.get("content"):
            out["series_index"] = _clean_index(m.get("content", ""))
        elif m.get("property") == "belongs-to-collection" and "series" not in out:
            ref = refines.get(m.get("id") or "", {})
            if ref.get("collection-type", "series") == "series":
                out["series"] = _text(m)
                if ref.get("group-position"):
                    out["series_index"] = _clean_index(ref["group-position"])

    out["year"] = _publication_year(root)
    desc = re.sub(r"<[^>]+>", " ", html.unescape(_text(root.find(".//dc:description", _NS))))
    if desc.strip():
        out["description"] = " ".join(html.unescape(desc).split())

    for tag in ("contributor", "creator"):
        for el in root.findall(f".//dc:{tag}", _NS):
            role = el.get(f"{{{_NS['opf']}}}role") or refines.get(el.get("id") or "", {}).get("role", "")
            if role.strip().lower() == _NARRATOR_ROLE and _text(el):
                out["narrator"] = _text(el)
                break
        if "narrator" in out:
            break
    return {k: v for k, v in out.items() if v}


def extra_tags(config) -> list[tuple[str, str]]:
    """Audio tags for narrator, series, year and description; empty ones are left out."""
    pairs = [
        ("composer", config.narrator),
        ("series", config.series),
        ("series-part", config.series_index if config.series else ""),
        ("date", config.year),
        ("description", config.description),
    ]
    return [(k, " ".join(str(v).split())[:_MAX_TAG_CHARS]) for k, v in pairs if str(v or "").strip()]


def tag_mp4_series(config, path: str, fmt: str) -> None:
    """Adds series / series-part to an mp4-family file as iTunes freeform atoms.

    ffmpeg's mp4 muxer drops unknown keys such as 'series'; its
    ``-movflags use_metadata_tags`` keeps them but swaps the whole iTunes tag
    list (title, artist, cover art) for mdta keys most players ignore.
    ffprobe, and so Audiobookshelf, reads a freeform atom under its name.
    """
    if fmt not in _MP4_FORMATS or not config.series.strip():
        return
    from mutagen.mp4 import MP4, MP4FreeForm

    mp4 = MP4(path)
    for key, value in extra_tags(config):
        if key in ("series", "series-part"):
            mp4[f"----:com.apple.iTunes:{key}"] = [MP4FreeForm(value.encode("utf-8"))]
    mp4.save()


def _series_label(config) -> str:
    name = " ".join(config.series.split())
    index = config.series_index.strip()
    return f"{name} #{index}" if name and index else name


def _place(src: str, dst: str) -> None:
    """Hard-links ``src`` to ``dst``, or copies when linking is impossible."""
    if os.path.exists(dst) and os.path.samefile(src, dst):
        return  # already linked, or the library folder is the output folder: removing would delete the book
    if os.path.lexists(dst):
        os.remove(dst)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


_IMAGE_MAGIC: tuple[bytes, ...] = (b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n", b"GIF87a", b"GIF89a")


def looks_like_image(path: str) -> bool:
    """True for JPEG, PNG, GIF and WebP files, judged by their first bytes."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(12)
    except OSError:
        return False
    return head.startswith(_IMAGE_MAGIC) or (head[:4] == b"RIFF" and head[8:12] == b"WEBP")


def export_to_audiobookshelf(config, files: list[str], log: Callable[[str], None] = logger.info) -> str:
    """Lays the finished book out as <library>/<Author>/<Series>/<Title>/.

    Writes the audio files, the cover and an Audiobookshelf ``metadata.json``.
    The originals stay where they are. A failure is logged, never raised.

    Returns:
        The book folder, or "" when the export is off or failed.
    """
    library = (config.abs_library_dir or "").strip()
    if not library:
        return ""
    try:
        parts = [_sanitize_base_name(config.author or "Unknown Author")]
        if config.series.strip():
            parts.append(_sanitize_base_name(config.series))
        parts.append(_sanitize_base_name(config.book_title))
        book_dir = os.path.join(os.path.abspath(os.path.expanduser(library)), *parts)
        os.makedirs(book_dir, exist_ok=True)
        for src in files:
            _place(src, os.path.join(book_dir, os.path.basename(src)))
        cover = config.cover_image
        if cover and os.path.isfile(cover) and looks_like_image(cover):
            ext = os.path.splitext(cover)[1].lower() or ".jpg"
            shutil.copyfile(cover, os.path.join(book_dir, "cover" + ext))
        meta = {
            "title": config.book_title,
            "authors": [config.author] if config.author else [],
            "narrators": [config.narrator] if config.narrator.strip() else [],
            "series": [_series_label(config)] if config.series.strip() else [],
            "publishedYear": config.year.strip(),
            "description": config.description.strip(),
            "language": config.language,
        }
        meta = {k: v for k, v in meta.items() if v}
        with open(os.path.join(book_dir, "metadata.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, ensure_ascii=False, indent=2)
        log(f"[Pipeline] 📚 Audiobookshelf export: {book_dir}")
        return book_dir
    except Exception as exc:  # the book is done; the export must not undo that
        log(f"[Pipeline] ⚠ Audiobookshelf export failed: {exc}")
        return ""
