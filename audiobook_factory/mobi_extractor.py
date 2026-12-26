"""Kindle books: MOBI, AZW and AZW3."""
from __future__ import annotations

import os
import re
import shutil
import tempfile
from contextlib import contextmanager
from typing import Iterator

from audiobook_factory.book_matter import _SKIP_TOC_TITLE
from audiobook_factory.epub_sections import HtmlDoc, TocEntry, normalize_href
from audiobook_factory.chapter_plan import ExtractionError, _ALNUM_RE, _collapse_ws


_ROOT: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MOBI_MAX_BYTES: int = 512 * 1024 * 1024
_MOBI_INSTALL_HINT: str = (
    "Reading .mobi/.azw3 files needs the 'mobi' package: run `pip install mobi` "
    "(or convert the book to EPUB with Calibre)."
)
_MOBI_DRM_MESSAGE: str = (
    "This Kindle book is DRM-protected and cannot be read. Use a DRM-free copy "
    "(EPUB, or a MOBI/AZW3 you own without DRM)."
)
_FILEPOS_LINK = re.compile(
    r"<a\b[^>]*?\bhref\s*=\s*[\"'](?:[^\"'#]*)#([^\"']+)[\"'][^>]*>(.*?)</a>", re.I | re.S,
)
_TAG_RE = re.compile(r"<[^>]+>")
_HEADING_TAG = re.compile(r"<h([1-3])\b[^>]*>(.*?)</h\1\s*>", re.I | re.S)
_HTML_BODY = re.compile(r"<body\b[^>]*>(.*)</body\s*>", re.I | re.S)


def _mobi_precheck(path: str) -> None:
    """Rejects files that are not MOBI, are too large, or are DRM-protected."""
    import struct
    size = os.path.getsize(path)
    if size > _MOBI_MAX_BYTES:
        raise ExtractionError(f"MOBI file too large ({size} bytes, limit {_MOBI_MAX_BYTES}).")
    with open(path, "rb") as f:
        head = f.read(78)
        if len(head) < 78 or head[60:68] not in (b"BOOKMOBI", b"TEXtREAd"):
            raise ExtractionError(
                "Not a valid MOBI/AZW file (missing BOOKMOBI signature). "
                "If this is an EPUB with the wrong extension, rename it to .epub."
            )
        (count,) = struct.unpack(">H", head[76:78])
        if count < 1:
            raise ExtractionError("Not a valid MOBI/AZW file (no records).")
        table = f.read(8)
        if len(table) < 8:
            raise ExtractionError("Not a valid MOBI/AZW file (truncated record table).")
        (offset,) = struct.unpack(">L", table[:4])
        f.seek(offset)
        record0 = f.read(16)
    if len(record0) >= 14 and struct.unpack(">H", record0[12:14])[0] != 0:
        raise ExtractionError(_MOBI_DRM_MESSAGE)


@contextmanager
def _unpacked_mobi(path: str) -> Iterator[tuple[str, str]]:
    """Unpacks a MOBI/AZW3 with the pure-Python ``mobi`` package (KindleUnpack).

    Yields (kind, file): ("epub", …) for KF8 books, ("html", …) for classic
    MOBI and ("pdf", …) for print replicas. The temporary directory is
    removed when the block exits.
    """
    _mobi_precheck(path)
    try:
        from mobi.kindleunpack import unpackBook  # type: ignore
    except ImportError as exc:
        raise ExtractionError(_MOBI_INSTALL_HINT) from exc

    os.makedirs(os.path.join(_ROOT, "temp"), exist_ok=True)
    workdir = tempfile.mkdtemp(prefix="mobi_", dir=os.path.join(_ROOT, "temp"))
    try:
        try:
            unpackBook(path, workdir, epubver="A")
        except Exception as exc:
            message = str(exc)
            if "encrypt" in message.lower() or "drm" in message.lower():
                raise ExtractionError(_MOBI_DRM_MESSAGE) from exc
            raise ExtractionError(f"Could not unpack this MOBI/AZW file: {message or type(exc).__name__}") from exc
        base = os.path.splitext(os.path.basename(path))[0]
        candidates = (
            ("epub", os.path.join(workdir, "mobi8", base + ".epub")),
            ("html", os.path.join(workdir, "mobi7", "book.html")),
            ("pdf",  os.path.join(workdir, base + ".001.pdf")),
        )
        for kind, candidate in candidates:
            if os.path.exists(candidate):
                yield kind, candidate
                return
        raise ExtractionError("Could not unpack this MOBI/AZW file: no readable content found.")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def _decode_html(data: bytes) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def _opf_field(opf: str, name: str) -> str:
    import html as html_lib
    match = re.search(rf"<dc:{name}\b[^>]*>(.*?)</dc:{name}>", opf, re.I | re.S)
    return html_lib.unescape(_collapse_ws(_TAG_RE.sub("", match.group(1)))) if match else ""


def _mobi7_plan(html_path: str):
    """Plans the chapters of a classic (MOBI 6/7) book unpacked to one HTML file.

    Returns (ingestor, sections, title, author, language, cover_bytes).
    """
    import html as html_lib
    from audiobook_factory.extractor_engine import DocumentIngestor  # type: ignore

    folder = os.path.dirname(html_path)
    with open(html_path, "rb") as f:
        markup = _decode_html(f.read())
    body = _HTML_BODY.search(markup)
    body_html = body.group(1) if body else markup

    opf = ""
    opf_path = os.path.join(folder, "content.opf")
    if os.path.exists(opf_path):
        with open(opf_path, "rb") as f:
            opf = _decode_html(f.read())
    title, author, language = _opf_field(opf, "title"), _opf_field(opf, "creator"), _opf_field(opf, "language")

    entries: list[TocEntry] = []

    def _add(label: str, anchor: str, depth: int = 0) -> None:
        label = html_lib.unescape(_collapse_ws(_TAG_RE.sub("", label)))
        if not label or not anchor:
            return
        cls = "skip" if _SKIP_TOC_TITLE.match(label) else "chapter"
        entries.append(TocEntry(label, "book.html", cls, anchor=anchor, depth=depth))

    # 1. NCX written by KindleUnpack from the book's index records.
    ncx_path = os.path.join(folder, "toc.ncx")
    if os.path.exists(ncx_path):
        with open(ncx_path, "rb") as f:
            ncx = _decode_html(f.read())
        for point in re.finditer(
            r"<navLabel>\s*<text>(.*?)</text>\s*</navLabel>\s*<content\s+src\s*=\s*[\"']([^\"']+)[\"']",
            ncx, re.I | re.S,
        ):
            _add(point.group(1), normalize_href(point.group(2))[1])

    # 2. The inline contents page: the longest run of in-book links that have
    #    nothing but markup (or a page number) between them. Links scattered
    #    through prose — footnote markers, cross references — never qualify,
    #    so narrative text between two links is never mistaken for a listing.
    links = list(_FILEPOS_LINK.finditer(body_html))
    runs: list[list[re.Match]] = []
    for link in links:
        between = _TAG_RE.sub("", body_html[runs[-1][-1].end():link.start()]) if runs else ""
        if runs and link.start() - runs[-1][-1].end() < 600 and len("".join(between.split())) <= 12:
            runs[-1].append(link)
        else:
            runs.append([link])
    listing = max(runs, key=len) if runs else []
    worded = [link for link in listing if len(_ALNUM_RE.findall(_TAG_RE.sub("", link.group(2)))) >= 3]
    if len(listing) >= 3 and len(worded) >= 0.6 * len(listing):
        if len(entries) < 2:
            entries = []
            for link in listing:
                _add(link.group(2), html_lib.unescape(link.group(1)))
        # The listing itself must never be narrated.
        body_html = body_html[:listing[0].start()] + body_html[listing[-1].end():]

    # 3. Where the contents page starts (so its heading is not narrated either).
    guide_toc = re.search(
        r"<reference\b[^>]*\btype\s*=\s*[\"']toc[\"'][^>]*>", opf, re.I,
    )
    if guide_toc:
        target = re.search(r"href\s*=\s*[\"'][^\"'#]*#([^\"']+)[\"']", guide_toc.group(0), re.I)
        if target and not any(e.anchor == target.group(1) for e in entries):
            entries.append(TocEntry("Contents", "book.html", "skip", anchor=target.group(1)))

    cover: bytes | None = None
    images = os.path.join(folder, "Images")
    if os.path.isdir(images):
        names = sorted(os.listdir(images))
        chosen = next((n for n in names if "cover" in n.lower()), None)
        if chosen:
            with open(os.path.join(images, chosen), "rb") as f:
                cover = f.read()

    ingestor = DocumentIngestor()
    sections, _skipped = ingestor.plan_html_sections([HtmlDoc(name="book.html", html=body_html)], entries)
    return ingestor, sections, title, author, language, cover
