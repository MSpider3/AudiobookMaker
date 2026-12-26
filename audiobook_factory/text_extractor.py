"""
audiobook_factory/text_extractor.py
====================================
Public API for the text extraction pipeline.
Wraps DocumentIngestor, MLClassifier, TextNormalizer from the
production-tested extractor_engine module. The other formats live in
pdf_extractor, office_extractor, html_extractor and mobi_extractor; chapter
detection shared by all of them is in chapter_plan.

Public API
----------
scan(path, include_matter=False)  -> ScanResult     (fast, no OCR – for UI display)
extract(path, selections, ...)    -> (list[ExtractedChapter], cover_bytes | None)
read_text_file(path)              -> str
ExtractionError                   -> raised when a book cannot be read at all

``scan()`` and ``extract()`` are built on the same chapter plan, so the
chapters a user ticks in the UI are exactly the chapters that get extracted,
and unselected chapters are never converted.
"""
from __future__ import annotations

import importlib
import logging
import os
from pathlib import Path
from typing import Callable

from audiobook_factory.book_matter import MLClassifier
from audiobook_factory.epub_sections import select_sections
from audiobook_factory.text_normalizer import TextNormalizer
from audiobook_factory.chapter_plan import ExtractionError, ScannedChapter  # noqa: F401  (public names)
from audiobook_factory.chapter_plan import (
    ExtractedChapter, ScanResult, _Block, _assert_zip_safe, _chapters_from_items, _chapters_from_sections,
    _plan_sections, _scanned_from_sections,
)
from audiobook_factory.html_extractor import (
    _extract_html_book, _extract_txt, _scan_html_book, _txt_blocks, read_text_file,
)
from audiobook_factory.mobi_extractor import _mobi7_plan, _unpacked_mobi
from audiobook_factory.office_extractor import _docx_blocks, _odt_blocks
from audiobook_factory.pdf_extractor import (
    _PDF_MAX_PAGES, _SCANNED_PDF_MESSAGE, _extract_pdf_ranges, _import_fitz, _pdf_blocks, _pdf_is_textless,
    _pdf_sections,
)

logger = logging.getLogger(__name__)

_EXTENSION_TYPES: dict[str, str] = {
    ".epub": "epub",
    ".mobi": "mobi",
    ".azw":  "mobi",
    ".azw3": "mobi",
    ".prc":  "mobi",
    ".pdf":  "pdf",
    ".docx": "docx",
    ".odt":  "odt",
    ".txt":  "txt",
    ".html": "html",
    ".htm":  "html",
    ".md":   "markdown",
    ".markdown": "markdown",
}


def _detect_type(path: str) -> str:
    ext = Path(path).suffix.lower()
    detected = _EXTENSION_TYPES.get(ext, "")
    if detected:
        return detected

    # Content-based magic detection fallback if file lacks extension
    if os.path.exists(path) and os.path.isfile(path):
        try:
            with open(path, "rb") as f:
                head = f.read(2048)
            if head.startswith(b"%PDF"):
                return "pdf"
            if b"BOOKMOBI" in head or b"TEXtREAd" in head or b"TEXtREAG" in head:
                return "mobi"
        except Exception:
            pass

        import zipfile
        if zipfile.is_zipfile(path):
            try:
                with zipfile.ZipFile(path, "r") as z:
                    names = z.namelist()
                    if "META-INF/container.xml" in names or "mimetype" in names:
                        return "epub"
                    if "word/document.xml" in names:
                        return "docx"
                    if "content.xml" in names:
                        return "odt"
            except Exception:
                pass
    return "unknown"


def _epub_metadata(book) -> tuple[str, str, bytes | None]:
    """Extract title, author, cover from an ebooklib Book object."""
    import ebooklib
    title  = (book.get_metadata("DC", "title")  or [("Unknown Title",  {})])[0][0]
    author = (book.get_metadata("DC", "creator") or [("Unknown Author", {})])[0][0]
    cover_data = None

    # Strategy 1: Check standard item IDs
    for cover_id in ["cover", "cover-image", "cover.jpg", "cover.png", "cover.jpeg", "cover-img"]:
        try:
            cover = book.get_item_with_id(cover_id)
            if cover:
                cover_data = cover.get_content()
                if cover_data:
                    break
        except Exception:
            pass

    # Strategy 2: Check ITEM_IMAGE properties
    if not cover_data:
        for item in book.get_items_of_type(ebooklib.ITEM_IMAGE):
            # EpubImage items may lack get_properties(); guard with getattr
            props = getattr(item, "properties", None)
            if props is None and hasattr(item, "get_properties"):
                try:
                    props = item.get_properties()
                except (AttributeError, TypeError):
                    props = []
            if props and "cover-image" in props:
                cover_data = item.get_content()
                if cover_data:
                    break

    # Strategy 3: Check image filenames containing 'cover'
    if not cover_data:
        for item in book.get_items_of_type(ebooklib.ITEM_IMAGE):
            name = (getattr(item, "file_name", "") or getattr(item, "name", "") or "").lower()
            if "cover" in name:
                cover_data = item.get_content()
                if cover_data:
                    break

    # Strategy 4: Fallback to the first substantial image item
    if not cover_data:
        for item in book.get_items_of_type(ebooklib.ITEM_IMAGE):
            try:
                content = item.get_content()
                if content and len(content) > 1000:
                    cover_data = content
                    break
            except Exception:
                pass

    # Strategy 5: Raw zipfile extraction fallback if book has file_name
    if not cover_data:
        book_file_path = getattr(book, "file_name", None)
        if book_file_path and os.path.exists(book_file_path):
            cover_data = extract_epub_cover_fallback(book_file_path)

    return title, author, cover_data


def extract_epub_cover_fallback(epub_path: str) -> bytes | None:
    """Raw zipfile fallback to extract cover image from an EPUB file."""
    import zipfile
    try:
        with zipfile.ZipFile(epub_path, "r") as z:
            for name in z.namelist():
                lname = name.lower()
                if ("cover" in lname) and lname.endswith((".jpg", ".jpeg", ".png", ".webp")):
                    return z.read(name)
            images = [n for n in z.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
            if images:
                images.sort(key=lambda n: z.getinfo(n).file_size, reverse=True)
                return z.read(images[0])
    except Exception:
        pass
    return None


def scan(path: str, *, include_matter: bool = False, pdf_cleanup: bool = False) -> ScanResult:
    """Fast pre-scan: lists the chapters ``extract()`` would return.

    Never runs OCR or Docling — this must be snappy for the UI.

    Parameters
    ----------
    path : str
        Book file (.epub, .mobi/.azw3, .pdf, .docx, .odt, .txt, .html, .md).
    include_matter : bool
        Also list front/back matter (copyright, dedication, "also by", …) in
        reading order, each with ``probably_matter=True``. The UI should show
        those entries unticked.
    pdf_cleanup : bool
        PDF: detect chapters on cleaned text; pass the value given to
        ``extract`` so both find the same chapters.

    Returns
    -------
    ScanResult
        ``chapters`` matches ``extract(path)`` title for title. ``has_toc`` is
        True when a chapter structure was found; otherwise ``chapters`` holds
        the single "Full Book" entry.
    """
    ftype = _detect_type(path)

    if ftype == "epub":
        return _scan_epub(path, ftype, include_matter=include_matter)
    elif ftype == "mobi":
        return _scan_mobi(path, include_matter=include_matter, pdf_cleanup=pdf_cleanup)
    elif ftype == "pdf":
        return _scan_pdf(path, include_matter=include_matter, pdf_cleanup=pdf_cleanup)
    elif ftype == "docx":
        return _scan_flowed(path, ftype, include_matter=include_matter)
    elif ftype == "odt":
        return _scan_flowed(path, ftype, include_matter=include_matter)
    elif ftype == "txt":
        return _scan_txt(path, include_matter=include_matter)
    elif ftype in ("html", "markdown"):
        return _scan_html_book(path, ftype, include_matter=include_matter)
    return ScanResult(file_type=ftype, has_toc=False, page_count=0)


def _scan_epub(path: str, ftype: str, *, include_matter: bool = False) -> ScanResult:
    try:
        from ebooklib import epub
        from audiobook_factory.extractor_engine import DocumentIngestor  # type: ignore

        _assert_zip_safe(path)
        book = epub.read_epub(path)
        title, author, cover_data = _epub_metadata(book)
        sections, _skipped, _toc = DocumentIngestor().plan_epub(book)
        chapters = _scanned_from_sections(sections, include_matter)
        return ScanResult(
            file_type=ftype, has_toc=any(not s.probably_matter for s in sections),
            chapters=chapters, title=title, author=author, cover_data=cover_data,
        )
    except Exception as e:
        logger.warning("EPUB scan failed for %s: %s", path, e)
        return ScanResult(file_type=ftype, has_toc=False, warning=str(e))


def _scan_txt(path: str, *, include_matter: bool = False) -> ScanResult:
    try:
        sections, detected = _plan_sections(_txt_blocks(read_text_file(path)))
    except Exception as e:
        logger.warning("TXT scan failed for %s: %s", path, e)
        return ScanResult(file_type="txt", has_toc=False, warning=str(e))
    return ScanResult(
        file_type="txt", has_toc=detected,
        chapters=_scanned_from_sections(sections, include_matter),
    )


def _scan_pdf(path: str, *, include_matter: bool = False, pdf_cleanup: bool = False) -> ScanResult:
    result = ScanResult(file_type="pdf", has_toc=False, supports_page_ranges=True)
    doc = None
    try:
        doc = _import_fitz().open(path)
        result.page_count = doc.page_count
        meta = doc.metadata or {}
        result.title = (meta.get("title") or "").strip()
        result.author = (meta.get("author") or "").strip()
        blocks, _truncated = _pdf_blocks(doc, range(min(doc.page_count, _PDF_MAX_PAGES)), lambda _msg: None)
        if _pdf_is_textless(blocks, min(doc.page_count, _PDF_MAX_PAGES)):
            result.warning = _SCANNED_PDF_MESSAGE
            return result
        if pdf_cleanup:  # the same blocks extract() plans its chapters on
            from audiobook_factory.pdf_cleanup import clean_blocks
            blocks = clean_blocks(blocks)
        sections, detected = _pdf_sections(doc, blocks)
        result.has_toc = detected
        result.chapters = _scanned_from_sections(sections, include_matter)
    except Exception as e:
        logger.warning("PDF scan failed for %s: %s", path, e)
        result.warning = result.warning or str(e)
    finally:
        if doc is not None:
            doc.close()
    return result


def _scan_flowed(path: str, ftype: str, *, include_matter: bool = False) -> ScanResult:
    # DOCX and ODT have no fixed pages, so page_count stays 0 and page ranges are not offered.
    result = ScanResult(file_type=ftype, has_toc=False)
    try:
        _assert_zip_safe(path)
        blocks, result.title, result.author = _FLOWED[ftype][0](path)
        sections, result.has_toc = _plan_sections(blocks)
        result.chapters = _scanned_from_sections(sections, include_matter)
    except Exception as e:
        logger.warning("%s scan failed for %s: %s", ftype.upper(), path, e)
        result.warning = str(e)
    return result


def extract(
    path: str,
    selections: list[int] | list[str] | None = None,
    *,
    enable_ocr: bool = False,
    page_ranges: list[tuple[int, int]] | None = None,
    log_fn=None,
    language: str | None = None,
    footnotes: str = "skip",
    pdf_cleanup: bool = False,
) -> tuple[list[ExtractedChapter], bytes | None]:
    """Full extraction. Returns (chapters, cover_data).

    Parameters
    ----------
    path : str
        Book file (.epub, .mobi/.azw3, .pdf, .docx, .odt, .txt, .html, .md).
    selections : list[int] | list[str] | None
        Chapter titles (as listed by ``scan()``) or chapter numbers. ``None``
        extracts every chapter except flagged front/back matter; flagged
        entries are only extracted when selected explicitly. Unselected
        chapters are never converted.
    enable_ocr : bool
        Read text inside pictures (EPUB, KF8 MOBI, PDF) and scanned PDF pages
        with EasyOCR. Slow; a warning is logged when EasyOCR is missing.
    page_ranges : list[tuple[int, int]] | None
        PDF only: 1-based inclusive page ranges, one chapter per range. Takes
        precedence over ``selections``. Ignored for every other format.
    log_fn : callable | None
        Receives progress lines; defaults to ``print``.
    language : str | None
        Book language ("en", "fr", "zh-TW", …) for OCR. EPUB/MOBI fall back
        to the language in the book's metadata.
    footnotes : str
        EPUB/MOBI: ``"skip"`` leaves notes out, ``"inline"`` reads each right
        after the sentence that cites it, ``"end"`` reads a chapter's notes
        under a "Notes." line at its end.
    pdf_cleanup : bool
        PDF: drop page numbers and running headers, join hyphenated words and
        rejoin paragraphs broken across lines or pages.

    Returns
    -------
    tuple[list[ExtractedChapter], bytes | None]
        Chapters in reading order and the cover image when the format has one.

    Raises
    ------
    ExtractionError
        The book cannot be read: DRM-protected Kindle file, scanned PDF with
        no usable OCR, missing ``mobi`` package.
    """
    def log(msg):
        if log_fn:
            log_fn(msg)
        else:
            print(msg)

    ftype = _detect_type(path)

    if ftype == "epub":
        return _extract_epub(path, selections, enable_ocr=enable_ocr, log=log, language=language,
                             footnotes=footnotes)
    elif ftype == "mobi":
        return _extract_mobi(path, selections, enable_ocr=enable_ocr, log=log,
                             language=language, page_ranges=page_ranges, footnotes=footnotes,
                             pdf_cleanup=pdf_cleanup)
    elif ftype == "txt":
        return _extract_txt(path, log=log, selections=selections), None
    elif ftype in ("html", "markdown"):
        return _extract_html_book(path, ftype, selections, log=log, language=language), None
    else:
        return _extract_paged(path, ftype, page_ranges, log=log, selections=selections,
                              enable_ocr=enable_ocr, language=language, pdf_cleanup=pdf_cleanup), None


def _extract_epub(
    path: str,
    selections: list[int] | list[str] | None,
    *,
    enable_ocr: bool,
    log,
    language: str | None = None,
    footnotes: str = "skip",
) -> tuple[list[ExtractedChapter], bytes | None]:
    _assert_zip_safe(path)
    from ebooklib import epub
    from audiobook_factory.extractor_engine import OCR_UNAVAILABLE_WARNING, DocumentIngestor  # type: ignore

    # The archive is checked and opened exactly once; the same book object
    # serves chapter planning, conversion and the cover.
    book = epub.read_epub(path)

    # Selections can be:
    #   None        → every chapter that is not flagged front/back matter
    #   list[int]   → chapter numbers as reported by scan()
    #   list[str]   → chapter titles as reported by scan()
    # They are applied BEFORE conversion, so unselected chapters cost nothing.
    ingestor = DocumentIngestor()
    chapters, _skipped, _toc_entries = ingestor.ingest_epub(
        path, MLClassifier(), TextNormalizer(), enable_ocr=enable_ocr,
        selections=selections, book=book, language=language, footnotes=footnotes,
    )
    if ingestor.unread_pictures:
        log(OCR_UNAVAILABLE_WARNING)

    cover_data: bytes | None = None
    try:
        _, _, cover_data = _epub_metadata(book)
    except Exception as exc:
        logger.debug("Cover extraction failed for %s: %s", path, exc)

    return _chapters_from_items(chapters, log), cover_data


def _scan_mobi(path: str, *, include_matter: bool = False, pdf_cleanup: bool = False) -> ScanResult:
    try:
        with _unpacked_mobi(path) as (kind, unpacked):
            if kind == "epub":
                result = _scan_epub(unpacked, "mobi", include_matter=include_matter)
            elif kind == "pdf":
                result = _scan_pdf(unpacked, include_matter=include_matter, pdf_cleanup=pdf_cleanup)
                result.file_type = "mobi"
                result.supports_page_ranges = True
            else:
                _ingestor, sections, title, author, _lang, cover = _mobi7_plan(unpacked)
                result = ScanResult(
                    file_type="mobi", has_toc=any(not s.probably_matter for s in sections),
                    chapters=_scanned_from_sections(sections, include_matter),
                    title=title, author=author, cover_data=cover,
                )
            return result
    except Exception as e:
        logger.warning("MOBI scan failed for %s: %s", path, e)
        return ScanResult(file_type="mobi", has_toc=False, warning=str(e))


def _extract_mobi(
    path: str,
    selections: list[int] | list[str] | None,
    *,
    enable_ocr: bool,
    log,
    language: str | None = None,
    page_ranges: list[tuple[int, int]] | None = None,
    footnotes: str = "skip",
    pdf_cleanup: bool = False,
) -> tuple[list[ExtractedChapter], bytes | None]:
    with _unpacked_mobi(path) as (kind, unpacked):
        if kind == "epub":
            return _extract_epub(unpacked, selections, enable_ocr=enable_ocr, log=log, language=language,
                                 footnotes=footnotes)
        if kind == "pdf":
            return _extract_paged(unpacked, "pdf", page_ranges, log=log, selections=selections,
                                  enable_ocr=enable_ocr, language=language, pdf_cleanup=pdf_cleanup), None
        ingestor, sections, _title, _author, book_language, cover = _mobi7_plan(unpacked)
        # Images of a classic MOBI live on disk, not in an EPUB container, so
        # image OCR is not available on this path.
        items, _skipped = ingestor.convert_sections(
            select_sections(sections, selections), TextNormalizer(),
            ocr_book=None, language=language or book_language or None,
        )
        return _chapters_from_items(items, log), cover


def _extract_paged(
    path: str,
    ftype: str,
    page_ranges: list[tuple[int, int]] | None,
    *,
    log,
    selections: list[int] | list[str] | None = None,
    enable_ocr: bool = False,
    language: str | None = None,
    pdf_cleanup: bool = False,
) -> list[ExtractedChapter]:
    normalizer = TextNormalizer()

    if ftype == "pdf":
        # No DocumentIngestor here: this path never touches Docling.
        return _extract_pdf_ranges(path, page_ranges, None, normalizer, log,
                                   selections=selections, enable_ocr=enable_ocr, language=language,
                                   pdf_cleanup=pdf_cleanup)
    elif ftype == "docx":
        return _extract_flowed(path, ftype, normalizer, log, selections=selections)
    elif ftype == "odt":
        return _extract_flowed(path, ftype, normalizer, log, selections=selections)
    return []


# reader, module probed for availability, package name for the error message
_FLOWED: dict[str, tuple[Callable[[str], tuple[list[_Block], str, str]], str, str]] = {
    "docx": (_docx_blocks, "docx", "python-docx"),
    "odt":  (_odt_blocks, "odf.opendocument", "odfpy"),
}


def _extract_flowed(path, ftype, normalizer, log, *, selections=None):
    reader, probe, package = _FLOWED[ftype]
    try:
        _assert_zip_safe(path)
    except Exception as e:
        log(f"[ERROR] Rejected unsafe {ftype.upper()} archive: {e}")
        return []
    try:
        importlib.import_module(probe)
    except ImportError:
        log(f"[ERROR] {package} not installed.")
        return []
    blocks, _title, _author = reader(path)
    sections, _detected = _plan_sections(blocks)
    return _chapters_from_sections(sections, selections, normalizer, log)
