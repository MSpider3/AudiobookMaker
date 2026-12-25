"""PDF text by position on the page, with headers removed, columns kept and pictures read by OCR."""
from __future__ import annotations

import logging
import re
import sys
from collections import Counter
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable

from audiobook_factory.chapter_plan import (
    BOLD, ITALIC, ExtractedChapter, ExtractionError, _ALNUM_RE, _Block, _Section, _chapters_from_sections,
    _collapse_ws, _emphasis_html, _join_blocks, _section_cues, _keyword_heading, _plan_sections, _word_count,
)

logger = logging.getLogger(__name__)

_PDF_MAX_RANGES: int = 64
_PDF_MAX_PAGES: int = 5_000
_PDF_MAX_EXTRACT_CHARS: int = 20_000_000
_PDF_MARGIN_BAND: float = 0.12          # top/bottom share of a page where headers/footers live
_PDF_HEADING_RATIO: float = 1.15        # type this much larger than body text is a heading
_PDF_DROPCAP_RATIO: float = 1.5
_PDF_PICTURE_MIN_SIDE: float = 24.0     # points; thinner pictures are rules and scene-break ornaments
_PDF_PICTURE_GAP: float = 1.0           # strips of one picture may miss each other by rounding
_PDF_MAX_PAGE_PICTURES: int = 2_000     # untrusted PDFs: bounds the merging work
_PDF_OCR_DPI: int = 200
_PDF_OCR_MAX_SIDE: int = 4_000          # pixels; bounds the memory one huge page can ask for
_PDF_INDENT_MAX: float = 40.0           # lines whose left edges differ by less share a column
Box = tuple[float, float, float, float]
_SCANNED_PDF_MESSAGE: str = (
    "This PDF has no text layer (it looks like a scan), so there is nothing to narrate. "
    "Run it through OCR first (e.g. `ocrmypdf in.pdf out.pdf`), or enable OCR with EasyOCR installed."
)
_PAGE_NUMBER_LINE = re.compile(
    r"^\W*(?:(?:page|p\.|pg\.?)\s*)?(?:\d{1,4}|[ivxlc]{1,7})(?:\s*(?:of|/)\s*\d{1,4})?\W*$", re.I,
)
_EDGE_NUMBER = re.compile(r"^(?:(\d{1,4})\s*[|·•–—-]?\s+)?(.*?)(?:\s+[|·•–—-]?\s*(\d{1,4}))?$")
_FOOTNOTE_START = re.compile(r"^(?:\d{1,3}|[*†‡§]+)[.)]?\s*\S")
_NOTE_MARK = re.compile(r"^\s*(?:\d{1,3}|[*†‡§]+)\s*$")
_PARA_END = re.compile(r"(?:[.!?\u2026:;][\"'\u201d\u2019)\]]*|[\u2014\u2013-][\"'\u201d\u2019])$")
_LOWER_START = re.compile(r"^[\"'“‘(]?[a-zß-ÿ]")
_HYPHEN_END = re.compile(r"[a-zß-ÿ]-$")


@dataclass
class _PdfLine:
    text:  str
    x0:    float
    y0:    float
    x1:    float
    y1:    float
    size:  float
    block: int
    mask:  str = ""     # one ITALIC|BOLD digit per character; on a paragraph's first line, the whole paragraph's

    def __post_init__(self) -> None:
        self.mask = self.mask or "0" * len(self.text)


def _join_masks(first: str, glue: str, second: str) -> str:
    """Masks of two joined pieces; a space between them is emphasized only when both sides are."""
    between = str(int(first[-1:] or 0) & int(second[:1] or 0))
    return first + between * len(glue) + second


@dataclass
class _PdfPage:
    index:  int
    height: float
    lines:  list[_PdfLine] | None      # None when only plain text is available
    plain:  str = ""
    width:  float = 0.0

    def char_count(self) -> int:
        if self.lines is None:
            return len(self.plain)
        return sum(len(line.text) for line in self.lines)


def _import_fitz():
    """PyMuPDF under whichever name is available (``pymupdf``, or legacy ``fitz``)."""
    if "fitz" in sys.modules:
        return sys.modules["fitz"]          # already loaded under the legacy name
    try:
        import pymupdf  # type: ignore
        return pymupdf
    except ImportError:
        import fitz  # type: ignore
        return fitz


def _pdf_text_flags() -> int:
    fitz = _import_fitz()
    # No ligatures (so "ﬁ" comes out as "fi"), no images, hyphens at line ends removed.
    return (
        getattr(fitz, "TEXT_PRESERVE_WHITESPACE", 2)
        | getattr(fitz, "TEXT_MEDIABOX_CLIP", 64)
        | getattr(fitz, "TEXT_DEHYPHENATE", 16)
    )


def _pdf_load_page(doc, index: int, flags: int) -> _PdfPage:
    """Reads one page as positioned lines (falls back to plain text)."""
    page = doc[index]
    data = page.get_text("dict", flags=flags)
    if not isinstance(data, dict):
        # A text-only backend: positions are unknown, keep the text as it is.
        return _PdfPage(index, 0.0, None, str(data or ""))
    height = float(data.get("height") or 0.0) or 1.0
    lines: list[_PdfLine] = []
    for block_no, block in enumerate(data.get("blocks", [])):
        if block.get("type", 0) != 0:
            continue
        previous: _PdfLine | None = None
        for line in block.get("lines", []):
            direction = line.get("dir") or (1.0, 0.0)
            if abs(direction[1]) > 0.5:
                continue                      # vertical watermark / margin text
            spans = line.get("spans", [])
            if not spans:
                continue
            main_size = max(spans, key=lambda s: len(s.get("text", "").strip()))["size"]
            parts, flags = [], []
            for span in spans:
                text = span.get("text", "")
                superscript = (span.get("flags", 0) & 1) or span["size"] <= 0.8 * main_size
                if superscript and _NOTE_MARK.match(text) and len(spans) > 1:
                    continue                  # footnote marker
                parts.append(text)
                style = span.get("flags", 0)
                flags.append(str((ITALIC if style & 2 else 0) | (BOLD if style & 16 else 0)) * len(text))
            text = "".join(parts)
            if not text.strip():
                continue
            x0, y0, x1, y1 = line["bbox"]
            start = len(text) - len(text.lstrip())
            mask = "".join(flags)[start:start + len(text.strip())]
            current = _PdfLine(text.strip(), x0, y0, x1, y1, float(main_size), block_no, mask)
            if previous is not None and current.x0 >= previous.x1 - 1.0:
                overlap = min(previous.y1, current.y1) - max(previous.y0, current.y0)
                if overlap > 0.5 * min(previous.y1 - previous.y0, current.y1 - current.y0):
                    if _NOTE_MARK.match(current.text) and current.size <= 0.8 * previous.size:
                        continue              # raised footnote marker after a word
                    # Same baseline, split only by a font change: one line.
                    glue = "" if current.x0 - previous.x1 < 0.15 * current.size else " "
                    previous.text = f"{previous.text}{glue}{current.text}"
                    previous.mask = _join_masks(previous.mask, glue, current.mask)
                    previous.x1, previous.y0, previous.y1 = current.x1, min(previous.y0, y0), max(previous.y1, y1)
                    continue
            lines.append(current)
            previous = current
    return _PdfPage(index, height, lines, width=float(data.get("width") or 0.0))


def _running_key(text: str) -> str:
    return _collapse_ws(text).casefold()


def _repeat_threshold(page_count: int) -> int:
    """On how many pages something must appear to count as page furniture."""
    return 3 if page_count > 5 else 2


def _strip_running_lines(pages: list[_PdfPage], body_size: float, context: list[_PdfPage] | None = None) -> None:
    """Deletes running headers, footers and page numbers BY POSITION.

    Only lines inside the top/bottom margin band are considered. A line goes
    when it is nothing but a page number, or when the same text (optionally
    with a page number at either edge) sits in that band on several pages.
    Body text, dialogue and headings outside the bands are never touched.
    """
    sample = [p for p in pages + (context or []) if p.lines is not None]
    needed = _repeat_threshold(len(sample))

    def _band(page: _PdfPage, line: _PdfLine) -> str:
        if line.y1 <= page.height * _PDF_MARGIN_BAND:
            return "top"
        if line.y0 >= page.height * (1.0 - _PDF_MARGIN_BAND):
            return "bottom"
        return ""

    exact: dict[tuple[str, str], set[int]] = {}
    edged: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for page in sample:
        for line in page.lines or []:
            band = _band(page, line)
            if not band or line.size > 1.1 * body_size:
                continue
            key = _running_key(line.text)
            exact.setdefault((band, key), set()).add(page.index)
            match = _EDGE_NUMBER.match(_collapse_ws(line.text))
            if match and (match.group(1) or match.group(3)) and _ALNUM_RE.search(match.group(2) or ""):
                number = int(match.group(1) or match.group(3))
                edged.setdefault((band, match.group(2).casefold()), []).append((page.index, number))

    def _counts_like_pages(occurrences: list[tuple[int, int]]) -> bool:
        pages_seen = {p for p, _ in occurrences}
        if len(pages_seen) < needed:
            return False
        ordered = sorted(occurrences)
        steps = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(ordered, ordered[1:]) if b[0] != a[0]]
        return bool(steps) and sum(1 for dp, dn in steps if dp == dn) >= 0.8 * len(steps)

    for page in pages:
        if page.lines is None:
            continue
        kept = []
        for line in page.lines:
            band = _band(page, line)
            if band:
                if _PAGE_NUMBER_LINE.match(line.text):
                    continue
                if line.size <= 1.1 * body_size:
                    if len(exact.get((band, _running_key(line.text)), ())) >= needed:
                        continue
                    match = _EDGE_NUMBER.match(_collapse_ws(line.text))
                    if match and (match.group(1) or match.group(3)) and not _keyword_heading(line.text) \
                            and _counts_like_pages(edged.get((band, (match.group(2) or "").casefold()), [])):
                        continue
            kept.append(line)
        # Footnotes: small type at the foot of the page that opens with a marker.
        tail = len(kept)
        while tail > 0 and kept[tail - 1].size < 0.92 * body_size and kept[tail - 1].y0 > page.height * 0.5:
            tail -= 1
        if tail < len(kept) and _FOOTNOTE_START.match(kept[tail].text):
            kept = kept[:tail]
        page.lines = kept


def _pdf_body_size(pages: list[_PdfPage]) -> float:
    weights: Counter[float] = Counter()
    for page in pages:
        for line in page.lines or []:
            weights[round(line.size * 2) / 2] += len(line.text)
    return weights.most_common(1)[0][0] if weights else 12.0


def _pdf_page_blocks(page: _PdfPage, body_size: float) -> list[tuple[str, float, _PdfLine | None]]:
    """Paragraphs of one page as (text, font size, first line)."""
    if page.lines is None:
        return [(page.plain, body_size, None)] if page.plain.strip() else []
    paragraphs: list[tuple[str, float, _PdfLine | None]] = []
    current: list[_PdfLine] = []
    drop_cap = ""

    by_block: dict[int, list[_PdfLine]] = {}
    for line in page.lines:
        by_block.setdefault(line.block, []).append(line)
    left = {b: min(ln.x0 for ln in lines) for b, lines in by_block.items()}
    right = {b: max(ln.x1 for ln in lines) for b, lines in by_block.items()}

    def _flush() -> None:
        if not current:
            return
        text, mask = current[0].text, current[0].mask
        for line in current[1:]:
            if text.endswith("\u00ad") or (_HYPHEN_END.search(text) and _LOWER_START.match(line.text)):
                text, mask = text[:-1] + line.text, mask[:-1] + line.mask     # "extraordi-" + "narily"
            else:
                text, mask = f"{text} {line.text}", _join_masks(mask, " ", line.mask)
        current[0].mask = mask
        size = max(current, key=lambda ln: len(ln.text)).size
        paragraphs.append((text, size, current[0]))
        current.clear()

    for line in page.lines:
        stripped = line.text.strip()
        if len(stripped) == 1 and stripped.isupper() and line.size >= _PDF_DROPCAP_RATIO * body_size:
            _flush()
            drop_cap = stripped              # joins the word that follows it
            continue
        if drop_cap:
            line.text, line.mask = drop_cap + line.text, "0" * len(drop_cap) + line.mask
            drop_cap = ""
        if current:
            previous = current[-1]
            width = max(1.0, right[line.block] - left[line.block])
            indent = line.x0 - left[line.block]
            # A first-line indent (relative to the line above) or a short line
            # that ends a sentence marks a paragraph boundary inside a block.
            new_paragraph = (
                line.block != previous.block
                or abs(line.size - previous.size) > 0.5
                or (len(by_block[line.block]) >= 3 and indent <= 0.25 * width
                    and indent - (previous.x0 - left[line.block]) >= 0.8 * line.size)
                or (previous.x1 < right[previous.block] - 0.25 * width and _PARA_END.search(previous.text))
                # Two indented first lines in a row: one-line paragraphs (dialogue).
                or (len(current) == 1 and 0.8 * line.size <= indent <= 0.25 * width
                    and abs(indent - (previous.x0 - left[line.block])) < 1.0
                    and _PARA_END.search(previous.text))
            )
            if new_paragraph:
                _flush()
        current.append(line)
    _flush()
    if drop_cap:
        paragraphs.append((drop_cap, body_size, None))
    return paragraphs


def _merge_pictures(images: list[dict]) -> list[Box]:
    """Joins the boxes of pictures that touch (some producers cut one into strips)."""
    groups: list[Box] = []
    gap = _PDF_PICTURE_GAP
    for image in images[:_PDF_MAX_PAGE_PICTURES]:
        box = tuple(image["bbox"])
        while True:
            hit = next((g for g in groups if g[0] <= box[2] + gap and box[0] <= g[2] + gap
                        and g[1] <= box[3] + gap and box[1] <= g[3] + gap), None)
            if hit is None:
                break
            groups.remove(hit)
            box = (min(box[0], hit[0]), min(box[1], hit[1]), max(box[2], hit[2]), max(box[3], hit[3]))
        groups.append(box)
    return groups


def _has_text_on(page: _PdfPage, box: Box) -> bool:
    """True when real text lines lie on the picture (text layer of a scan, background)."""
    return any(
        box[0] <= (line.x0 + line.x1) / 2 <= box[2] and box[1] <= (line.y0 + line.y1) / 2 <= box[3]
        and any(sum(c.isalpha() for c in word) >= 2 for word in line.text.split())
        for line in page.lines or []
    )


def _pdf_pictures(
    doc, pages: list[_PdfPage], context: list[_PdfPage], log,
) -> dict[int, list[tuple[Box, Any, bool]]]:
    """Pictures worth reading, per page: (box in text coordinates, area to render, is a scan)."""
    fitz = _import_fitz()
    sample = [p for p in pages + context if p.lines is not None]
    found: dict[int, list[dict]] = {}
    for page in sample:
        try:
            found[page.index] = doc[page.index].get_image_info(hashes=True)
        except Exception as exc:
            log(f"[WARN] Could not look for pictures on page {page.index + 1}: {exc}")
    # A picture shown again and again is a logo or a background. Dropped before
    # merging, or a background would swallow every illustration lying on it.
    seen = Counter(d for images in found.values() for d in {image.get("digest") for image in images})
    needed = _repeat_threshold(len(sample))
    result: dict[int, list[tuple[Box, Any, bool]]] = {}
    for page in pages:
        source = doc[page.index]
        for box in _merge_pictures([i for i in found.get(page.index, []) if seen[i.get("digest")] < needed]):
            shown = (fitz.Rect(box) * source.rotation_matrix) & source.rect
            if min(shown.width, shown.height) < _PDF_PICTURE_MIN_SIDE:
                continue
            placed = tuple(shown * source.derotation_matrix)
            scanned = not page.lines        # nothing but pictures, once headers are gone
            # A header or page number must not be read back, so only a truly bare page is read whole.
            if scanned and not source.get_text().strip():
                result[page.index] = [(placed, source.rect, True)]
                break
            if not _has_text_on(page, placed):
                result.setdefault(page.index, []).append((placed, shown, scanned))
    return result


def _pixmap_array(pix) -> Any:
    """An RGB (or gray made RGB) numpy array of a pixmap, as EasyOCR wants it."""
    import numpy as np
    image = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 1:
        image = np.repeat(image, 3, axis=2)
    return image[:, :, :3]


def _read_paragraphs(reader: Any, image: Any) -> list[str]:
    """A scanned page as EasyOCR's paragraphs, which keep columns apart."""
    pieces = reader.readtext(image, detail=0, paragraph=True)
    return [str(piece).strip() for piece in pieces if str(piece).strip()]


def _pdf_picture_texts(
    doc, pages: list[_PdfPage], context: list[_PdfPage], budget: list[int], log,
    *, language: str | None, on_unread: Callable[[], None],
) -> dict[int, list[tuple[Box, str]]]:
    """Reads the pictures of a selection that has text: {page: [(box, text)]}."""
    from audiobook_factory.extractor_engine import DocumentIngestor  # type: ignore

    if _pdf_is_textless([line for p in pages for line in p.lines or []], len(pages)):
        return {}                   # a scan: _pdf_ocr_blocks reads it
    pictures = _pdf_pictures(doc, pages, context, log)
    if not pictures:
        return {}
    reader = DocumentIngestor.get_ocr_reader(language)
    if reader is None:
        on_unread()
        return {}
    texts: dict[int, list[tuple[Box, str]]] = {}
    for index, found in pictures.items():
        for box, area, scanned in found:
            if budget[0] <= 0:
                log("[WARN] Extracted-text limit reached — remaining pictures not read.")
                return texts
            try:
                dpi = min(_PDF_OCR_DPI, int(_PDF_OCR_MAX_SIDE * 72 / max(area.width, area.height)))
                pix = doc[index].get_pixmap(clip=area, dpi=dpi, alpha=False)
                image = _pixmap_array(pix)
                text = DocumentIngestor.read_picture_text(reader, image)
                # Paragraph mode gives no confidence, so a scan needs a sure word first (art plates).
                pieces = (_read_paragraphs(reader, image) if scanned else [text]) if text else []
            except Exception as exc:
                logger.warning("OCR failed on a picture on page %d: %s", index + 1, exc)
                log(f"[WARN] Could not read a picture on page {index + 1}: {exc}")
                continue
            for piece in pieces:
                budget[0] -= len(piece)
                texts.setdefault(index, []).append((box, piece))
        log(f"  OCR pictures on page {index + 1}")
    return texts


def _picture_position(paragraphs: list, lines: list[_PdfLine], box: Box, page_width: float) -> int:
    """Index of the first paragraph that is read after the picture."""
    x0, y0, x1, y1 = box

    def _same_column(first: _PdfLine) -> bool:
        peers = [ln for ln in lines if abs(ln.x0 - first.x0) <= _PDF_INDENT_MAX]
        return 2 * sum(ln.x0 < x1 and ln.x1 > x0 for ln in peers) > len(peers)

    firsts = [first for _text, _size, first in paragraphs]
    same = [first is not None and _same_column(first) for first in firsts]
    columned = any(same)            # False for a picture in the margin: go by height only
    for position, first in enumerate(firsts):
        if first is None:
            continue
        if same[position] or not columned:
            if first.y0 + first.y1 > y0 + y1:
                return position
        # shortcut: assumes at most two columns; a third one needs real column detection.
        elif first.x0 >= max((x0 + x1) / 2, page_width / 2):    # a centred title starts left of the middle
            return position         # a column to the right comes later
    return len(paragraphs)


def _pdf_blocks(
    doc,
    page_indices,
    log: Callable[[str], None],
    *,
    budget: list[int] | None = None,
    context_indices=(),
    read_pictures: Callable[..., dict[int, list[tuple[Box, str]]]] | None = None,
) -> tuple[list[_Block], bool]:
    """Reads pages into paragraphs with headers/footers removed.

    Parameters
    ----------
    doc : fitz.Document
        Open PDF.
    page_indices : iterable of int
        0-based pages to read, in order.
    log : callable
        Receives warnings.
    budget : list[int] | None
        One-element list with the characters that may still be extracted; it
        is decremented in place (``_PDF_MAX_EXTRACT_CHARS`` across all ranges).
    context_indices : iterable of int
        Extra pages used only to recognise running headers in short ranges.
    read_pictures : callable | None
        ``(doc, pages, context, budget, log)`` -> text of pictures per page;
        each becomes a paragraph of its own where the picture sits.

    Returns
    -------
    tuple[list[_Block], bool]
        Paragraphs (heading levels set from the type size) and whether the
        character budget cut the extraction short.
    """
    flags = _pdf_text_flags()
    budget = budget if budget is not None else [_PDF_MAX_EXTRACT_CHARS]
    pages: list[_PdfPage] = []
    truncated = False
    for index in page_indices:
        page = _pdf_load_page(doc, index, flags)
        budget[0] -= page.char_count()
        pages.append(page)
        if budget[0] <= 0:
            truncated = True
            log("[WARN] Extracted-text limit reached — truncating extraction.")
            break
    context = [_pdf_load_page(doc, index, flags) for index in context_indices]

    body_size = _pdf_body_size(pages)
    _strip_running_lines(pages, body_size, context)
    # After the stripping, so picture text is never taken for a running header.
    pictures = read_pictures(doc, pages, context, budget, log) if read_pictures else {}

    blocks: list[_Block] = []
    sizes: list[float] = []
    masks: list[str] = []
    last = -1                       # newest block that is not picture text
    for page in pages:
        paragraphs = _pdf_page_blocks(page, body_size)
        before: dict[int, list[tuple[Box, str]]] = {}
        for box, text in sorted(pictures.get(page.index, []), key=lambda p: (p[0][1], p[0][0])):
            position = _picture_position(paragraphs, page.lines or [], box, page.width)
            before.setdefault(position, []).append((box, text))

        def _add_pictures(position: int) -> None:
            first = paragraphs[position][2] if position < len(paragraphs) else None
            # Before a right column: what lies left of it (the left column) is read first.
            for _box, text in sorted(before.get(position, []),
                                     key=lambda p: first is None or p[0][2] > first.x0):
                blocks.append(_Block(text, page=page.index, picture=True))
                sizes.append(body_size)         # never large enough to be a heading
                masks.append("")

        for position, (text, size, first) in enumerate(paragraphs):
            mask = first.mask if first else "0" * len(text)
            if position == 0 and last >= 0 and blocks[last].page != page.index:
                # A paragraph that runs over the page break is one paragraph.
                previous = blocks[last].text
                same_type = abs(sizes[last] - size) <= 0.5 and abs(size - body_size) <= 0.5
                if same_type and not _PARA_END.search(previous) and _LOWER_START.match(text):
                    joined = previous[:-1] + text if _HYPHEN_END.search(previous) else f"{previous} {text}"
                    blocks[last].text = joined
                    masks[last] = (masks[last][:-1] + mask if _HYPHEN_END.search(previous)
                                   else _join_masks(masks[last], " ", mask))
                    _add_pictures(position)     # after the sentence, not inside it
                    continue
            _add_pictures(position)
            last = len(blocks)
            blocks.append(_Block(text, page=page.index))
            sizes.append(size)
            masks.append(mask)
        _add_pictures(len(paragraphs))

    # Type clearly larger than the body marks a heading; rank the sizes into levels.
    heading_sizes = sorted({
        round(size * 2) / 2 for block, size in zip(blocks, sizes)
        if size >= _PDF_HEADING_RATIO * body_size and len(block.text) <= 120
        and _word_count(block.text) <= 14 and len(_ALNUM_RE.findall(block.text)) >= 2
    }, reverse=True)
    rank = {size: min(level, 4) for level, size in enumerate(heading_sizes, start=1)}
    for block, size in zip(blocks, sizes):
        key = round(size * 2) / 2
        if key in rank and len(block.text) <= 120 and _word_count(block.text) <= 14 \
                and len(_ALNUM_RE.findall(block.text)) >= 2:
            block.level = rank[key]
    _mark_pdf_emphasis(blocks, masks)
    return blocks, truncated


def _mark_pdf_emphasis(blocks: list[_Block], masks: list[str]) -> None:
    """Keeps italic and bold as narration markup, unless the body itself is set that way."""
    total = max(1, sum(len(mask) for mask in masks))
    body = 0
    for bit in (ITALIC, BOLD):
        if 2 * sum(1 for mask in masks for flag in mask if int(flag) & bit) > total:
            body |= bit
    for block, mask in zip(blocks, masks):
        if block.level == 0 and mask.strip("0"):
            if body:
                mask = "".join(str(int(flag) & ~body) for flag in mask)
            block.html = _emphasis_html(block.text, mask)


def _alnum_key(text: str) -> str:
    return "".join(ch for ch in text.casefold() if ch.isalnum())


def _apply_pdf_outline(doc, blocks: list[_Block]) -> bool:
    """Marks chapter starts from the PDF outline (bookmarks). True when used."""
    try:
        outline = [entry for entry in doc.get_toc() if len(entry) >= 3]
    except Exception as exc:
        logger.debug("PDF outline could not be read: %s", exc)
        return False
    usable = [
        (int(level), _collapse_ws(str(title)), int(page) - 1)
        for level, title, page in (entry[:3] for entry in outline)
        if isinstance(page, int) and page >= 1 and str(title).strip()
    ]
    if len(usable) < 2 or not blocks:
        return False
    first_on_page: dict[int, int] = {}
    for i, block in enumerate(blocks):
        first_on_page.setdefault(block.page, i)
    page_starts = sorted(first_on_page.items())

    marks: dict[int, tuple[int, str]] = {}
    for level, title, page in usable:
        key = _alnum_key(title)
        target = None
        for i in range(first_on_page.get(page, len(blocks)), len(blocks)):
            if blocks[i].page != page:
                break
            block_key = _alnum_key(blocks[i].text[:200])
            if len(block_key) >= 3 and (block_key == key or key.startswith(block_key) or (
                block_key.startswith(key) and len(blocks[i].text) <= 120
            )):
                target = i
                break
        if target is None:
            # No matching heading on the page: the chapter starts with the page.
            target = next((i for p, i in page_starts if p >= page), None)
        if target is not None and target not in marks:
            marks[target] = (level, title)
    if len(marks) < 2:
        return False
    for block in blocks:
        block.level = 0            # the outline outranks type-size guesses
    for index, (level, title) in marks.items():
        blocks[index].level = max(1, min(level, 9))
        blocks[index].title = title
    return True


def _pdf_sections(doc, blocks: list[_Block]) -> tuple[list[_Section], bool]:
    """Chapters of a PDF: outline first, then type size, then heading lines."""
    _apply_pdf_outline(doc, blocks)
    return _plan_sections(blocks)


def _pdf_is_textless(blocks: list[_Block], page_count: int) -> bool:
    letters = sum(len(_ALNUM_RE.findall(b.text)) for b in blocks)
    return letters < max(8, 4 * page_count)


def _clean_keeping_pictures(blocks: list[_Block]) -> list[_Block]:
    """PDF cleanup of the text blocks; picture text is left out of it and put back."""
    from audiobook_factory.pdf_cleanup import clean_blocks
    for order, block in enumerate(blocks):
        block.order = order
    original = [block.text for block in blocks]
    cleaned = clean_blocks([b for b in blocks if not b.picture])
    for block in cleaned:
        if block.text != original[block.order]:
            block.html = ""             # rejoined paragraph: its old markup no longer fits
    return sorted(cleaned + [b for b in blocks if b.picture], key=lambda b: b.order)


def _pdf_ocr_blocks(
    doc, page_indices, language: str | None, log, on_unread: Callable[[], None] | None = None,
) -> list[_Block]:
    """OCRs scanned pages with EasyOCR. Returns [] when no OCR engine is usable."""
    from audiobook_factory.extractor_engine import DocumentIngestor  # type: ignore
    reader = DocumentIngestor.get_ocr_reader(language)
    if reader is None:
        if on_unread:
            on_unread()
        return []
    blocks: list[_Block] = []
    try:
        for index in page_indices:
            pix = doc[index].get_pixmap(dpi=200, alpha=False)
            blocks.extend(_Block(piece, page=index) for piece in _read_paragraphs(reader, _pixmap_array(pix)))
            log(f"  OCR page {index + 1}")
    except Exception as exc:
        logger.warning("PDF OCR failed: %s", exc)
    finally:
        DocumentIngestor.release_ocr_reader()
    return blocks


def _extract_pdf_ranges(
    path, page_ranges, ingestor, normalizer, log,
    *,
    selections: list[int] | list[str] | None = None,
    enable_ocr: bool = False,
    language: str | None = None,
    pdf_cleanup: bool = False,
):
    """Extracts a PDF by page range, or by detected chapter when no range is given.

    ``ingestor`` is unused and only kept so existing callers keep working.
    """
    from audiobook_factory.text_processing import smart_sentence_splitter

    try:
        fitz = _import_fitz()
    except ImportError:
        log("[ERROR] PyMuPDF not installed — cannot extract PDF.")
        return []

    doc = fitz.open(path)
    try:
        results = []
        # Resource-safety caps (pre-auth anonymous surface)
        pages_left = _PDF_MAX_PAGES
        budget = [_PDF_MAX_EXTRACT_CHARS]

        warned: list[bool] = []

        def _warn_unread() -> None:
            if not warned:
                from audiobook_factory.extractor_engine import OCR_UNAVAILABLE_WARNING  # type: ignore
                log(OCR_UNAVAILABLE_WARNING)
                warned.append(True)

        read_pictures = partial(_pdf_picture_texts, language=language, on_unread=_warn_unread)

        def _read(pages, context=()) -> list[_Block]:
            blocks, _truncated = _pdf_blocks(doc, pages, log, budget=budget, context_indices=context,
                                             read_pictures=read_pictures if enable_ocr else None)
            if _pdf_is_textless(blocks, len(pages)):
                ocr_blocks = _pdf_ocr_blocks(doc, pages, language, log, _warn_unread) if enable_ocr else []
                if not ocr_blocks:
                    raise ExtractionError(_SCANNED_PDF_MESSAGE)
                blocks = ocr_blocks
            return _clean_keeping_pictures(blocks) if pdf_cleanup else blocks

        if not page_ranges:
            # Whole document, split into chapters where an outline or headings exist.
            pages = range(min(doc.page_count, pages_left))
            sections, _detected = _pdf_sections(doc, _read(pages))
            return _chapters_from_sections(sections, selections, normalizer, log, fix_kerning=True)

        seen: set[tuple[int, int]] = set()
        idx = 0
        for start, end in page_ranges:
            if idx >= _PDF_MAX_RANGES or pages_left <= 0 or budget[0] <= 0:
                log("[WARN] Page-range limits reached — stopping extraction.")
                break
            if (start, end) in seen:   # identical ranges are pure duplicates
                continue
            seen.add((start, end))
            pages = range(max(0, start - 1), min(end, doc.page_count))
            if len(pages) > pages_left:
                pages = pages[:pages_left]
            pages_left -= len(pages)
            if len(pages) == 0:
                continue
            context: list[int] = []
            if len(pages) < 6:
                # A short range cannot show that a header repeats; look at its neighbours too.
                context = [p for p in range(pages[0] - 3, pages[-1] + 4)
                           if 0 <= p < doc.page_count and p not in pages]
            blocks = _read(pages, context)
            raw   = _join_blocks(blocks)
            idx  += 1
            text  = normalizer.normalize(raw, title="", ocr_block_texts=[], fix_kerning=True)
            del raw
            results.append(ExtractedChapter(
                num=idx,
                title=f"Chapter {idx} (pp. {start}–{end})",
                text=text,
                sentences=smart_sentence_splitter(text),
                narration_cues=_section_cues(blocks, text, normalizer),
            ))
            log(f"  ✓ Extracted pages {start}–{end}")
            if pages_left <= 0 or budget[0] <= 0:
                log("[WARN] Page/extracted-text limits reached — stopping extraction.")
                break
        return results
    finally:
        if enable_ocr:
            from audiobook_factory.extractor_engine import DocumentIngestor  # type: ignore
            DocumentIngestor.release_ocr_reader()
        doc.close()
