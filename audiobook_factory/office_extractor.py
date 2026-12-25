"""Text blocks of DOCX and ODT documents."""
from __future__ import annotations

import logging
import re
from typing import Any

from audiobook_factory.chapter_plan import _Block, _collapse_ws

logger = logging.getLogger(__name__)

_DOCX_SKIP_TAGS: frozenset[str] = frozenset({
    "del", "moveFrom", "rPrChange", "pPrChange", "instrText", "delText",
    "footnoteReference", "endnoteReference", "commentReference", "annotationRef",
    "drawing", "pict", "object", "AlternateContent", "fldSimple_disabled",
})
_DOCX_HEADING_NAME = re.compile(r"^heading\s*(\d)$", re.I)
_DOCX_TOC_STYLE = re.compile(r"^(?:toc\s*\d|toc\s*heading|table\s+of\s+figures)$", re.I)


def _local(tag: Any) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _docx_paragraph_text(paragraph) -> str:
    """Text of a ``w:p`` element: tabs, line breaks and inserted text included;
    deleted text, field codes, footnote markers and drawings left out."""
    out: list[str] = []

    def _walk(element) -> None:
        for child in element:
            name = _local(child.tag)
            if name in _DOCX_SKIP_TAGS:
                continue
            if name == "t":
                out.append(child.text or "")
            elif name == "tab":
                out.append(" ")
            elif name in ("br", "cr"):
                out.append("\n")
            elif name == "noBreakHyphen":
                out.append("-")
            elif name in ("rPr", "pPr", "softHyphen", "sectPr"):
                continue
            else:
                _walk(child)

    _walk(paragraph)
    return "".join(out)


def _docx_blocks(path: str) -> tuple[list[_Block], str, str]:
    """Body paragraphs AND tables of a DOCX, in document order.

    Returns (blocks, title, author). Heading styles set ``_Block.level``
    ("Title" -> 1, "Heading n" -> n + 1).
    """
    from docx import Document as _DocxDoc  # type: ignore

    document = _DocxDoc(path)
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

    styles: dict[str, tuple[str, int | None, str | None]] = {}   # id -> (name, outline, based_on)
    try:
        for style in document.styles.element.iter(f"{ns}style"):
            style_id = style.get(f"{ns}styleId") or ""
            name_el = style.find(f"{ns}name")
            outline_el = style.find(f"{ns}pPr/{ns}outlineLvl")
            based_el = style.find(f"{ns}basedOn")
            outline = None
            if outline_el is not None and (outline_el.get(f"{ns}val") or "").isdigit():
                outline = int(outline_el.get(f"{ns}val"))
            styles[style_id] = (
                (name_el.get(f"{ns}val") if name_el is not None else "") or style_id,
                outline,
                based_el.get(f"{ns}val") if based_el is not None else None,
            )
    except Exception as exc:
        logger.debug("Could not read DOCX styles: %s", exc)

    def _level(paragraph) -> tuple[int, bool]:
        """(heading level, is a TOC line) for a paragraph."""
        props = paragraph.find(f"{ns}pPr")
        style_id = None
        if props is not None:
            style_el = props.find(f"{ns}pStyle")
            style_id = style_el.get(f"{ns}val") if style_el is not None else None
            direct = props.find(f"{ns}outlineLvl")
            if direct is not None and (direct.get(f"{ns}val") or "").isdigit() and int(direct.get(f"{ns}val")) < 9:
                return int(direct.get(f"{ns}val")) + 2, False
        for _ in range(6):                      # follow basedOn a few steps
            if not style_id or style_id not in styles:
                break
            name, outline, parent = styles[style_id]
            if _DOCX_TOC_STYLE.match(name):
                return 0, True
            heading = _DOCX_HEADING_NAME.match(name)
            if heading:
                return int(heading.group(1)) + 1, False
            if name.lower() == "title":
                return 1, False
            if outline is not None and outline < 9:
                return outline + 2, False
            style_id = parent
        return 0, False

    blocks: list[_Block] = []
    drop_cap: list[str] = []          # letter(s) of a pending Word drop-cap frame

    def _table(table) -> None:
        for row in table.iter(f"{ns}tr"):
            cells = []
            for cell in row.findall(f"{ns}tc"):
                text = " ".join(
                    t for t in (_collapse_ws(_docx_paragraph_text(p)) for p in cell.iter(f"{ns}p")) if t
                )
                if text:
                    cells.append(text)
            if cells:
                blocks.append(_Block(", ".join(cells)))

    def _walk(container) -> None:
        for child in container:
            name = _local(child.tag)
            if name == "p":
                level, is_toc = _level(child)
                if is_toc:
                    continue                    # generated contents lines
                text = _docx_paragraph_text(child).strip()
                frame = child.find(f"{ns}pPr/{ns}framePr")
                if frame is not None and frame.get(f"{ns}dropCap") and len(text) <= 3:
                    # Word keeps a drop cap in its own framed paragraph; it
                    # belongs to the first word of the paragraph that follows.
                    drop_cap.append(text)
                    continue
                if drop_cap:
                    text = "".join(drop_cap) + text
                    drop_cap.clear()
                if text:
                    blocks.append(_Block(text, level=level))
            elif name == "tbl":
                _table(child)
            elif name == "sdt":
                gallery = child.find(f"{ns}sdtPr/{ns}docPartObj/{ns}docPartGallery")
                if gallery is not None and "table of contents" in (gallery.get(f"{ns}val") or "").lower():
                    continue
                content = child.find(f"{ns}sdtContent")
                if content is not None:
                    _walk(content)
            elif name in ("ins", "moveTo", "smartTag", "customXml"):
                _walk(child)

    _walk(document.element.body)

    title = author = ""
    try:
        props = document.core_properties
        title = (props.title or "").strip()
        author = (props.author or "").strip()
        if author.lower() == "python-docx":
            author = ""
    except Exception as exc:
        logger.debug("Could not read DOCX properties: %s", exc)
    return blocks, title, author


_ODF_TEXT_NS: str = "urn:oasis:names:tc:opendocument:xmlns:text:1.0"
_ODF_TABLE_NS: str = "urn:oasis:names:tc:opendocument:xmlns:table:1.0"
_ODF_SKIP: frozenset[str] = frozenset({
    "note", "tracked-changes", "table-of-content", "illustration-index", "alphabetical-index",
    "user-index", "object-index", "table-index", "bibliography", "annotation",
    "annotation-end", "change", "change-start", "change-end", "sequence-decls",
    "variable-decls", "user-field-decls", "forms",
})


def _odt_inline_text(node) -> str:
    """Text of a paragraph/heading: line breaks, tabs and spaces included,
    footnotes, comments and tracked deletions left out."""
    out: list[str] = []
    for child in node.childNodes:
        if child.nodeType == 3:                 # text node
            out.append(child.data)
            continue
        if child.nodeType != 1:
            continue
        namespace, name = child.qname
        if name in _ODF_SKIP:
            continue
        if namespace == _ODF_TEXT_NS and name == "line-break":
            out.append("\n")
        elif namespace == _ODF_TEXT_NS and name == "tab":
            out.append(" ")
        elif namespace == _ODF_TEXT_NS and name == "s":
            try:
                out.append(" " * int(child.getAttribute("c") or 1))
            except (TypeError, ValueError):
                out.append(" ")
        elif namespace == _ODF_TEXT_NS and name in ("p", "h"):
            out.append(" " + _odt_inline_text(child))   # a text box inside the paragraph
        elif namespace.endswith(":drawing:1.0"):
            continue
        else:
            out.append(_odt_inline_text(child))
    return "".join(out)


def _odt_blocks(path: str) -> tuple[list[_Block], str, str]:
    """Headings, paragraphs, lists and tables of an ODT body, in document order.

    Returns (blocks, title, author). ``text:h`` sets ``_Block.level`` to its
    outline level + 1; a paragraph in the "Title" style is level 1.
    """
    from odf.opendocument import load as odf_load  # type: ignore

    document = odf_load(path)
    blocks: list[_Block] = []

    def _walk(container) -> None:
        for node in container.childNodes:
            if node.nodeType != 1:
                continue
            namespace, name = node.qname
            if name in _ODF_SKIP:
                continue
            if namespace == _ODF_TEXT_NS and name == "h":
                text = _odt_inline_text(node).strip()
                try:
                    level = int(node.getAttribute("outlinelevel") or 1)
                except (TypeError, ValueError):
                    level = 1
                if text:
                    blocks.append(_Block(text, level=max(1, min(level, 8)) + 1))
            elif namespace == _ODF_TEXT_NS and name == "p":
                text = _odt_inline_text(node).strip()
                style = str(node.getAttribute("stylename") or "")
                if text:
                    blocks.append(_Block(text, level=1 if style.lower() == "title" else 0))
            elif namespace == _ODF_TABLE_NS and name == "table":
                _table(node)
            elif namespace in (_ODF_TEXT_NS, _ODF_TABLE_NS):
                _walk(node)                     # lists, list items, sections, index bodies

    def _table(table) -> None:
        for node in table.childNodes:
            if node.nodeType != 1:
                continue
            name = node.qname[1]
            if name == "table-row":
                cells = []
                for cell in node.childNodes:
                    if cell.nodeType != 1 or cell.qname[1] != "table-cell":
                        continue
                    parts: list[str] = []
                    _cell_text(cell, parts)
                    text = _collapse_ws(" ".join(parts))
                    if text:
                        cells.append(text)
                if cells:
                    blocks.append(_Block(", ".join(cells)))
            else:
                _table(node)                    # header rows, row groups

    def _cell_text(node, parts: list[str]) -> None:
        for child in node.childNodes:
            if child.nodeType != 1 or child.qname[1] in _ODF_SKIP:
                continue
            if child.qname[0] == _ODF_TEXT_NS and child.qname[1] in ("p", "h"):
                parts.append(_odt_inline_text(child))
            else:
                _cell_text(child, parts)

    _walk(document.text)

    title = author = ""
    try:
        for node in document.meta.childNodes:
            if node.nodeType != 1:
                continue
            if node.qname[1] == "title":
                title = _collapse_ws("".join(c.data for c in node.childNodes if c.nodeType == 3))
            elif node.qname[1] in ("creator", "initial-creator") and not author:
                author = _collapse_ws("".join(c.data for c in node.childNodes if c.nodeType == 3))
    except Exception as exc:
        logger.debug("Could not read ODT metadata: %s", exc)
    return blocks, title, author
