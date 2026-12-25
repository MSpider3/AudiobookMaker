"""Plain text, HTML and Markdown books."""
from __future__ import annotations

import html
import logging
import os
import re

from audiobook_factory.epub_sections import HtmlDoc, TocEntry, make_soup, select_sections
from audiobook_factory.text_normalizer import TextNormalizer
from audiobook_factory.chapter_plan import (
    ExtractedChapter, ExtractionError, ScanResult, _Block, _DIVIDER, _FULL_BOOK_TITLE, _chapters_from_items,
    _chapters_from_sections, _plan_sections, _scanned_from_sections,
)

logger = logging.getLogger(__name__)


def read_text_file(path: str) -> str:
    """Reads a plain-text book, detecting its encoding.

    UTF-8 is tried first (a BOM is dropped). Anything else is detected with
    chardet when available and otherwise read as Windows-1252, so legacy files
    keep their apostrophes and quotes instead of turning into U+FFFD.

    Parameters
    ----------
    path : str
        Path to the text file.

    Returns
    -------
    str
        Decoded file contents.
    """
    with open(path, "rb") as f:
        data = f.read()
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        try:
            return data.decode("utf-16")
        except UnicodeDecodeError:
            pass
    try:
        import chardet  # type: ignore
        guess = chardet.detect(data[:200_000])
        encoding = guess.get("encoding")
        if encoding and (guess.get("confidence") or 0.0) >= 0.5:
            return data.decode(encoding, errors="replace")
    except Exception as exc:
        logger.debug("Encoding detection failed for %s: %s", path, exc)
    return data.decode("cp1252", errors="replace")


_PARAGRAPH_BREAK = re.compile(r"\n[ \t]*(?:\n[ \t]*)+")
_TXT_NOTE_MARK = re.compile(r"(?<=[^\s\[(])\[\d{1,3}\]")       # "tables[1]"
_TXT_NOTE_BODY = re.compile(r"^\[\d{1,3}\][ \t]+\S")            # "[1] The Salt Road …"
_MD_ATX_HEADING = re.compile(r"^(#{1,6})[ \t]+(\S.*)$")


def _marked(escaped: str) -> str:
    """Escaped text with its emphasis markers turned into tags."""
    for pattern, tag in _MARKED:
        escaped = pattern.sub(rf"<{tag}>\1</{tag}>", escaped)
    return escaped


def _txt_blocks(raw: str) -> list[_Block]:
    """Paragraphs of a plain-text book (blank-line separated, wraps kept).

    Markdown-flavoured text is common in .txt books, so list bullets, pipe
    tables and links are flattened here (a Python pre-pass, see
    ``TextNormalizer.strip_markdown_structure``), ``# Heading`` lines become
    styled headings, and bracketed footnote markers and footnote paragraphs
    are dropped.
    """
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    raw = TextNormalizer().strip_markdown_structure(raw)
    blocks: list[_Block] = []
    for part in _PARAGRAPH_BREAK.split(raw):
        text = part.strip("\n")
        if not text.strip() or _TXT_NOTE_BODY.match(text.lstrip()):
            continue
        text = _TXT_NOTE_MARK.sub("", text)
        heading = _MD_ATX_HEADING.match(text.strip()) if "\n" not in text.strip() else None
        if heading:
            blocks.append(_Block(text, level=len(heading.group(1)), title=_atx_title(heading)))
        else:
            escaped = html.escape(text, quote=False)
            marked = _marked(escaped)
            blocks.append(_Block(text, html=f"<p>{marked}</p>" if marked != escaped else ""))
    return blocks


def _atx_title(match: re.Match) -> str:
    """The heading text of an _MD_ATX_HEADING match, without closing '#'s."""
    return match.group(2).rstrip(" \t#")


def _extract_txt(
    path: str, *, log, selections: list[int] | list[str] | None = None,
) -> list[ExtractedChapter]:
    log("  Reading TXT file...")
    sections, _detected = _plan_sections(_txt_blocks(read_text_file(path)))
    return _chapters_from_sections(sections, selections, TextNormalizer(), log)


# The largest novels are a few MiB of HTML; a BeautifulSoup tree takes about
# 10-20x the markup in memory, so 64 MiB could need over 1 GiB.
_HTML_MAX_BYTES: int = 16 * 1024 * 1024
_HTML_META_CHARSET = re.compile(rb"<meta[^>]+charset\s*=\s*[\"']?\s*([\w.:-]+)", re.I)
_MD_FRONT_KEY = re.compile(r"^(title|author)\s*:\s*(.*?)\s*$", re.I)
_MD_SETEXT = re.compile(r"^\s{0,3}(=+|-+)\s*$")
_MD_FENCE = re.compile(r"^\s*(```|~~~)")

# Each inner part stops at the next bracket / unbalanced parenthesis, so a
# match attempt is bounded and a flood of '[' or '(' stays linear. URLs may
# hold one level of parentheses (Wikipedia links).
_MD_URL = r"\((?:[^()]|\([^()]*\))*\)"
_MD_IMAGE = re.compile(r"!\[[^\[\]]*\](?:" + _MD_URL + r"|\[[^\[\]]*\])")
_MD_LINK = re.compile(r"\[([^\[\]]*)\](?:" + _MD_URL + r"|\[[^\[\]]*\])")
_MD_REF_DEF = re.compile(r"^\s{0,3}\[[^\]]+\]:\s*\S+.*$")
_MD_EMPHASIS = re.compile(r"\*+|`+|(?<!\w)_+|(?<!_)_+(?!\w)")   # (?<!_): one try per run
# "**strong**", "*word*" and "_word_"; no inner part may hold its own marker, so a flood stays linear.
_MARKED = (
    (re.compile(r"\*\*(?!\s)([^*]+?)(?<!\s)\*\*"), "strong"),
    (re.compile(r"(?<![\w*])\*(?![\s*])([^*]+?)(?<![\s*])\*(?![\w*])"), "em"),
    (re.compile(r"(?<!\w)_(?![\s_])([^_]+?)(?<![\s_])_(?!\w)"), "em"),
)
_MD_RULE = re.compile(r"\s*(?:(?:\*[ \t]*){3,}|(?:-[ \t]*){3,}|(?:_[ \t]*){3,})\s*")
_MD_LIST_OR_QUOTE = re.compile(r"^\s*(?:>\s*)*(?:(?:[-*+]|\d+[.)])\s+)?")


def _decode_html_bytes(data: bytes) -> str:
    """Decodes by a BOM, the declared <meta charset>, UTF-8, chardet, then cp1252."""
    for bom, codec in ((b"\xef\xbb\xbf", "utf-8-sig"), (b"\xff\xfe", "utf-16"), (b"\xfe\xff", "utf-16")):
        if data.startswith(bom):   # a BOM outranks <meta charset> (HTML encoding sniffing)
            return data.decode(codec, errors="replace")
    declared = _HTML_META_CHARSET.search(data[:4096])
    if declared:
        try:
            return data.decode(declared.group(1).decode("ascii", "ignore"), errors="replace")
        except (LookupError, ValueError):   # unknown or non-text codec ("undefined", "base64"); UnicodeError is a ValueError
            pass
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    try:
        import chardet  # type: ignore
        guess = chardet.detect(data[:200_000])
        if guess.get("encoding") and (guess.get("confidence") or 0.0) >= 0.5:
            return data.decode(guess["encoding"], errors="replace")
    except Exception as exc:
        logger.debug("HTML encoding detection failed: %s", exc)
    return data.decode("cp1252", errors="replace")


def _strip_html_comments(text: str) -> str:
    """Removes <!-- ... --> comments in one pass; an unclosed one is kept as text."""
    parts: list[str] = []
    pos = 0
    while True:
        start = text.find("<!--", pos)
        end = text.find("-->", start + 4) if start >= 0 else -1
        if end < 0:
            parts.append(text[pos:])
            return "".join(parts)
        parts.append(text[pos:start])
        pos = end + 3


def _markdown_to_html(raw: str, *, cues: bool = False) -> str:
    """Minimal Markdown -> HTML: headings and paragraphs of speakable text only.

    With ``cues`` the emphasis, rule lines and block quotes are kept as tags, for the
    narration cues only; the chapter text is always made from the plain form.

    Handles YAML front matter (title/author only), ATX and setext headings,
    and drops fenced code, comments, images and rule lines. Not a full
    Markdown parser: nested structure (tables, nested lists) is flattened.
    """
    text = _strip_html_comments(raw.replace("\r\n", "\n").replace("\r", "\n").lstrip("﻿"))
    meta: dict[str, str] = {}
    front = re.match(r"---[ \t]*\n(.*?)\n(?:---|\.\.\.)[ \t]*(?:\n|$)", text, re.S)
    if front:
        for line in front.group(1).split("\n"):
            key = _MD_FRONT_KEY.match(line)
            if key:
                meta[key.group(1).lower()] = key.group(2).strip("\"'")
        text = text[front.end():]

    def inline(line: str) -> str:
        line = _MD_LINK.sub(r"\1", _MD_IMAGE.sub("", line))
        line = html.escape(line)
        if cues:
            line = _marked(line)
        return _MD_EMPHASIS.sub("", line).strip()

    out: list[str] = []
    para: list[str] = []

    quoted = False

    def flush() -> None:
        nonlocal quoted
        if para:
            if cues:        # emphasis may run over a line wrap
                joined = inline(" ".join(para))
            else:
                joined = " ".join(p for p in (inline(x) for x in para) if p)
            if joined:
                out.append(f"<blockquote><p>{joined}</p></blockquote>" if quoted else f"<p>{joined}</p>")
            para.clear()
        quoted = False

    in_fence = False
    for line in text.split("\n"):
        if _MD_FENCE.match(line):
            flush()
            in_fence = not in_fence
            continue
        if in_fence or _MD_REF_DEF.match(line):
            continue
        if cues and _MD_RULE.fullmatch(line) and not (para and _MD_SETEXT.match(line)):
            flush()
            out.append("<hr/>")
            continue
        atx = _MD_ATX_HEADING.match(line.strip())
        setext = _MD_SETEXT.match(line)
        if not line.strip():
            flush()
        elif atx:
            flush()
            out.append(f"<h{len(atx.group(1))}>{inline(_atx_title(atx))}</h{len(atx.group(1))}>")
        elif setext and para:
            level = 1 if setext.group(1)[0] == "=" else 2
            heading = inline(" ".join(para))
            para.clear()
            out.append(f"<h{level}>{heading}</h{level}>")
        elif setext and re.fullmatch(r"\s*(?:-{3,}|\*{3,}|_{3,})\s*", line):
            continue                                  # thematic break
        elif cues and _DIVIDER.fullmatch(line.strip()):
            flush()
            out.append("<hr/>")
            if TextNormalizer().normalize(line.strip(), "", []).strip():   # it stays in the chapter text
                out.append(f"<p>{html.escape(line.strip())}</p>")
        else:
            if cues:
                quoted = quoted or line.lstrip().startswith(">")
            para.append(_MD_LIST_OR_QUOTE.sub("", line, count=1))
    flush()

    head = f"<title>{html.escape(meta['title'])}</title>" if "title" in meta else ""
    if "author" in meta:
        head += f'<meta name="author" content="{html.escape(meta["author"], quote=True)}">'
    return f"<html><head>{head}</head><body>{''.join(out)}</body></html>"


def _html_book_plan(path: str, ftype: str, *, cues: bool = False):
    """Plans chapters of an HTML or Markdown book. Returns (ingestor, sections, title, author)."""
    from audiobook_factory.extractor_engine import DocumentIngestor  # type: ignore

    size = os.path.getsize(path)
    if size > _HTML_MAX_BYTES:
        raise ExtractionError(f"{ftype.upper()} file too large ({size} bytes, limit {_HTML_MAX_BYTES}).")
    with open(path, "rb") as f:
        data = f.read()
    markup = _decode_html_bytes(data)
    if ftype == "markdown":
        markup = _markdown_to_html(markup, cues=cues)

    soup = make_soup(markup)
    for junk in soup.find_all(["script", "style", "template", "noscript"]):
        junk.decompose()
    author_tag = soup.find("meta", attrs={"name": re.compile(r"^author$", re.I)})
    author = (author_tag.get("content") or "").strip() if author_tag else ""
    body = soup.body or soup

    # The highest heading level (h1, h2, h3) that yields more than one chapter.
    heads = [h for h in (body.find_all(f"h{n}") for n in (1, 2, 3))]
    first_h1 = heads[0][0].get_text(" ", strip=True) if heads[0] else ""
    title_tag = soup.find("title")
    title = (title_tag.get_text(" ", strip=True) if title_tag else "") or first_h1
    chosen = next((h for h in heads if len(h) > 1), [])

    entries: list[TocEntry] = []
    for i, heading in enumerate(chosen):
        heading["id"] = f"ab-heading-{i}"
        label = heading.get_text(" ", strip=True)
        if label:
            entries.append(TocEntry(label, "book.html", "chapter", anchor=heading["id"]))
    if not entries:     # no level with 2+ headings: the whole file is one chapter, named by its lone heading
        lone = next((h[0].get_text(" ", strip=True) for h in heads if h), "")
        entries.append(TocEntry(lone or title or _FULL_BOOK_TITLE, "book.html", "chapter"))

    ingestor = DocumentIngestor()
    sections, _skipped = ingestor.plan_html_sections(
        [HtmlDoc(name="book.html", html=body.decode_contents())], entries,
    )
    return ingestor, sections, title, author


def _scan_html_book(path: str, ftype: str, *, include_matter: bool = False) -> ScanResult:
    try:
        _ingestor, sections, title, author = _html_book_plan(path, ftype)
    except Exception as e:
        logger.warning("%s scan failed for %s: %s", ftype.upper(), path, e)
        return ScanResult(file_type=ftype, has_toc=False, warning=str(e))
    return ScanResult(
        file_type=ftype, has_toc=any(not s.probably_matter for s in sections),
        chapters=_scanned_from_sections(sections, include_matter), title=title, author=author,
    )


def _extract_html_book(
    path: str, ftype: str, selections: list[int] | list[str] | None, *, log, language: str | None = None,
) -> list[ExtractedChapter]:
    log(f"  Reading {ftype.upper()} file...")
    ingestor, sections, _title, _author = _html_book_plan(path, ftype)
    items, _skipped = ingestor.convert_sections(
        select_sections(sections, selections), TextNormalizer(), ocr_book=None, language=language,
    )
    if ftype == "markdown":
        _add_markdown_cues(path, items)
    return _chapters_from_items(items, log)


def _add_markdown_cues(path: str, items: list) -> None:
    """Reads emphasis, rule lines and quotations from a second, marked-up rendering."""
    from audiobook_factory.narration_source import extract_cues

    _ingestor, sections, _title, _author = _html_book_plan(path, "markdown", cues=True)
    marked = {section.num: section for section in sections}
    for item in items:
        if section := marked.get(item.num):
            try:
                item.narration_cues = extract_cues((frag for _, frag in section.parts), item.normalized)
            except (ValueError, AssertionError) as exc:
                logger.debug("Ignoring malformed narration markup: %s", exc)
