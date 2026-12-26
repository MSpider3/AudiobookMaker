"""The pieces of an EPUB: chapter items, HTML documents and the sections between two anchors."""
from __future__ import annotations

import html as html_lib
import posixpath
import re
from dataclasses import dataclass, field
from typing import Any, Iterable
from urllib.parse import unquote
from bs4 import BeautifulSoup


_WORD = re.compile(r"\S+")


def normalize_href(href: str, base_dir: str = "") -> tuple[str, str]:
    """Splits an EPUB href into a comparable (path, anchor) pair.

    ebooklib unquotes manifest hrefs but returns NCX/nav hrefs verbatim, so
    both sides are percent-decoded and path-normalised before comparing.

    Parameters
    ----------
    href : str
        Href as found in a TOC entry or a manifest item.
    base_dir : str
        Directory the href is relative to ("" for the OPF directory).

    Returns
    -------
    tuple[str, str]
        Normalised path and decoded fragment ("" when absent).
    """
    path, _, anchor = (href or "").partition("#")
    path = unquote(path).replace("\\", "/")
    if base_dir and path and not path.startswith("/"):
        path = posixpath.join(base_dir, path)
    path = posixpath.normpath(path) if path else ""
    if path == ".":
        path = ""
    return path.lstrip("/"), unquote(anchor)


def make_soup(markup: str) -> BeautifulSoup:
    """Parses HTML with lxml, falling back to the pure-Python parser."""
    try:
        return BeautifulSoup(markup, "lxml")
    except Exception:  # bs4.FeatureNotFound, or an lxml build problem
        return BeautifulSoup(markup, "html.parser")


# Inline HTML elements: markup inside a sentence, never a paragraph boundary.
_INLINE_TAGS: tuple[str, ...] = (
    "a", "abbr", "b", "bdi", "bdo", "cite", "code", "del", "dfn", "em", "font",
    "i", "ins", "kbd", "mark", "q", "s", "samp", "small", "span", "strike",
    "strong", "sub", "sup", "tt", "u", "var",
)

# Words that label a single-letter identifier ("Class D", "Plan B",
# "Vitamin C", "Mr. T"). A capital following one is a name, not a kerning split.
_LETTER_LABELS: frozenset[str] = frozenset({
    "class", "room", "section", "level", "floor", "group", "area", "zone",
    "rank", "type", "grade", "exam", "test", "point", "score", "phase",
    "stage", "category", "model", "series", "volume", "chapter", "year",
    "course", "subject", "unit", "part", "item", "step", "plan", "vitamin",
    "option", "team", "block", "wing", "gate", "platform", "appendix",
    "figure", "table", "exhibit", "mr", "mrs", "ms", "dr", "agent",
})


@dataclass
class ChapterItem:
    num:          int
    title:        str
    raw_md:       str            # Docling markdown, before Phase 4
    normalized:   str            # after Phase 4 normalization
    sentences:    list[str]      # after sentence splitter
    method:       str            # "docling" | "beautifulsoup" | "plain_text"
    ir_json:      dict           # Docling document dict (for 0_docling_ir.json)
    xgb_score:    float = 0.0
    probably_matter: bool = False   # front/back matter that was explicitly selected
    href:         str = ""       # where the chapter starts ("file.xhtml#anchor")
    narration_cues: dict[str, tuple[str, list[tuple[int, int]]]] = field(default_factory=dict, repr=False, compare=False)


@dataclass
class SkippedItem:
    name:      str
    title:     str
    reason:    str
    xgb_score: float = 0.0


@dataclass
class TocEntry:
    title:          str
    href:           str
    classification: str   # "chapter" | "skip"
    anchor:         str = ""       # fragment of the original href, percent-decoded
    is_parent:      bool = False   # a TOC section that has child entries
    depth:          int = 0        # nesting level in the TOC (0 = top)


@dataclass
class HtmlDoc:
    """One HTML file of a book, in reading order."""
    name:   str            # normalised path inside the book
    html:   str            # body markup
    linear: bool = True    # False for spine items marked linear="no"
    is_nav: bool = False   # the EPUB3 navigation document
    item:   Any = None     # ebooklib item, when the book is an EPUB
    epub_types: frozenset[str] = frozenset()   # epub:type values of <body>


@dataclass
class EpubSection:
    """A planned chapter (or flagged front/back matter) of an HTML-based book.

    ``scan()`` lists these and ``extract()`` converts them, so both always
    agree on titles, order and numbering.
    """
    title:      str
    kind:       str                                  # "chapter" | "matter"
    href:       str = ""
    parts:      list[tuple[HtmlDoc, str]] = field(default_factory=list)  # (doc, html fragment)
    word_count: int = 0
    num:        int = 0
    reason:     str = ""                             # why it was classified this way
    position:   int = 0                              # index of the lead document

    @property
    def probably_matter(self) -> bool:
        return self.kind != "chapter"


_TAG_WITH_ID   = re.compile(r"<[a-zA-Z][^<>]*>")
_ID_ATTR       = re.compile(r"\s(?:xml:id|id|name)\s*=\s*([\"'])(.*?)\1", re.S)
_EPUB_TYPE     = re.compile(r"epub:type\s*=\s*[\"']([^\"']+)[\"']")
_BODY_TAG      = re.compile(r"<body\b[^>]*>", re.I)
_BODY_CONTENT  = re.compile(r"<body\b[^>]*>(.*)</body\s*>", re.I | re.S)
_ANY_TAG       = re.compile(r"<[^>]+>")
_HEADING_TAG   = re.compile(r"<h([1-3])\b[^>]*>(.*?)</h\1\s*>", re.I | re.S)
_SYNTH_ANCHOR: str = "abm-split-{}"
_HAS_ALNUM     = re.compile(r"[^\W_]")

# Opening tags that may wrap an anchor: the split point moves in front of them
# so a heading keeps its own <h2>/<div> instead of leaving it behind.
_OPENERS_BEFORE = re.compile(
    r"(?:<(?:div|section|article|header|hgroup|h[1-6]|p|span|a|b|i|em|strong|center|blockquote|font)\b[^<>]*>\s*)+$",
    re.I,
)


@dataclass
class _FragmentInfo:
    text:         str
    words:        int
    heading:      str               # first h1–h3 when it opens the fragment
    first_line:   str
    epub_types:   frozenset[str]
    link_ratio:   float
    has_images:   bool


def _collapse(text: str) -> str:
    return " ".join((text or "").split())


def fragment_info(markup: str) -> _FragmentInfo:
    """Parses an HTML fragment once and returns what classification needs."""
    epub_types = frozenset(
        t for m in _EPUB_TYPE.finditer(markup[:4000]) for t in m.group(1).lower().split()
    )
    pieces: list[str] = []
    heading = ""
    first_line = ""
    link_chars = 0
    has_images = False
    try:
        from lxml import html as lxml_html
        root = lxml_html.fragment_fromstring(markup, create_parent="div")
        for junk in root.xpath(".//script|.//style|.//head|.//title"):
            junk.drop_tree()
        pieces = [t.strip() for t in root.itertext() if t and t.strip()]
        headings = root.xpath(".//h1|.//h2|.//h3")
        if headings:
            heading = _collapse(headings[0].text_content())
        link_chars = sum(len(_collapse(a.text_content())) for a in root.xpath(".//a[@href]"))
        has_images = bool(root.xpath(".//img|.//image|.//svg"))
        for block in root.iter("p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "td"):
            first_line = _collapse(block.text_content())
            if first_line:
                break
    except Exception:
        pieces = [p.strip() for p in _ANY_TAG.sub("\n", markup).split("\n") if p.strip()]
        pieces = [html_lib.unescape(p) for p in pieces]
    if not first_line and pieces:
        first_line = pieces[0]
    text = "\n".join(pieces)
    words = len(_WORD.findall(text))
    if heading:
        # Only a heading that opens the fragment titles it.
        probe = heading.split(" ")[0]
        before = text.split(probe, 1)[0] if probe and probe in text else text
        if len(before.split()) > 12:
            heading = ""
    if len(first_line) > 80 or first_line[-1:] in ".,;:!?":
        first_line = ""
    return _FragmentInfo(
        text=text, words=words, heading=heading, first_line=_collapse(first_line),
        epub_types=epub_types, link_ratio=link_chars / max(1, len(text)),
        has_images=has_images,
    )


def select_sections(sections: Iterable[Any], selections: list[int] | list[str] | None) -> list[Any]:
    """Applies a chapter selection to planned sections.

    Parameters
    ----------
    sections : Iterable
        Objects with ``title``, ``num`` and ``probably_matter`` attributes.
    selections : list[int] | list[str] | None
        ``None``/empty selects every chapter that is not flagged as
        front/back matter. A list of titles (as shown by ``scan()``) or of
        chapter numbers selects exactly those entries — including flagged
        ones, which are only ever extracted when asked for by name or number.

    Returns
    -------
    list
        The selected sections, in reading order.
    """
    sections = list(sections)
    if not selections:
        return [s for s in sections if not s.probably_matter]
    if isinstance(selections, (str, int)):
        selections = [selections]  # type: ignore[list-item]
    wanted_titles = {_collapse(s).casefold() for s in selections if isinstance(s, str)}
    wanted_nums = {s for s in selections if isinstance(s, int) and not isinstance(s, bool)}
    return [
        s for s in sections
        if s.num in wanted_nums or _collapse(s.title).casefold() in wanted_titles
    ]
