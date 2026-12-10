"""
Cleanup of text taken from scanned or text PDFs.

Removes page numbers and running headers/footers, joins words hyphenated
across line ends and rejoins paragraphs broken across lines or pages.

Two entry points share the same rules:

* ``clean_pages(pages)``  - list of raw page texts in, one cleaned text out.
* ``clean_blocks(blocks)`` - the extractor's paragraph blocks (anything with
  ``text``, ``level`` and ``page`` attributes, e.g. ``text_extractor._Block``).

Everything is conservative: when unsure whether a hyphen is real ("well-known")
it stays, and a line is only dropped when it clearly is a page number or
repeats on many pages.
"""

from __future__ import annotations

import dataclasses
import math
import re
from collections import Counter
from typing import Any, Sequence

_EDGE_LINES: int = 3                    # lines at the top/bottom of a page that may be headers/footers
_MIN_PAGES_FOR_HEADERS: int = 3
_HEADER_PAGE_SHARE: float = 0.3         # a header repeats on at least this share of the pages...
_HEADER_MIN_PAGES: int = 3              # ...and on at least this many
_MAX_HEADER_CHARS: int = 100
_SHORT_LINE_SHARE: float = 0.7          # a line shorter than this share of the longest ends a paragraph
_SOFT_HYPHEN = "­"
# Only the end of a text can hold a line-end hyphen; searching a whole long
# block is quadratic in a run of letters (untrusted PDFs).
_HYPHEN_TAIL_CHARS: int = 80

_PAGE_NUMBER = re.compile(
    r"^[\s\-–—\[\(]*(?:(?:page|p\.|pg\.?)\s*)?\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?[\s\-–—\]\)]*$",
    re.I,
)
_SENTENCE_END = re.compile(r"[.!?…:][\"'”’)\]]*$")
_LOWER_START = re.compile(r"^[\"'“‘(]?[a-zß-ÿ]")
_HYPHEN_END = re.compile(r"(?<!-)([A-Za-zÀ-ÿ]+)-$")
_FIRST_WORD = re.compile(r"^([A-Za-zÀ-ÿ]+)")
_WORD = re.compile(r"[A-Za-zÀ-ÿ]+(?:-[A-Za-zÀ-ÿ]+)*")

# Prefixes and small words that make "<first>-<second>" a real compound.
_COMPOUND_PREFIXES: frozenset[str] = frozenset({
    "self", "well", "ill", "non", "ex", "half", "all", "quasi", "pseudo", "semi",
    "anti", "pro", "post", "pre", "mid", "multi", "cross", "high", "low", "long",
    "short", "old", "new", "full", "part", "great", "vice", "twenty", "thirty",
    "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
})
_LINKING_WORDS: frozenset[str] = frozenset({
    "and", "or", "to", "in", "of", "the", "a", "an", "on", "at", "for", "by", "up", "out",
})


def is_page_number(line: str) -> bool:
    """True for a line that is only a page number ("12", "Page 12", "- 12 -", "12 / 340")."""
    return bool(_PAGE_NUMBER.match(line))


def _running_key(line: str) -> str:
    """Comparison key for a header/footer: case-folded, digits masked ("Chapter 3" == "Chapter 4")."""
    return re.sub(r"\d+", "#", " ".join(line.split()).casefold())


def _repeating_keys(per_page_keys: Sequence[set[str]]) -> set[str]:
    """Keys seen on enough pages to be running headers or footers."""
    pages = len(per_page_keys)
    if pages < _MIN_PAGES_FOR_HEADERS:
        return set()
    needed = max(_HEADER_MIN_PAGES, math.ceil(_HEADER_PAGE_SHARE * pages))
    counts = Counter(key for keys in per_page_keys for key in keys)
    return {key for key, n in counts.items() if n >= needed}


_CHAPTER_LINE = re.compile(r"^(?:chapter|part|book|section)\s+(?:\d+|[ivxlcdm]+)\b", re.I)


def _exact_key(line: str) -> str:
    return " ".join(line.split()).casefold()


def _is_running(line: str, repeating: set[str], exact_counts: Counter) -> bool:
    """A header/footer seen on many pages. "Chapter 3" alone on one page is a heading:
    with digits masked it looks like "Chapter 1", "Chapter 2"... on other pages."""
    if not (_is_header_candidate(line) and _running_key(line) in repeating):
        return False
    return not (_CHAPTER_LINE.match(line.strip()) and exact_counts[_exact_key(line)] == 1)


def _is_header_candidate(line: str) -> bool:
    """Short, contains letters: a lone "* * *" or "Yes." must never count as a header."""
    return len(line) <= _MAX_HEADER_CHARS and sum(ch.isalpha() for ch in line) >= 3


def _vocabulary(texts: Sequence[str]) -> tuple[set[str], set[str]]:
    """(plain words, hyphenated words) found inside the text, lower-cased."""
    plain: set[str] = set()
    hyphenated: set[str] = set()
    for text in texts:
        for word in _WORD.findall(text):
            (hyphenated if "-" in word else plain).add(word.casefold())
    return plain, hyphenated


def _hyphen_end(text: str) -> re.Match[str] | None:
    return _HYPHEN_END.search(text[-_HYPHEN_TAIL_CHARS:])


def _join_pair(previous: str, following: str, plain: set[str], hyphenated: set[str]) -> str:
    """Joins two pieces of running text, repairing a hyphen at the end of *previous*."""
    previous = previous.rstrip()
    following = following.lstrip()
    if previous.endswith(_SOFT_HYPHEN):
        return previous[:-1] + following
    match = _hyphen_end(previous)
    if match is None:
        return f"{previous} {following}"
    second_match = _FIRST_WORD.match(following)
    if second_match is None or not _LOWER_START.match(following):
        return previous + following          # "Smith-" + "Jones": a real hyphen, no space
    first, second = match.group(1).casefold(), second_match.group(1).casefold()
    joined = first + second
    if f"{first}-{second}" in hyphenated:
        keep = True
    elif joined in plain:
        keep = False
    else:
        keep = first in _COMPOUND_PREFIXES or second in _LINKING_WORDS or len(first) <= 2
    return previous + following if keep else previous[:-1] + following


def _continues(previous: str, following: str) -> bool:
    """Does *following* continue the paragraph that ends with *previous*?"""
    if _hyphen_end(previous) or previous.endswith(_SOFT_HYPHEN):
        return True
    return not _SENTENCE_END.search(previous) and bool(_LOWER_START.match(following))


def _page_lines(pages: Sequence[str]) -> list[list[str]]:
    """Per page: stripped lines, with page numbers and running headers/footers removed."""
    split = [[line.strip() for line in page.splitlines()] for page in pages]

    def edge_indices(lines: list[str]) -> list[int]:
        filled = [i for i, line in enumerate(lines) if line]
        return filled[:_EDGE_LINES] + filled[-_EDGE_LINES:]

    keys: list[set[str]] = []
    for lines in split:
        keys.append({
            _running_key(lines[i]) for i in edge_indices(lines)
            if _is_header_candidate(lines[i]) and not is_page_number(lines[i])
        })
    repeating = _repeating_keys(keys)
    exact_counts = Counter(_exact_key(lines[i]) for lines in split for i in set(edge_indices(lines)))

    cleaned: list[list[str]] = []
    for lines in split:
        edges = set(edge_indices(lines))
        kept = []
        for i, line in enumerate(lines):
            if i in edges and line and (is_page_number(line) or _is_running(line, repeating, exact_counts)):
                continue
            kept.append(line)
        cleaned.append(kept)
    return cleaned


def clean_pages(pages: Sequence[str]) -> str:
    """Cleans raw page texts and returns the text as blank-line separated paragraphs.

    Parameters
    ----------
    pages : sequence of str
        One text per page, in reading order, lines as the PDF produced them.

    Returns
    -------
    str
        Paragraphs separated by a blank line.
    """
    page_lines = _page_lines(pages)
    plain, hyphenated = _vocabulary(["\n".join(lines) for lines in page_lines])
    longest = max((len(line) for lines in page_lines for line in lines), default=0)

    paragraphs: list[str] = []
    current = ""
    last_line = ""
    for page_number, lines in enumerate(page_lines):
        for position, line in enumerate(lines):
            if not line:
                if current:
                    paragraphs.append(current)
                current = ""
                continue
            previous_line, last_line = last_line, line
            if not current:
                current = line
                continue
            starts_page = position == 0 or not any(lines[:position])
            if starts_page and page_number > 0 and not _continues(current, line):
                # Across a page break only a clearly unfinished sentence flows on.
                paragraphs.append(current)
                current = line
            elif (not starts_page and _SENTENCE_END.search(current)
                  and len(previous_line) < _SHORT_LINE_SHARE * longest
                  and line[:1].isupper() and not _hyphen_end(current)):
                paragraphs.append(current)       # a short last line ends the paragraph
                current = line
            else:
                current = _join_pair(current, line, plain, hyphenated)
    if current:
        paragraphs.append(current)
    return "\n\n".join(paragraphs)


def clean_blocks(blocks: Sequence[Any]) -> list[Any]:
    """Cleans the extractor's paragraph blocks; returns new blocks, the input is untouched.

    Page-number blocks and blocks repeating at the edge of many pages are
    dropped; body paragraphs split across a page or a line are rejoined and
    line-end hyphens are repaired. Headings (``level > 0``) are never touched.
    """
    pages = sorted({b.page for b in blocks if getattr(b, "page", -1) >= 0})
    by_page: dict[int, list[int]] = {}
    for i, b in enumerate(blocks):
        by_page.setdefault(getattr(b, "page", -1), []).append(i)
    first_last = {page: set(by_page[page][:2] + by_page[page][-2:]) for page in pages}
    keys = [
        {
            _running_key(blocks[i].text) for i in first_last[page]
            if blocks[i].level == 0 and _is_header_candidate(blocks[i].text) and not is_page_number(blocks[i].text)
        }
        for page in pages
    ]
    repeating = _repeating_keys(keys)
    exact_counts = Counter(_exact_key(blocks[i].text) for page in pages for i in first_last[page])

    kept: list[Any] = []
    for i, block in enumerate(blocks):
        if block.level == 0:
            edge = block.page >= 0 and i in first_last.get(block.page, ())
            if (block.page < 0 or edge) and is_page_number(block.text.strip()):
                continue
            if edge and _is_running(block.text, repeating, exact_counts):
                continue
        kept.append(block)

    plain, hyphenated = _vocabulary([b.text for b in kept])
    result: list[Any] = []
    for block in kept:
        previous = result[-1] if result else None
        if (previous is not None and previous.level == 0 and block.level == 0
                and previous.text.strip() and _continues(previous.text.rstrip(), block.text.lstrip())):
            result[-1] = dataclasses.replace(
                previous, text=_join_pair(previous.text, block.text, plain, hyphenated), words=-1,
            )
        else:
            result.append(block)
    return result
