"""Extract narration paragraphs and inline emphasis from HTML markup."""
from __future__ import annotations

from html.parser import HTMLParser
import re


_BLOCK_TAGS = frozenset({
    "address", "article", "aside", "blockquote", "caption", "dd", "div",
    "dl", "dt", "fieldset", "figcaption", "figure", "footer", "form",
    "h1", "h2", "h3", "h4", "h5", "h6", "header", "li", "main", "ol",
    "p", "pre", "section", "table", "tbody", "td", "tfoot", "th", "thead",
    "tr", "ul",
})
_EMPHASIS_TAGS = frozenset({"b", "em", "i", "strong"})
_SKIPPED_TAGS = frozenset({"head", "nav", "script", "style"})
_TEXT_RUNS = re.compile(r"\s+|\S+")


class _NarrationHTMLParser(HTMLParser):
    """Track visible text and half-open emphasis offsets in each block."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[tuple[str, list[tuple[int, int]]]] = []
        self._parts: list[str] = []
        self._ranges: list[tuple[int, int]] = []
        self._length = 0
        self._pending_space: bool | None = None
        self._emphasis: list[str] = []
        self._skipped: list[str] = []

    def flush(self) -> None:
        """Save the current nonempty block and discard trailing whitespace."""
        if self._parts:
            self.blocks.append(("".join(self._parts), self._ranges))
        self._parts = []
        self._ranges = []
        self._length = 0
        self._pending_space = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _SKIPPED_TAGS:
            self._skipped.append(tag)
        elif self._skipped:
            return
        elif tag == "hr":
            self.flush()
            self.blocks.append(("***", []))
        elif tag in _BLOCK_TAGS:
            self.flush()
        elif tag == "br":
            self.handle_data(" ")
        elif tag in _EMPHASIS_TAGS:
            self._emphasis.append(tag)

    def handle_endtag(self, tag: str) -> None:
        if self._skipped:
            if tag == self._skipped[-1]:
                self._skipped.pop()
        elif tag in _BLOCK_TAGS:
            self.flush()
        elif tag in self._emphasis:
            # Close the innermost matching element, including any unclosed
            # emphasis elements nested inside it.
            index = len(self._emphasis) - 1 - self._emphasis[::-1].index(tag)
            del self._emphasis[index:]

    def handle_data(self, data: str) -> None:
        if self._skipped:
            return
        emphasized = bool(self._emphasis)
        for match in _TEXT_RUNS.finditer(data):
            part = match[0]
            if part[0].isspace():
                if self._parts:
                    self._pending_space = emphasized and self._pending_space is not False
                continue

            previous_end = self._length
            if self._pending_space is not None:
                self._parts.append(" ")
                self._length += 1

            start = self._length
            self._parts.append(part)
            self._length += len(part)
            if emphasized:
                merge_at = previous_end if self._pending_space else start
                if self._ranges and self._ranges[-1][1] == merge_at:
                    self._ranges[-1] = (self._ranges[-1][0], self._length)
                else:
                    self._ranges.append((start, self._length))
            self._pending_space = None


def html_blocks(markup: str) -> list[tuple[str, list[tuple[int, int]]]]:
    """Return normalized text blocks with half-open character ranges for emphasis."""
    parser = _NarrationHTMLParser()
    parser.feed(markup)
    parser.close()
    parser.flush()
    return parser.blocks
