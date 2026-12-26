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
# A class or epub:type word that sets a passage apart. Exact words only: "first-letter" is a drop cap.
_REGION_NAME = re.compile(r"(epigraph|poem|poetry|verse|stanza|letter)\d*")
_SENTENCE_START = re.compile(r"""(?:^|[.!?…]["”’']?\s+)$""")
_SENTENCE_END = re.compile(r"""[.!?…]["”’']?$""")
_QUOTES = re.compile(r'["“”]|(?<!\w)[\'‘]|[\'’](?!\w)')


def _region_of(tag: str, attrs: list[tuple[str, str | None]]) -> str | None:
    """The kind of passage a block element opens, if its markup says so."""
    words = " ".join(value or "" for name, value in attrs if name in ("class", "epub:type", "role"))
    for word in words.lower().split():
        if match := _REGION_NAME.fullmatch(word.removeprefix("z3998:").removeprefix("doc-")):
            return "poem" if match[1] in ("poetry", "verse", "stanza") else match[1]
    return "quote" if tag == "blockquote" else None


def _is_thought(text: str, spans: list[tuple[int, int]]) -> bool:
    """Italics over a whole sentence or paragraph of more than three words, with nothing quoted."""
    if _QUOTES.search(text):
        return False
    for start, end in spans:
        words = text[start:end].split()
        rest = text[end:].lstrip(".!?… ")
        if (len(words) > 3 and not all(word[0].isupper() for word in words)
                and _SENTENCE_START.search(text[max(0, start - 4):start])
                and (not rest or _SENTENCE_END.search(text[start:len(text) - len(rest)].rstrip()))):
            return True
    return False


class _NarrationHTMLParser(HTMLParser):
    """Track visible text and half-open emphasis offsets in each block."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[tuple[str, list[tuple[int, int]], str | None]] = []
        self._open: list[tuple[str, str | None]] = []
        self._breaks = 0
        self._parts: list[str] = []
        self._ranges: list[tuple[int, int]] = []
        self._length = 0
        self._pending_space: bool | None = None
        self._emphasis: list[str] = []
        self._skipped: list[str] = []

    def flush(self) -> None:
        """Save the current nonempty block and discard trailing whitespace."""
        if self._parts:
            text = "".join(self._parts)
            self.blocks.append((text, self._ranges, self._region(text)))
        self._parts = []
        self._ranges = []
        self._length = 0
        self._pending_space = None
        self._breaks = 0

    def _region(self, text: str) -> str | None:
        named = [region for _, region in self._open if region]
        # A named passage inside or around a blockquote says more than the blockquote.
        region = next((r for r in reversed(named) if r != "quote"), named[-1] if named else None)
        if region == "quote" and self._breaks >= 2:
            return "poem"
        return region or ("thought" if _is_thought(text, self._ranges) else None)

    def _close(self, tag: str) -> None:
        for index in range(len(self._open) - 1, -1, -1):
            if self._open[index][0] == tag:
                del self._open[index:]
                return

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _SKIPPED_TAGS:
            self._skipped.append(tag)
        elif self._skipped:
            return
        elif tag == "hr":
            self.flush()
            self.blocks.append(("***", [], None))
        elif tag in _BLOCK_TAGS:
            self.flush()
            if tag in ("p", "li") and self._open and self._open[-1][0] == tag:
                self._open.pop()  # HTML closes these by itself
            self._open.append((tag, _region_of(tag, attrs)))
        elif tag == "br":
            self._breaks += bool(self._parts)
            self.handle_data(" ")
        elif tag in _EMPHASIS_TAGS:
            self._emphasis.append(tag)

    def handle_endtag(self, tag: str) -> None:
        if self._skipped:
            if tag == self._skipped[-1]:
                self._skipped.pop()
        elif tag in _BLOCK_TAGS:
            self.flush()
            self._close(tag)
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


def html_blocks(markup: str) -> list[tuple[str, list[tuple[int, int]], str | None]]:
    """Return text blocks with half-open emphasis ranges and the region each belongs to."""
    parser = _NarrationHTMLParser()
    parser.feed(markup)
    parser.close()
    parser.flush()
    return parser.blocks
