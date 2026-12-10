"""
EPUB footnotes and endnotes: read them inline or at the end of the chapter.

A note reference is a link to a note body in the same or another XHTML file.
References are recognised by ``epub:type="noteref"``, ``role="doc-noteref"``,
common class names, or a small superscript marker linking to an anchor; the
body is found by the link's fragment id, so it needs no special markup.

``EpubNotes`` is built once per book; each converted chapter uses one
``NoteSession`` which

1. replaces every resolvable reference (inline: by a token that ``apply``
   later moves behind the sentence; end: removed) and removes the note body
   from where it stood, so a note is never read twice;
2. in ``apply`` inserts "Footnote: <text>" after the citing sentence, or
   appends the notes under a "Notes." line.

References that cannot be resolved are left to the extractor's normal
skip behaviour.
"""

from __future__ import annotations

import copy
import logging
import posixpath
import re
from typing import Any, Mapping
from urllib.parse import unquote

from bs4 import BeautifulSoup, NavigableString

logger = logging.getLogger(__name__)

NOTE_MODES: tuple[str, ...] = ("skip", "inline", "end")

_BODY_TYPES: frozenset[str] = frozenset({"footnote", "endnote", "rearnote", "footnotes", "endnotes", "rearnotes"})
_BODY_ROLES: frozenset[str] = frozenset({"doc-footnote", "doc-endnote", "doc-rearnote", "doc-footnotes", "doc-endnotes"})
_REF_CLASS = re.compile(r"note-?ref|footnote-?(?:ref|link|call|anchor)|endnote-?(?:ref|link)|\bfn-?ref|\bfootnote\b|\bendnote\b", re.I)
_MARKER = re.compile(r"^[\[(]?(?:\d{1,3}|[*†‡§]+|[a-z])[\])]?$")
_LEADING_MARKER = re.compile(r"^[\[(]?(?:\d{1,3}|[*†‡§]+)[\])]?[.:]?\s+")
_LEFTOVER_PUNCT = re.compile(r"^[\s.:;,)\]]+")
_BACKLINK_TEXT = frozenset({"↩", "↩︎", "↑", "^", "back", "return", "⬆", "‸"})
_BLOCKS: tuple[str, ...] = ("p", "li", "aside", "div", "dd", "section", "td", "blockquote")
_SENTENCE_END = re.compile(r"[.!?…][\"'”’)\]]*(?=\s|$)")
_ENDED = re.compile(r"[.!?…][\"'”’)\]]*\s*$")
# A full stop after a title, an initial or a reference word does not end the sentence.
_ABBREVIATION = re.compile(
    r"(?:^|[\s(\[\"'“‘])(?:[A-Za-z]|mr|mrs|ms|dr|st|jr|sr|prof|rev|gen|col|capt|lt|sgt|mt|vs|cf|vol|pp?|no|fig|ch|ed|e\.g|i\.e)\.$",
    re.I,
)
_TOKEN_FMT: str = "ABMNOTE{:04d}X"
_TOKEN = re.compile(r"ABMNOTE\d+X")   # {:04d} grows past 9999
_MAX_REFS_PER_CHAPTER: int = 2000
_MAX_NOTE_CHARS_PER_CHAPTER: int = 200_000
_MAX_NOTE_CHARS: int = 1500
_TAIL_WINDOW: int = 64   # shortcut: a run of more than 64 blank characters before a note is not seen as a sentence end
_NOTES_HEADING: str = "Notes."
_FOOTNOTE_PREFIX: str = "Footnote:"
_EXTERNAL = ("http:", "https:", "mailto:", "ftp:", "data:", "javascript:")


def _parse(markup: str) -> BeautifulSoup:
    try:
        return BeautifulSoup(markup, "lxml")
    except Exception:  # lxml missing or unusable
        return BeautifulSoup(markup, "html.parser")


def _types(tag: Any) -> set[str]:
    return set(str(tag.get("epub:type") or "").lower().split())


def is_note_body(tag: Any) -> bool:
    """True for an element marked as a footnote/endnote by epub:type or ARIA role."""
    return bool(_types(tag) & _BODY_TYPES) or str(tag.get("role") or "").lower() in _BODY_ROLES


def is_note_ref(link: Any) -> bool:
    """True for a link that looks like a footnote/endnote reference."""
    href = str(link.get("href") or "")
    if "#" not in href or href.lower().startswith(_EXTERNAL):
        return False
    if "noteref" in _types(link) or str(link.get("role") or "").lower() == "doc-noteref":
        return True
    if _REF_CLASS.search(" ".join(link.get("class", []))):
        return True
    label = link.get_text(strip=True)
    in_sup = link.parent is not None and link.parent.name == "sup"
    return bool(_MARKER.match(label)) and (in_sup or link.find("sup") is not None)


def note_block(target: Any) -> Any:
    """The element holding a whole note: an anchor inside a paragraph stands for the paragraph."""
    node = target
    while node.name in ("a", "span", "sup", "b", "i", "em", "strong") and node.parent is not None:
        node = node.parent
    if node.name not in _BLOCKS and node.name not in ("ol", "ul", "body", "html", "[document]"):
        for parent in node.parents:
            if parent.name in _BLOCKS:
                return parent
    return node


def note_text(block: Any) -> str:
    """Spoken text of a note body: backlinks and the leading marker removed."""
    block = copy.copy(block)
    for back in block.find_all(["a", "span"]):
        label = back.get_text(strip=True).lower()
        if "backlink" in _types(back) or str(back.get("role") or "").lower() == "doc-backlink" or label in _BACKLINK_TEXT:
            back.decompose()
    text = " ".join(block.get_text(" ").split())
    text = _LEADING_MARKER.sub("", text)
    text = _LEFTOVER_PUNCT.sub("", text).strip()   # what a removed marker link leaves: ". The old arch..."
    # A whole list of notes (or a chapter paragraph reached by a back link) is not a note.
    return text if len(text) <= _MAX_NOTE_CHARS else ""


def _anchor_index(soup: BeautifulSoup) -> tuple[dict[str, Any], dict[str, Any], dict[int, int]]:
    """``(first element by id, first <a> by name, document order by element)`` in one pass."""
    ids: dict[str, Any] = {}
    names: dict[str, Any] = {}
    order: dict[int, int] = {}
    for i, tag in enumerate(soup.find_all(True)):
        order[id(tag)] = i
        tag_id = tag.get("id")
        if tag_id:
            ids.setdefault(tag_id, tag)
        if tag.name == "a" and tag.get("name"):
            names.setdefault(tag["name"], tag)
    return ids, names, order


def _sentence(text: str) -> str:
    return text if _ENDED.search(text) else text.rstrip() + "."


class EpubNotes:
    """Note lookup for one book.

    Parameters
    ----------
    mode : str
        ``"inline"`` or ``"end"`` (``"skip"`` is handled by not creating one).
    docs : mapping of str to str
        Normalised file name inside the book -> HTML (body markup).
    """

    def __init__(self, mode: str, docs: Mapping[str, str]) -> None:
        if mode not in NOTE_MODES:
            raise ValueError(f"Invalid footnotes mode '{mode}'. Supported options: {list(NOTE_MODES)}")
        self.mode = mode
        self._docs = docs
        self._soups: dict[str, BeautifulSoup] = {}
        self._indexes: dict[str, tuple[dict[str, Any], dict[str, Any], dict[int, int]]] = {}
        self._texts: dict[tuple[str, str], str] = {}   # (file, fragment) -> note text, "" when none

    def lookup(self, href: str, current: str) -> tuple[str | None, str, str]:
        """Resolves a link to ``(note text or None, file name, fragment id)``."""
        path, _, frag = href.partition("#")
        path = unquote(path).replace("\\", "/")
        frag = unquote(frag)
        if not path:
            name = current
        else:
            name = posixpath.normpath(posixpath.join(posixpath.dirname(current), path)).lstrip("/")
        if not frag or name not in self._docs:
            return None, name, frag
        key = (name, frag)
        if key not in self._texts:
            soup = self._soups.get(name)
            if soup is None:
                soup = self._soups[name] = _parse(self._docs[name])
                self._indexes[name] = _anchor_index(soup)
            ids, names, _order = self._indexes[name]
            target = ids.get(frag) or names.get(frag)
            self._texts[key] = "" if target is None else note_text(note_block(target))
        return (self._texts[key] or None), name, frag

    def session(self) -> NoteSession:
        """A fresh collector for one chapter."""
        return NoteSession(self)


class NoteSession:
    """Collects the notes of one chapter and places them in its text."""

    def __init__(self, notes: EpubNotes) -> None:
        self._notes = notes
        self.found: list[tuple[str, str]] = []   # (token or "", note text), in reading order
        self._note_chars = 0
        self._warned = False

    def collect(self, soup: BeautifulSoup, name: str) -> None:
        """Swaps resolvable note references of *soup* for tokens (inline) or nothing (end).

        Note bodies that stand in this document are removed from it.
        """
        ids, names, order = _anchor_index(soup)
        typed_bodies = {id(tag) for tag in soup.find_all(True) if is_note_body(tag)}
        bodies: list[Any] = []
        removed: set[int] = set()        # links and holders already swapped out: the old tree search no longer found them
        for link in soup.find_all("a", href=True):
            if not is_note_ref(link) or any(id(parent) in typed_bodies for parent in link.parents):
                continue
            if len(self.found) >= _MAX_REFS_PER_CHAPTER or self._note_chars >= _MAX_NOTE_CHARS_PER_CHAPTER:
                if not self._warned:   # an untrusted EPUB could make this quadratic
                    self._warned = True
                    logger.warning("[epub_notes] %s: note limit reached; the remaining references are left as they are.", name)
                continue
            text, target_name, frag = self._notes.lookup(link["href"], name)
            if not text:
                continue
            self._note_chars += len(text)
            if target_name == name:
                target = ids.get(frag) or names.get(frag)
                if target is not None and id(target) in removed:
                    target = None
                if target is not None:         # (a split chapter may not hold it: the text still reads)
                    if order.get(id(target), 0) < order.get(id(link), 0):
                        continue               # a back link from a note body, not a reference
                    bodies.append(note_block(target))
            parent = link.parent
            holder = parent if parent is not None and parent.name == "sup" \
                and parent.get_text(strip=True) == link.get_text(strip=True) else link
            removed.update((id(link), id(holder)))
            if self._notes.mode == "inline":
                token = _TOKEN_FMT.format(len(self.found))
                self.found.append((token, text))
                holder.replace_with(NavigableString(token))
            else:
                self.found.append(("", text))
                holder.decompose()
        for body in bodies:
            if not getattr(body, "decomposed", False) and body.name not in ("body", "html", "[document]"):
                body.decompose()

    def apply(self, text: str) -> str:
        """Places the collected notes in the converted chapter text."""
        if self._notes.mode == "inline":
            for token, note in reversed(self.found):   # reversed keeps the notes of one sentence in order
                text = _place_inline(text, token, note)
        text = _TOKEN.sub("", text)
        if self._notes.mode == "end" and self.found:
            body = "\n\n".join(_sentence(note) for _, note in self.found)
            text = f"{text.rstrip()}\n\n{_NOTES_HEADING}\n\n{body}"
        return text


def _place_inline(text: str, token: str, note: str) -> str:
    """Moves *note* behind the sentence that holds *token*."""
    index = text.find(token)
    if index < 0:
        return text
    before, after = text[:index], text[index + len(token):]
    inserted = f" {_FOOTNOTE_PREFIX} {_sentence(note)}"
    ended = _ENDED.search(before, max(0, len(before) - _TAIL_WINDOW))   # only the tail can end the text
    if ended and _ends_sentence(before, ended.start()):  # "...end.<token> Next": the sentence is already over
        return before.rstrip() + inserted + (after if not after or after[:1].isspace() else " " + after)
    match = next((m for m in _SENTENCE_END.finditer(after) if _ends_sentence(after, m.start())), None)
    if match is None:
        return before + after.rstrip() + inserted
    cut = match.end()
    return before + after[:cut] + inserted + after[cut:]


def _ends_sentence(text: str, mark: int) -> bool:
    """False when the full stop at *mark* closes an abbreviation ("Dr.", "e.g.", "J.")."""
    # Eight characters hold the longest abbreviation with the character before it.
    return text[mark] != "." or not _ABBREVIATION.search(text[max(0, mark - 7): mark + 1])
