"""
test_epub_notes_scaling.py
==========================
Footnote handling must not grow with the square of the note count: the id
lookup is an index, a note is parsed once, and the output stays the same.
"""

from __future__ import annotations

import os
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from bs4.element import Tag  # noqa: E402

from audiobook_factory import epub_notes  # noqa: E402

_COUNT: int = 2000


def _book(count: int) -> tuple[str, dict[str, str]]:
    chapter = "".join(
        f'<p>Sentence number {i} ends here.<sup><a epub:type="noteref" href="notes.xhtml#n{i}" id="r{i}">{i % 99 + 1}</a></sup> '
        f"More text follows.</p>" for i in range(count)
    )
    notes = "<ol>" + "".join(
        f'<li id="n{i}">Note text {i}. <a href="ch.xhtml#r{i}" epub:type="backlink">↩</a></li>' for i in range(count)
    ) + "</ol>"
    return chapter, {"ch.xhtml": chapter, "notes.xhtml": notes}


def _convert(mode: str, count: int) -> str:
    chapter, docs = _book(count)
    session = epub_notes.EpubNotes(mode, docs).session()
    soup = epub_notes._parse(chapter)
    session.collect(soup, "ch.xhtml")
    return session.apply(" ".join(soup.get_text(" ").split()))


def test_many_note_references_finish_quickly_without_tree_searches(monkeypatch):
    searches = []
    original = Tag.find
    monkeypatch.setattr(Tag, "find", lambda self, *a, **k: searches.append(1) or original(self, *a, **k))
    started = time.time()
    text = _convert("inline", _COUNT)
    assert time.time() - started < 30, "a quadratic scan over 2000 notes takes minutes"
    assert len(searches) < 20, "ids come from the index, not from a tree search per link"
    assert f"Footnote: Note text {_COUNT - 1}." in text and "ABMNOTE" not in text


def test_end_mode_lists_every_note_in_reading_order():
    text = _convert("end", 50)
    assert text.count("Note text") == 50
    assert text.index("Note text 3.") < text.index("Note text 40.")


def test_a_note_cited_twice_is_parsed_once():
    docs = {"ch.xhtml": '<p>A<a epub:type="noteref" href="#n">1</a> B<a epub:type="noteref" href="#n">1</a>.</p>'
                        '<p id="n">Shared note.</p>'}
    notes = epub_notes.EpubNotes("inline", docs)
    assert notes.lookup("#n", "ch.xhtml")[0] == "Shared note."
    texts = dict(notes._texts)
    assert notes.lookup("#n", "ch.xhtml")[0] == "Shared note." and notes._texts == texts


def test_references_past_the_cap_are_left_alone_with_one_warning(monkeypatch, caplog):
    monkeypatch.setattr(epub_notes, "_MAX_REFS_PER_CHAPTER", 5)
    with caplog.at_level("WARNING"):
        text = _convert("inline", 20)
    assert text.count("Footnote:") == 5
    assert len([r for r in caplog.records if "note limit" in r.message]) == 1


def test_note_text_total_is_capped(monkeypatch):
    monkeypatch.setattr(epub_notes, "_MAX_NOTE_CHARS_PER_CHAPTER", 30)
    assert _convert("end", 20).count("Note text") < 20


def test_five_digit_tokens_are_stripped():
    token = epub_notes._TOKEN_FMT.format(12345)
    assert epub_notes._TOKEN.sub("", f"a {token} b") == "a  b"
