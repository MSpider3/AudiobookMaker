"""
test_footnotes.py
=================
EPUB footnotes in three modes: skip (default), inline ("Footnote: ..." after
the citing sentence) and end (under a "Notes." line at the end of the chapter).
A small EPUB is built on the fly; Docling is switched off so the BeautifulSoup
converter runs.
"""

from __future__ import annotations

import os
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from audiobook_factory import epub_notes  # noqa: E402
from audiobook_factory import extractor_engine as engine  # noqa: E402
from audiobook_factory.config import AudiobookConfig, validate  # noqa: E402
from audiobook_factory.text_extractor import extract  # noqa: E402
from tests.fixture_generation import fixture_builders as build  # noqa: E402

_FILLER = "The harbour was quiet and the tide was low that morning. " * 8
_CHAPTER_ONE = (
    "<h1>Chapter One</h1>"
    f"<p>{_FILLER}The ship sailed at dawn."
    '<sup><a epub:type="noteref" href="#fn1" id="r1">1</a></sup> Then it rained. '
    'It was cold<a role="doc-noteref" href="notes.xhtml#en1" id="r2"><sup>2</sup></a> and wet.</p>'
    f"<p>{_FILLER}</p>"
    '<aside epub:type="footnote" id="fn1"><p>1. Dawn was at six.</p></aside>'
)
_CHAPTER_TWO = f"<h1>Chapter Two</h1><p>{_FILLER}</p><p>{_FILLER}</p>"
_NOTES = (
    "<h1>Notes</h1><ol>"
    '<li id="en1">The wet was rain. <a href="ch1.xhtml#r2" epub:type="backlink">↩</a></li>'
    "</ol>"
)


@pytest.fixture
def book(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "DOCLING_AVAILABLE", False)
    path = str(tmp_path / "notes.epub")
    build.build_epub(
        path,
        files=[("ch1.xhtml", "One", _CHAPTER_ONE), ("ch2.xhtml", "Two", _CHAPTER_TWO),
               ("notes.xhtml", "Notes", _NOTES)],
        spine=["ch1.xhtml", "ch2.xhtml", "notes.xhtml"],
        toc=[("Chapter One", "ch1.xhtml"), ("Chapter Two", "ch2.xhtml")],
    )
    return path


def _chapter_one(path: str, **kwargs) -> str:
    chapters, _cover = extract(path, log_fn=lambda _m: None, **kwargs)
    chapter = next(c for c in chapters if "One" in c.title)
    return " ".join(chapter.text.split())


class TestModes:

    def test_skip_is_the_default_and_drops_notes_and_markers(self, book):
        text = _chapter_one(book)
        assert "Footnote" not in text and "Dawn was at six" not in text and "The wet was rain" not in text
        assert "at dawn. Then it rained." in text

    def test_inline_reads_each_note_after_its_sentence(self, book):
        text = _chapter_one(book, footnotes="inline")
        assert "The ship sailed at dawn. Footnote: Dawn was at six. Then it rained." in text
        assert "and wet. Footnote: The wet was rain." in text

    def test_inline_reads_each_note_once_and_not_in_its_original_place(self, book):
        text = _chapter_one(book, footnotes="inline")
        assert text.count("Dawn was at six") == 1
        assert "1. Dawn" not in text
        assert "ABMNOTE" not in text

    def test_end_reads_the_notes_after_a_notes_heading(self, book):
        text = _chapter_one(book, footnotes="end")
        head, _, tail = text.partition("Notes.")
        assert "Dawn was at six" not in head and "The wet was rain" not in head
        assert tail.index("Dawn was at six.") < tail.index("The wet was rain.")
        assert "at dawn. Then it rained." in head

    def test_a_chapter_without_notes_gets_no_notes_heading(self, book):
        chapters, _ = extract(book, log_fn=lambda _m: None, footnotes="end")
        two = next(c for c in chapters if "Two" in c.title)
        assert "Notes." not in two.text


class TestHelpers:

    def test_inline_note_goes_behind_the_sentence_end(self):
        text = epub_notes._place_inline("He left ABMNOTE0000X early. Then he slept.", "ABMNOTE0000X", "He was ill")
        assert text == "He left  early. Footnote: He was ill. Then he slept."

    def test_inline_note_after_a_finished_sentence_is_not_pushed_further(self):
        text = epub_notes._place_inline("He left.ABMNOTE0000X Then he slept.", "ABMNOTE0000X", "Ill.")
        assert text == "He left. Footnote: Ill. Then he slept."

    def test_inline_note_skips_full_stops_of_abbreviations_and_initials(self):
        token = "ABMNOTE0000X"
        text = epub_notes._place_inline(f"He met Smith{token} and Dr. J. Jones, e.g. at noon. Then he left.", token, "A friend")
        assert text == "He met Smith and Dr. J. Jones, e.g. at noon. Footnote: A friend. Then he left."

    def test_inline_note_in_an_unfinished_text_goes_to_the_end(self):
        text = epub_notes._place_inline("He left ABMNOTE0000X", "ABMNOTE0000X", "Ill.")
        assert text.endswith("Footnote: Ill.")

    def test_unresolvable_reference_is_left_to_the_skip_rules(self):
        notes = epub_notes.EpubNotes("inline", {"a.xhtml": "<p>Text.</p>"})
        assert notes.lookup("#missing", "a.xhtml")[0] is None
        assert notes.lookup("other.xhtml#x", "a.xhtml")[0] is None

    def test_lookup_resolves_relative_paths_and_strips_marker_and_backlink(self):
        docs = {"Text/n.xhtml": '<ol><li id="e1">3. Of the sea. <a href="c.xhtml#r">↩</a></li></ol>'}
        text, name, frag = epub_notes.EpubNotes("end", docs).lookup("n.xhtml#e1", "Text/c.xhtml")
        assert (text, name, frag) == ("Of the sea.", "Text/n.xhtml", "e1")

    def test_invalid_mode_is_rejected(self):
        with pytest.raises(ValueError):
            epub_notes.EpubNotes("sideways", {})


class TestConfig:

    def test_defaults_keep_current_behaviour(self):
        cfg = AudiobookConfig()
        assert cfg.footnotes == "skip" and cfg.pdf_cleanup is True

    def test_validate_rejects_an_unknown_mode(self):
        with pytest.raises(ValueError, match="footnotes"):
            validate(AudiobookConfig(footnotes="margin"))
        validate(AudiobookConfig(footnotes="inline"))


def test_note_with_a_removed_marker_link_leaves_no_stray_period():
    from bs4 import BeautifulSoup
    block = BeautifulSoup('<p><a role="doc-backlink" href="#ref1">1</a>. The old stone arch fell.</p>', "html.parser").p
    assert epub_notes.note_text(block) == "The old stone arch fell."
