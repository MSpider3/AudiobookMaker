"""Opening and closing credits: text from metadata and the pipeline hook."""

from __future__ import annotations

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from audiobook_factory import pipeline
from audiobook_factory.config import AudiobookConfig
from audiobook_factory.credits import CLOSING_TITLE, OPENING_TITLE, add_credit_tasks, credits_text, without_credits
from audiobook_factory.text_extractor import ExtractedChapter


def _tasks(nums=(1, 2)):
    return [(n, ExtractedChapter(num=n, title=f"Chapter {n}", text=f"Text {n}.", sentences=[f"Text {n}."])) for n in nums]


def test_text_with_all_parts():
    opening, closing = credits_text("Dune", "Frank Herbert", "Jane Doe")
    assert opening == "Dune. Written by Frank Herbert. Narrated by Jane Doe."
    assert closing == "This has been Dune, written by Frank Herbert, narrated by Jane Doe. The end."


def test_text_omits_missing_narrator_and_unknown_author():
    assert credits_text("Dune", "Frank Herbert", "") == (
        "Dune. Written by Frank Herbert.", "This has been Dune, written by Frank Herbert. The end.")
    assert credits_text("Dune", "Unknown Author", "Jane Doe") == (
        "Dune. Narrated by Jane Doe.", "This has been Dune, narrated by Jane Doe. The end.")
    assert credits_text("Dune", "", "") == ("Dune.", "This has been Dune. The end.")


def test_off_by_default_leaves_tasks_alone():
    tasks = _tasks()
    assert add_credit_tasks(tasks, AudiobookConfig()) is tasks


def test_on_adds_first_and_last_chapter_in_order():
    cfg = AudiobookConfig(book_credits=True, book_title="Dune", author="F. H.", narrator="J. D.")
    result = add_credit_tasks(_tasks((5, 6)), cfg)
    assert [n for n, _ in result] == [0, 5, 6, 7]
    assert result[0][1].title == OPENING_TITLE and result[-1][1].title == CLOSING_TITLE
    assert "Narrated by J. D." in result[0][1].text


def test_empty_run_gets_no_credits():
    assert add_credit_tasks([], AudiobookConfig(book_credits=True)) == []


def test_credit_chapters_reach_tts_as_text_chunks():
    # The pipeline plans every chapter (credits included) the same way before
    # handing chunk text to the TTS engine; a fake engine records what it gets.
    cfg = AudiobookConfig(book_credits=True, book_title="Dune", author="F. H.", narrator="J. D.")
    spoken: list[str] = []
    for _num, chapter in add_credit_tasks(_tasks((1,)), cfg):
        _text, _sentences, chunks = pipeline._plan_chapter_chunks(cfg, chapter)
        spoken.extend(c.text for c in chunks)
    joined = " ".join(spoken)
    assert "Written by F. H." in joined and "The end." in joined and "Text 1." in joined
    assert spoken[0].startswith("Dune")


def test_credit_chapters_of_an_earlier_run_are_dropped_before_numbering():
    cfg = AudiobookConfig(book_credits=True, book_title="Dune")
    earlier = [chapter for _num, chapter in add_credit_tasks(_tasks((1, 2)), cfg)]
    real = ExtractedChapter(num=9, title=CLOSING_TITLE, text="A real chapter that happens to have this title.", sentences=[])
    assert [c.num for c in without_credits(earlier + [real])] == [1, 2, 9]
    tasks = add_credit_tasks(pipeline._number_chapters(without_credits(earlier)), cfg)
    assert [n for n, _ in tasks] == [0, 1, 2, 3]
