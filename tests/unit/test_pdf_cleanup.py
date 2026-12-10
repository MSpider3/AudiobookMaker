"""
test_pdf_cleanup.py
===================
Page numbers, running headers/footers, line-end hyphenation and broken
paragraphs in PDF text, on fixture page texts (no PDF file needed).
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from audiobook_factory import pdf_cleanup as pc  # noqa: E402

_HEADER = "THE SEA AND ME"


def _page(number: int, *lines: str) -> str:
    return "\n".join([_HEADER, *lines, str(number)])


def _fixture_pages() -> list[str]:
    return [
        _page(1,
              "A first paragraph begins here and talks about the informa-",
              "tion that every well-known sailor carried in his head.",
              "",
              "The harbour was quiet that morning and the old man walked"),
        _page(2,
              "slowly to the door of the shed where the nets were kept.",
              "The nets were old and the shed was older, but nobody cared.",
              "",
              "Page 2 of the story is about the self-",
              "evident truth of the tide."),
        _page(3, "Gulls circled above the roof and the wind rose from the south."),
        _page(4, "Nothing else happened until the evening, when the lamps were lit."),
        _page(5, "Page 5", "It ended quietly."),
    ]


class TestCleanPages:

    def test_removes_running_header_and_page_numbers(self):
        text = pc.clean_pages(_fixture_pages())
        assert _HEADER not in text
        assert all(line.strip() not in {"1", "2", "3", "4", "5"} for line in text.splitlines())
        assert "Page 5" not in text

    def test_joins_a_word_hyphenated_across_a_line_end(self):
        text = pc.clean_pages(_fixture_pages())
        assert "information that every" in text

    def test_keeps_real_hyphens(self):
        text = pc.clean_pages(_fixture_pages())
        assert "well-known sailor" in text
        assert "self-evident truth" in text

    def test_rejoins_a_paragraph_broken_across_a_page(self):
        text = pc.clean_pages(_fixture_pages())
        assert "the old man walked slowly to the door of the shed" in text

    def test_blank_lines_still_separate_paragraphs(self):
        paragraphs = pc.clean_pages(_fixture_pages()).split("\n\n")
        assert paragraphs[0].startswith("A first paragraph")
        assert paragraphs[1].startswith("The harbour")
        assert len(paragraphs) >= 3

    def test_a_finished_sentence_at_a_page_end_starts_a_new_paragraph(self):
        pages = [_page(1, "The first page ends here."), _page(2, "The second page starts here."),
                 _page(3, "Third."), _page(4, "Fourth.")]
        paragraphs = pc.clean_pages(pages).split("\n\n")
        assert paragraphs[:2] == ["The first page ends here.", "The second page starts here."]

    def test_hyphen_kept_when_the_joined_word_is_unlikely(self):
        text = pc.clean_pages(["The long-\nstanding feud continued for years and years."])
        assert "long-standing" in text

    def test_hyphen_before_a_capital_is_kept(self):
        assert pc.clean_pages(["Mr. Smith-\nJones arrived."]) == "Mr. Smith-Jones arrived."

    def test_two_pages_are_too_few_to_call_anything_a_header(self):
        pages = ["Title line\nbody one.", "Title line\nbody two."]
        assert "Title line" in pc.clean_pages(pages)

    def test_is_page_number(self):
        for line in ("12", "Page 12", "- 12 -", "12 / 340", "p. 7"):
            assert pc.is_page_number(line)
        for line in ("1984 was a year", "Chapter 12", "I", ""):
            assert not pc.is_page_number(line)


@dataclass
class _FakeBlock:
    text: str
    level: int = 0
    page: int = -1
    words: int = -1


class TestCleanBlocks:

    def _blocks(self) -> list[_FakeBlock]:
        blocks: list[_FakeBlock] = []
        for page, word in enumerate(("alpha", "bravo", "charlie", "delta", "echo")):
            blocks.append(_FakeBlock(_HEADER, page=page))
            if page == 0:
                blocks.append(_FakeBlock("Chapter One", level=1, page=page))
            blocks.append(_FakeBlock(f"The {word} paragraph ends with a full stop.", page=page))
            blocks.append(_FakeBlock(str(page + 1), page=page))
        blocks.insert(3, _FakeBlock("A sentence that is cut off and the infor-", page=0))
        blocks.insert(4, _FakeBlock("mation continues here.", page=0))
        return blocks

    def test_drops_numbers_and_headers_and_keeps_headings(self):
        result = pc.clean_blocks(self._blocks())
        texts = [b.text for b in result]
        assert _HEADER not in texts
        assert not any(t.isdigit() for t in texts)
        assert any(b.text == "Chapter One" and b.level == 1 for b in result)

    def test_rejoins_a_split_paragraph_and_repairs_the_hyphen(self):
        texts = [b.text for b in pc.clean_blocks(self._blocks())]
        assert "A sentence that is cut off and the information continues here." in texts

    def test_input_is_not_modified(self):
        blocks = self._blocks()
        before = [(b.text, b.level, b.page) for b in blocks]
        pc.clean_blocks(blocks)
        assert [(b.text, b.level, b.page) for b in blocks] == before

    def test_blocks_without_pages_only_lose_lone_page_numbers(self):
        blocks = [_FakeBlock("Some text."), _FakeBlock("42"), _FakeBlock("More text.")]
        assert [b.text for b in pc.clean_blocks(blocks)] == ["Some text.", "More text."]

    def test_a_huge_run_of_letters_is_cleaned_in_linear_time(self):
        # Untrusted PDF text: a whole-block hyphen search was quadratic (minutes here).
        import time

        blob = "a" * 300_000 + " end"
        blocks = [_FakeBlock(blob, page=p) for p in range(3)] + [_FakeBlock("next part-", page=3), _FakeBlock("ly done.", page=3)]
        started = time.monotonic()
        result = pc.clean_blocks(blocks)
        assert time.monotonic() - started < 5.0
        assert pc.clean_pages([blob, blob]).startswith("aaa")
        assert result[-1].text.endswith("ly done.")


    def test_a_chapter_heading_at_a_page_top_is_not_a_running_header(self):
        blocks = []
        for page, word in enumerate(("alpha", "bravo", "charlie", "delta")):
            blocks += [_FakeBlock(f"Chapter {page + 1}", page=page),
                       _FakeBlock(f"The {word} story begins here.", page=page),
                       _FakeBlock(f"It goes on with {word} and more.", page=page),
                       _FakeBlock(f"It ends with {word}.", page=page),
                       _FakeBlock(str(page + 1), page=page)]
        texts = [b.text for b in pc.clean_blocks(blocks)]
        assert [t for t in texts if t.startswith("Chapter")] == ["Chapter 1", "Chapter 2", "Chapter 3", "Chapter 4"]
        running = [_FakeBlock("Chapter 3", page=p) for p in range(4)] + [_FakeBlock(f"Line {w}.", page=p)
                                                                           for p, w in enumerate("abcd")]
        running.sort(key=lambda b: b.page)
        assert "Chapter 3" not in [b.text for b in pc.clean_blocks(running)]
