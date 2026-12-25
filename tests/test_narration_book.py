"""Source-bound full-book planning and display text regression checks."""
from __future__ import annotations

import unittest
from unittest.mock import patch

from audiobook_factory.config import AudiobookConfig
from audiobook_factory.narration_book import book_rows, script_rows, validate_book
from audiobook_factory.book_assembly import _subtitle_cues
from audiobook_factory.chapter_text import _plan_chapter_chunks, _directed_styles
from audiobook_factory.text_extractor import ExtractedChapter


class BookScriptTests(unittest.TestCase):
    def setUp(self):
        self.chapter = ExtractedChapter(3, "Three", "Again.\n\nAgain.\n\nThe lead was heavy.", [])
        self.tasks = [(3, self.chapter), (7, ExtractedChapter(7, "Seven", "Again.", []))]
        self.rows = book_rows(self.tasks)

    def test_chapter_anchors_and_exact_order(self):
        self.assertEqual(len({r["id"] for r in self.rows}), 4)
        self.assertEqual(validate_book(self.tasks[1:], self.rows)[7], self.rows[3:])
        for bad in (self.rows[::-1], self.rows[1:], self.rows + self.rows[-1:],
                    [dict(self.rows[0], chapter=True)] + self.rows[1:],
                    [dict(self.rows[0], text="Changed")] + self.rows[1:],
                    [dict(self.rows[0], unknown="value")] + self.rows[1:]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_book(self.tasks, bad)

    def test_partial_script_covers_whole_chapters_only(self):
        self.rows[-1]["spoken_text"] = "A gain."
        self.assertEqual(validate_book(self.tasks, self.rows[3:], partial=True), {7: self.rows[3:]})
        self.assertEqual(script_rows(self.tasks, self.rows[3:], partial=True), self.rows)
        self.assertEqual(validate_book(self.tasks, [], partial=True), {})
        with self.assertRaises(ValueError):  # a chapter with some rows must have all of them
            validate_book(self.tasks, self.rows[1:], partial=True)

    def test_script_style_splitting_and_display(self):
        self.rows[0].update(style="soft", spoken_text="A. B.", pause_after_ms=910)
        self.rows[2]["spoken_text"] = "The led was heavy."
        cfg = AudiobookConfig(narration_script=self.rows, pack_sentences=False,
                              tts_provider_name="indextts", tts_options={"emotion_mode": "directed"})
        with patch("audiobook_factory.chunk_planner.smart_sentence_splitter",
                   side_effect=lambda s, limit: ["A.", "B."] if s == "A. B." else [s]):
            source, _, chunks = _plan_chapter_chunks(cfg, self.chapter)
        self.assertEqual(source, self.chapter.text)
        self.assertEqual([c.text for c in chunks], ["A.", "B.", "Again.", "The led was heavy."])
        self.assertEqual(_directed_styles(cfg, chunks), ["soft", "soft", "neutral", "neutral"])
        self.assertEqual(chunks[1].pause_after, .91)
        cues = _subtitle_cues(chunks, [1.] * 4, cfg.pause)
        self.assertEqual([c[2] for c in cues], ["Again.", "Again.", "The lead was heavy."])
        self.assertAlmostEqual(cues[1][0], 2 + cfg.pause + .91)

    def test_invalid_direction_fails_before_speech(self):
        for edit in ({"spoken_text": " "}, {"style": "shouting"}, {"style": []}, {"pause_after_ms": -1}):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                validate_book(self.tasks, [dict(self.rows[0], **edit)] + self.rows[1:])
        with self.assertRaisesRegex(ValueError, "chapter 8"):
            validate_book(self.tasks + [(8, ExtractedChapter(8, "Eight", "", []))], self.rows)

    def test_dictionary_and_context_preserve_captions_and_emphasis(self):
        ch = ExtractedChapter(5, "Five", "A lead pipe.\n\nNyra waved.", [],
                              narration_cues={"A lead pipe.": ("Nyra waved.", [(2, 6)])})
        cfg = AudiobookConfig(language="English", contextual_pronunciation=True,
                              narration_pacing=True, narration_dictionary=[
                                  dict(term="Nyra", rendering="Near-a", locale="en", source="book",
                                       locked=False, approved=True, confidence=1)])
        source, _, chunks = _plan_chapter_chunks(cfg, ch)
        self.assertEqual([c.text for c in chunks], ["A led pipe.", "Near-a waved."])
        self.assertEqual(chunks[0].emphasis, ((2, 5),))
        self.assertEqual(chunks[0].pause_after, 2)
        self.assertEqual(source, ch.text)
        self.assertEqual([c[2] for c in _subtitle_cues(chunks, [1., 1.], cfg.pause)], ch.text.split("\n\n"))
        cfg.narration_script = book_rows([(5, ch)])
        cfg.narration_script[0]["spoken_text"] = "A lead pipe."
        self.assertEqual(_plan_chapter_chunks(cfg, ch)[2][0].text, "A lead pipe.")

    def test_book_metadata_must_match_source(self):
        for edit in ({"role": "title"}, {"locked": 1}, {"chapter": 7}, {"character_id": []}):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                validate_book(self.tasks, [dict(self.rows[0], **edit)] + self.rows[1:])
