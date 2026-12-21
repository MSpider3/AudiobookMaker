"""Regression tests for markup carried through speech preparation."""
from unittest import TestCase
from unittest.mock import patch

from audiobook_factory.chunk_planner import plan_chunks
from audiobook_factory.narration_source import extract_cues
from audiobook_factory.speech_text import normalize_for_speech


class RewriteTests(TestCase):
    @patch("audiobook_factory.chunk_planner.smart_sentence_splitter",
           side_effect=lambda text, limit: [text])
    def test_scene_and_emphasis_after_pronunciation_and_number_changes(self, split):
        source = "Go NYC.\n\nWe ran 10 km."
        cues = extract_cues(["<p>Go <em>NYC</em>.</p><hr/><p>We ran <i>10 km</i>.</p>"], source)
        spoken = normalize_for_speech(source.replace("NYC", "New York City"))
        first, last = plan_chunks(spoken, None, 399, .5, 1.2, narration_pacing=True,
                                  narration_cues=cues, source_text=source)
        self.assertEqual(first.pause_after, 2.0)
        self.assertEqual(first.emphasis, ((3, 16),))
        self.assertEqual(last.text, "We ran ten kilometers.")
        self.assertEqual(last.emphasis, ((7, 21),))
        self.assertIn("Go NYC.", cues)

    @patch("audiobook_factory.chunk_planner.smart_sentence_splitter",
           side_effect=lambda text, limit: [text])
    def test_dropped_paragraph_does_not_transfer_emphasis(self, split):
        chunks = plan_chunks("Only.", None, 399, .5, 1.2, narration_pacing=True,
                             narration_cues={"Gone.": ("Only.", [(0, 4)])},
                             source_text="Gone.\n\nOnly.")
        self.assertFalse(chunks[0].emphasis)

    @patch("audiobook_factory.chunk_planner.smart_sentence_splitter",
           return_value=["Go.", "Wait."])
    def test_packing_collapses_whitespace_before_emphasis(self, split):
        text = "Go.   Wait."
        cues = {text: ("", [(6, 10)])}
        chunk, = plan_chunks(text, None, 399, .5, 1.2, narration_pacing=True,
                             narration_cues=cues)
        self.assertEqual(chunk.text, "Go. Wait.")
        self.assertEqual(chunk.emphasis, ((4, 8),))

    @patch("audiobook_factory.chunk_planner.smart_sentence_splitter",
           side_effect=lambda text, limit: [text])
    def test_colliding_rewrites_keep_no_ambiguous_cue(self, split):
        chunks = plan_chunks("One.\n\nOne.", None, 399, .5, 1.2, narration_pacing=True,
                             narration_cues={"1.": ("One.", [(0, 1)])},
                             source_text="1.\n\nOne.")
        self.assertFalse(any(chunk.emphasis for chunk in chunks))
        self.assertNotEqual(chunks[0].pause_after, 2.0)
