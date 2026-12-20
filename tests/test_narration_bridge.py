"""Verify that extraction metadata reaches only opted-in speech chunks."""
from unittest import TestCase
from unittest.mock import patch

from audiobook_factory.chunk_planner import plan_chunks
from audiobook_factory.extractor_engine import DocumentIngestor, EpubSection, HtmlDoc
from audiobook_factory.text_extractor import _chapters_from_items


class CueBridgeTests(TestCase):
    def test_html_to_chunks(self):
        markup = "<p>Go <em>now</em>.</p><hr/><p><i>Wait</i>.</p>"
        section = EpubSection("Example", "chapter", parts=[(HtmlDoc("a.html", markup), markup)])

        class Normalizer:
            def normalize(self, body, title, ocr):
                return "Go now.\n\nWait."

            def split_sentences(self, text):
                return text.split("\n\n")

        with patch("audiobook_factory.extractor_engine.DOCLING_AVAILABLE", False):
            item = DocumentIngestor().convert_section(section, Normalizer())
        chapter, = _chapters_from_items([item], lambda _: None)
        with patch("audiobook_factory.chunk_planner.smart_sentence_splitter",
                   side_effect=lambda text, limit: [text]):
            for enabled in (True, False):
                chunks = plan_chunks(chapter.text, None, 399, 0.5, 1.2,
                                     narration_pacing=enabled, narration_cues=chapter.narration_cues)
                self.assertEqual([c.text for c in chunks], ["Go now.", "Wait."])
                self.assertEqual([c.pause_after for c in chunks], [2.0 if enabled else 1.2, 0.5])
                self.assertEqual([c.emphasis for c in chunks],
                                 [((3, 6),), ((0, 4),)] if enabled else [(), ()])
