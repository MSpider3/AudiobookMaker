import unittest
from unittest.mock import patch

from audiobook_factory.chunk_planner import plan_chunks


class NarrationChunkTests(unittest.TestCase):
    def test_old_settings_keep_original_timing(self):
        from audiobook_factory.config import AudiobookConfig

        legacy = AudiobookConfig.from_dict({"config_version": 7})
        self.assertFalse(legacy.narration_pacing)
        self.assertEqual(legacy.config_version, 8)
        self.assertTrue(AudiobookConfig.from_dict({"config_version": 8, "narration_pacing": True}).narration_pacing)

    def setUp(self):
        self.text = 'Chapter 1\n\n“Stay here,” she said.\n\n“Okay,” he said.\n\n***\n\nThe door closed.'

    def test_narration_pacing_uses_paragraph_boundaries_and_final_pause(self):
        with patch("audiobook_factory.chunk_planner.smart_sentence_splitter",
                   side_effect=lambda text, limit: [text.strip()]):
            chunks = plan_chunks(self.text, None, 399, 0.5, 1.2, narration_pacing=True)

        self.assertEqual([chunk.text for chunk in chunks], [
            "Chapter 1", "“Stay here,” she said.", "“Okay,” he said.", "The door closed."
        ])
        self.assertEqual([chunk.pause_after for chunk in chunks], [1.5, 0.3, 2.0, 0.5])

    def test_default_mode_keeps_paragraph_pause(self):
        with patch("audiobook_factory.chunk_planner.smart_sentence_splitter",
                   side_effect=lambda text, limit: [text.strip()]):
            chunks = plan_chunks(self.text, None, 399, 0.5, 1.2)

        self.assertEqual([chunk.pause_after for chunk in chunks], [1.2] * 4 + [0.5])


if __name__ == "__main__":
    unittest.main()
