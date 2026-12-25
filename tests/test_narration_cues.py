import unittest

from audiobook_factory.narration_rules import classify


class NarrationCueTests(unittest.TestCase):
    def test_only_immediate_prefix_applies(self):
        self.assertEqual(classify("She whispered earlier. He said, “Go.”"), ("dialogue", "neutral"))

    def test_expressive_english_dialogue_tags(self):
        cases = {
            "murmured": "soft", "muttered": "soft",
            "hissed": "tense", "growled": "tense",
            "shouted": "projected", "yelled": "projected", "cried": "projected",
        }
        for tag, style in cases.items():
            with self.subTest(tag=tag):
                self.assertEqual(classify(f'“Hello,” she {tag}.'), ("dialogue", style))

    def test_quoted_cues_are_inert(self):
        self.assertEqual(classify('“He murmured,” she said.'), ("dialogue", "neutral"))

    def test_negated_cue_is_neutral(self):
        self.assertEqual(classify('“Hello,” she never shouted.'), ("dialogue", "neutral"))

    def test_conflicting_tags_in_one_paragraph_are_neutral(self):
        text = '“Go,” she whispered. “Stop,” he shouted.'
        self.assertEqual(classify(text), ("dialogue", "neutral"))

    def test_non_speech_verbs_stay_neutral(self):
        for text in (
            "“Smile,” he said and snapped a photo.",
            "“Go,” she said as the crowd shouted.",
            "“Tell me,” he asked why she had cried.",
        ):
            with self.subTest(text=text):
                self.assertEqual(classify(text), ("dialogue", "neutral"))
        self.assertEqual(classify("As he turned, he whispered, “Go.”"), ("dialogue", "soft"))
        self.assertEqual(classify("“Go,” she whispered as he left."), ("dialogue", "soft"))
        self.assertEqual(classify("“Go,” Mr. Hale whispered."), ("dialogue", "soft"))
        self.assertEqual(classify("Then Dr. Moss shouted, “Go.”"), ("dialogue", "projected"))
        self.assertEqual(classify("“Go,” she said. Mr. Hale whispered."), ("dialogue", "neutral"))
        self.assertEqual(classify("“Go,” snapped the captain."), ("dialogue", "tense"))

    def test_spelled_out_chapter_numbers_are_titles(self):
        for text in ("Chapter One", "CHAPTER TWENTY-ONE", "Chapter Twelve: The Sea"):
            with self.subTest(text=text):
                self.assertEqual(classify(text), ("title", "neutral"))
        self.assertEqual(classify("Chapter one of my life was over."), ("narration", "neutral"))


if __name__ == "__main__":
    unittest.main()
