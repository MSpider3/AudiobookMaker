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


if __name__ == "__main__":
    unittest.main()
