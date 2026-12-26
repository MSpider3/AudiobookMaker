import unittest

from audiobook_factory.narration_source import extract_cues


class NarrationSourceCueTests(unittest.TestCase):
    def test_scene_break_and_emphasis_ranges(self):
        fragments = ['<p>Go <em>now</em>.</p><hr/><p>Wait.</p>']
        self.assertEqual(
            extract_cues(fragments, 'Go now.\n\nWait.'),
            {"Go now.": ("Wait.", [(3, 6)])},
        )

    def test_dropped_text_does_not_leak_into_cues(self):
        fragments = ['<p>Keep <em>this</em>.</p>', '<p>DROP <em>that</em>.</p>']
        self.assertEqual(
            extract_cues(fragments, 'Keep this.'),
            {"Keep this.": ("", [(5, 9)])},
        )

    def test_repeated_source_keys_are_ignored(self):
        fragments = [
            '<p>Same <em>text</em>.</p>',
            '<p>Same <strong>text</strong>.</p>',
        ]
        self.assertEqual(
            extract_cues(fragments, 'Same text.\n\nSame text.'),
            {},
        )

    def test_multipart_scene_breaks_attach_following_text(self):
        fragments = [
            '<p>First part.</p><hr/><p>Second <em>part</em>.</p>',
            '<p>Third part.</p>',
        ]
        self.assertEqual(
            extract_cues(fragments, 'First part.\n\nSecond part.\n\nThird part.'),
            {
                "First part.": ("Second part.", []),
                "Second part.": ("", [(7, 11)]),
            },
        )

    def test_plain_text_has_no_cues(self):
        self.assertEqual(extract_cues(['<p>Just words.</p>'], 'Just words.'), {})

    def test_rewritten_punctuation_keeps_emphasis_and_scene_breaks(self):
        fragments = ['<p>“Don’t <em>go</em>,” she said—quietly.</p><hr/><p>Rosa’s <em>turn</em>.</p>']
        first, second = '"Don\'t go," she said, quietly.', "Rosa's turn."
        self.assertEqual(
            extract_cues(fragments, f"{first}\n\n{second}"),
            {first: (second, [(7, 9)]), second: ("", [(7, 11)])},
        )


if __name__ == "__main__":
    unittest.main()
