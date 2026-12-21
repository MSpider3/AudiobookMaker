import unittest

from audiobook_factory.narration_alignment import remap_spans


class NarrationAlignmentTests(unittest.TestCase):
    def test_deletion_of_repeated_word_is_ambiguous(self):
        self.assertEqual(remap_spans("go go", "go", [(0, 2)]), [])

    def test_expanded_phrase_maps_to_replacement(self):
        self.assertEqual(
            remap_spans("Go NYC.", "Go New York City.", [(3, 6)]),
            [(3, 16)],
        )

    def test_unchanged_word_shifts_after_expansion(self):
        self.assertEqual(
            remap_spans("NYC is nice.", "New York City is quite nice.", [(7, 11)]),
            [(23, 27)],
        )

    def test_offsets_are_unicode_character_offsets(self):
        self.assertEqual(
            remap_spans("🙂 NYC!", "🙂 New York City!", [(2, 5)]),
            [(2, 15)],
        )

    def test_deleted_emphasized_word_is_dropped(self):
        self.assertEqual(
            remap_spans("Keep this word.", "Keep word.", [(5, 9)]),
            [],
        )

    def test_whitespace_normalization_preserves_word_span(self):
        self.assertEqual(
            remap_spans("Hello   world", "Hello world", [(8, 13)]),
            [(6, 11)],
        )

    def test_does_not_mutate_inputs(self):
        before = "Go NYC."
        after = "Go New York City."
        spans = [(3, 6)]
        original = (before, after, spans.copy())

        remap_spans(before, after, spans)

        self.assertEqual((before, after, spans), original)


if __name__ == "__main__":
    unittest.main()
