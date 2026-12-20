import unittest

from audiobook_factory.narration_delivery import index_emotion


class IndexEmotionTests(unittest.TestCase):
    def test_explicit_dialogue_tags_have_distinct_bounded_vectors(self):
        texts = {
            "whispered": '“Come closer,” she whispered.',
            "snapped": '“Enough,” he snapped.',
            "shouted": '“Get down!” they shouted.',
        }
        vectors = {}
        for tag, text in texts.items():
            with self.subTest(tag=tag):
                vector = index_emotion(text)
                self.assertIsInstance(vector, list)
                self.assertEqual(len(vector), 8)
                self.assertTrue(all(isinstance(value, (int, float)) for value in vector))
                self.assertLessEqual(sum(abs(value) for value in vector), 0.8)
                vectors[tag] = vector

        self.assertEqual(len({tuple(vector) for vector in vectors.values()}), 3)

    def test_untagged_dialogue_is_neutral(self):
        self.assertIsNone(index_emotion('“I’ll be there,” she said.'))

    def test_conflicting_tags_are_neutral(self):
        text = '“Come closer,” she whispered. “Get out!” he shouted.'
        self.assertIsNone(index_emotion(text))

    def test_cues_inside_quoted_speech_are_inert(self):
        text = '“She whispered and snapped at me,” he said.'
        self.assertIsNone(index_emotion(text))

    def test_returned_vector_is_not_shared_between_calls(self):
        text = '“Come closer,” she whispered.'
        first = index_emotion(text)
        expected = first.copy()
        first[0] = first[0] + 1.0
        self.assertEqual(index_emotion(text), expected)


if __name__ == "__main__":
    unittest.main()
