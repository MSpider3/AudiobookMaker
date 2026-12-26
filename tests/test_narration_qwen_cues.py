import unittest

from audiobook_factory.narration_delivery import delivery_scope, qwen_instructions


class QwenInstructionTests(unittest.TestCase):
    def test_neutral_dialogue_keeps_base_instruction_unchanged(self):
        base = "Read the line naturally."
        self.assertEqual(
            qwen_instructions(['“We should leave now,” she said.'], base),
            [base],
        )

    def test_explicit_delivery_directions_are_appended_and_distinct(self):
        base = "Read the line naturally."
        cases = {
            "whispered": '“Come closer,” she whispered.',
            "snapped": '“Enough,” he snapped.',
            "shouted": '“Get down!” they shouted.',
        }
        results = {}
        for style, text in cases.items():
            with self.subTest(style=style):
                instruction = qwen_instructions([text], base)[0]
                self.assertTrue(instruction.startswith(base))
                self.assertGreater(len(instruction), len(base))
                self.assertNotIn(text, instruction)
                # Delivery guidance must not echo the spoken words or attribution.
                for source_word in ("Come closer", "Enough", "Get down", "whispered", "snapped", "shouted"):
                    self.assertNotIn(source_word.lower(), instruction.lower())
                results[style] = instruction

        self.assertEqual(len(set(results.values())), 3)

    def test_soft_scope_carries_across_split_quote_then_resets(self):
        base = "Read the line naturally."
        split_part = '“Come'
        continuation = 'closer,” she whispered.'
        with delivery_scope("soft"):
            first, second = qwen_instructions([split_part, continuation], base)
            self.assertTrue(first.startswith(base))
            self.assertTrue(second.startswith(base))
            self.assertGreater(len(first), len(base))
            self.assertGreater(len(second), len(base))

        self.assertEqual(qwen_instructions(['“All right,” he said.'], base), [base])

    def test_input_list_is_not_mutated(self):
        texts = ['“Stay here,” she whispered.', '“Move!” he shouted.']
        original = texts.copy()
        qwen_instructions(texts, "Read the line naturally.")
        self.assertEqual(texts, original)


if __name__ == "__main__":
    unittest.main()
