import unittest

from audiobook_factory.narration_plan import plan
from audiobook_factory.narration_timing import added_gap_ms


class NarrationPlanTests(unittest.TestCase):
    def test_wrapped_quote(self):
        text = "“Stay\nhere,” she whispered."
        row, = plan(text)
        self.assertEqual((row["text"], row["style"]), (text, "soft"))

    def test_empty_source_produces_no_segments(self):
        for source in ("", " \n\t\n"):
            with self.subTest(source=source):
                self.assertEqual(plan(source), [])

    def test_repeated_paragraphs_have_distinct_stable_ids(self):
        source = "Same words.\n\nSame words."
        segments = plan(source)
        self.assertEqual(len(segments), 2)
        self.assertNotEqual(segments[0]["id"], segments[1]["id"])
        self.assertEqual(segments, plan(source))

    def test_preserves_source_and_assigns_styles_and_pauses(self):
        paragraphs = [
            "Chapter 1",
            "A café stood  empty.\nThe door creaked.",
            '"Stay here," she whispered.',
            '"Move," he snapped.',
            '"Okay," she said.',
            "The door closed.",
        ]
        source = "\n\n".join(paragraphs[:2] + ["***"] + paragraphs[2:])
        segments = plan(source)

        self.assertEqual([segment["text"] for segment in segments], paragraphs)
        for segment in segments:
            self.assertEqual(
                set(segment), {"id", "text", "role", "style", "pause_after_ms"}
            )
        self.assertEqual(segments[0]["pause_after_ms"], 1500)
        self.assertEqual(segments[1]["pause_after_ms"], 2000)
        dialogue = segments[2:5]
        self.assertEqual([segment["role"] for segment in dialogue], ["dialogue"] * 3)
        self.assertEqual([segment["style"] for segment in dialogue], ["soft", "tense", "neutral"])
        self.assertEqual([segment["pause_after_ms"] for segment in dialogue[:2]], [300, 300])


class NarrationTimingTests(unittest.TestCase):
    def test_accounts_for_both_edges_without_adding_negative_silence(self):
        self.assertEqual(added_gap_ms(300, 100, 50), 150)
        self.assertEqual(added_gap_ms(300, 100, 200), 0)
        self.assertEqual(added_gap_ms(300, 250, 200), 0)

    def test_rejects_negative_inputs(self):
        for inputs in ((-1, 0, 0), (0, -1, 0), (0, 0, -1)):
            with self.subTest(inputs=inputs), self.assertRaises(ValueError):
                added_gap_ms(*inputs)


if __name__ == "__main__":
    unittest.main()
