import unittest

from audiobook_factory.narration_plan import plan_html


def _preview(markup):
    return [{key: row[key] for key in ("text", "emphasis", "pause_after_ms")}
            for row in plan_html(markup)]


class NarrationHtmlTests(unittest.TestCase):
    def test_horizontal_rule_sets_two_second_pause_on_preceding_speech(self):
        rows = _preview("<p>First scene.</p><hr><p>Second scene.</p>")

        self.assertEqual(
            rows,
            [
                {"text": "First scene.", "emphasis": [], "pause_after_ms": 2000},
                {"text": "Second scene.", "emphasis": [], "pause_after_ms": 0},
            ],
        )

    def test_standalone_spaced_stars_set_pause_and_are_omitted(self):
        rows = _preview("<p>Before.</p><p> * * * </p><p>After.</p>")

        self.assertEqual(
            rows,
            [
                {"text": "Before.", "emphasis": [], "pause_after_ms": 2000},
                {"text": "After.", "emphasis": [], "pause_after_ms": 0},
            ],
        )

    def test_inline_emphasis_uses_half_open_character_indices(self):
        rows = _preview(
            "<p>A <em>soft</em> B <i>italic</i> C "
            "<strong>bold</strong> D <b>firm</b>.</p>"
        )

        self.assertEqual(
            rows,
            [
                {
                    "text": "A soft B italic C bold D firm.",
                    "emphasis": [(2, 6), (9, 15), (18, 22), (25, 29)],
                    "pause_after_ms": 0,
                }
            ],
        )

    def test_unicode_and_entities_are_decoded_before_indexing(self):
        rows = _preview("<p>Zoë said, &#8220;<em>café &amp; tea</em>&#8221;.</p>")

        self.assertEqual(
            rows,
            [
                {
                    "text": "Zoë said, “café & tea”.",
                    "emphasis": [(11, 21)],
                    "pause_after_ms": 0,
                }
            ],
        )

    def test_nested_emphasis_ranges_are_merged(self):
        rows = _preview("<p><strong>very <em>bright</em></strong> light.</p>")

        self.assertEqual(
            rows,
            [
                {
                    "text": "very bright light.",
                    "emphasis": [(0, 11)],
                    "pause_after_ms": 0,
                }
            ],
        )

    def test_ignores_head_script_style_and_navigation_content(self):
        markup = (
            "<html><head><title>Hidden title</title>"
            "<style>hidden style</style><script>hidden script</script></head>"
            "<body><nav><p>Hidden navigation.</p></nav>"
            "<p>Spoken content.</p></body></html>"
        )

        self.assertEqual(
            _preview(markup),
            [{"text": "Spoken content.", "emphasis": [], "pause_after_ms": 0}],
        )


if __name__ == "__main__":
    unittest.main()
