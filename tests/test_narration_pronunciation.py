"""CPU tests for contextual speech pronunciation and approved dictionaries."""
from unittest import TestCase

from audiobook_factory.narration_pronunciation import resolve_pronunciation, validate_entries


def _entry(term="Nyra", rendering="Near-a", **overrides):
    return {
        "term": term, "locale": "en", "rendering": rendering, "source": "book",
        "confidence": 1.0, "approved": True, "locked": False, **overrides,
    }


class PronunciationTests(TestCase):
    def test_audition_senses(self):
        source = "Will you take the lead? Mira turned the little disc of lead over in her palm."
        self.assertEqual(resolve_pronunciation(source, "English", []),
                         "Will you take the leed? Mira turned the little disc of led over in her palm.")

    def test_distinguishes_english_senses_in_the_same_text(self):
        source = (
            "I will lead the way with a lead pipe. "
            "I will read the letter. Yesterday I read the letter. I read the book yesterday. "
            "Wind the clock while the wind blows."
        )
        self.assertEqual(
            resolve_pronunciation(source, "English", []),
            "I will leed the way with a led pipe. "
            "I will reed the letter. Yesterday I red the letter. I red the book yesterday. "
            "Wined the clock while the wind blows.",
        )
        for language in ("Auto", "French"):
            self.assertEqual(resolve_pronunciation(source, language, []), source)

    def test_ambiguous_uses_and_sentence_boundaries_keep_original(self):
        source = "Let me read. Lead is next. The wind. Clock. I will. Lead. We read the news."
        self.assertEqual(resolve_pronunciation(source, "en-US", []), source)

    def test_dictionary_precedence_and_unapproved_suggestions(self):
        source = "Nyra said I will lead the way with a lead pipe."
        entries = [
            _entry("lead", "guided", context="will lead the way", source="ai"),
            _entry("lead", "led-metal", context="lead pipe"),
            _entry("lead", "lead-metal", context="lead pipe", source="series"),
            _entry("lead", "metal", context="lead pipe", source="user", locked=True),
            _entry(approved=False, source="ai"),
        ]
        validate_entries(entries)
        self.assertEqual(
            resolve_pronunciation(source, "en-GB", entries),
            "Nyra said I will leed the way with a metal pipe.",
        )
        self.assertEqual(
            resolve_pronunciation(source, "en-GB", entries[:3]),
            "Nyra said I will leed the way with a lead-metal pipe.",
        )
        self.assertEqual(
            resolve_pronunciation(source, "en-GB", entries[:2]),
            "Nyra said I will leed the way with a led-metal pipe.",
        )
        self.assertEqual(resolve_pronunciation("Nyra", "English", [
            _entry(source="ai"),
        ]), "Near-a")

    def test_literal_word_matches_locale_context_and_no_chaining(self):
        entries = [
            _entry("Nyra", "Vey", context="Nyra of the Vale"),
            _entry("Vey", "Vay"),
            _entry("Nyra", "Nee-ra", locale="en-US"),
            _entry("St. Vale", "Saint Vale"),
            _entry("Nyra", "Ni-ra", locale="French"),
        ]
        self.assertEqual(
            resolve_pronunciation("Nyra of the Vale meets Nyra in St. Vale with Vey and Nyran.", "en-GB", entries),
            "Vey of the Vale meets Nyra in Saint Vale with Vay and Nyran.",
        )
        self.assertEqual(resolve_pronunciation("Nyra", "EN_us", entries), "Nee-ra")
        self.assertEqual(resolve_pronunciation("Nyra", "French", entries), "Ni-ra")

    def test_conflicting_entries_of_equal_priority_keep_original(self):
        entries = [_entry(), _entry(rendering="Nye-ra")]
        for ordered in (entries, entries[::-1]):
            self.assertEqual(resolve_pronunciation("Nyra", "en", ordered), "Nyra")

    def test_higher_priority_entry_wins_over_an_overlapping_phrase(self):
        entries = [_entry("St. Vale", "Saint Vail"), _entry("Vale", "Vayl", source="series")]
        self.assertEqual(resolve_pronunciation("St. Vale", "en", entries), "St. Vayl")

    def test_rejects_invalid_entries(self):
        for fields in (
            {"term": ""}, {"locale": ""}, {"rendering": " "}, {"source": "guess"},
            {"confidence": 1.1}, {"confidence": True}, {"confidence": float("nan")},
            {"context": "the Vale"}, {"context": "Nyra met Nyra"},
            {"sense": 4}, {"locked": True, "approved": False}, {"approved": "yes"},
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                validate_entries([_entry(**fields)])
        for invalid in ({}, [None], [{"term": "Nyra"}]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_entries(invalid)

    def test_apostrophes_match_in_either_form(self):
        entries = [_entry("D’Arcy", "Darcy"), _entry("lead", "led", context="Ann’s lead")]
        self.assertEqual(resolve_pronunciation("D'Arcy took Ann's lead.", "English", entries),
                         "Darcy took Ann's led.")
