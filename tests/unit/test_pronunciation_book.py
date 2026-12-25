"""Per-book pronunciation dictionary: validation and Whisper-based suggestions."""
from __future__ import annotations

import dataclasses

from audiobook_factory.chunk_verifier import ChunkVerdict, ChunkVerifier
from audiobook_factory.config import AudiobookConfig
from audiobook_factory.chapter_text import _apply_pronunciation
from audiobook_factory.pronunciation_book import MismatchTally, validate_rules


def test_invalid_regex_warns_without_raising() -> None:
    warnings = validate_rules({"(unclosed": "x"}, ["some (unclosed text"])
    assert len(warnings) == 1
    assert "not a valid regex" in warnings[0]


def test_never_matching_rule_warns() -> None:
    warnings = validate_rules({"Hermione": "Her-my-oh-nee", "Harry": "Harry"}, ["Harry ran."])
    assert len(warnings) == 1
    assert "Hermione" in warnings[0] and "never matches" in warnings[0]


def test_matching_rules_do_not_warn() -> None:
    assert validate_rules({r"\bDr\.": "Doctor"}, ["Dr. Who"]) == []


def test_repeated_mismatch_yields_exactly_one_suggestion() -> None:
    tally = MismatchTally()
    for when in ("today", "now", "again", "later"):   # four different chunks
        tally.record(f"meet sauron {when}".split(), f"meet soron {when}".split())
    tally.record("a cat sat".split(), "a bat sat".split())  # once only: below threshold
    assert tally.suggestions() == [("sauron", "soron", 4)]
    assert len(tally.report_lines()) == 1


def test_below_threshold_gives_no_suggestion() -> None:
    tally = MismatchTally()
    tally.record(["foo"], ["bar"])
    tally.record(["foo"], ["bar"])
    assert tally.suggestions() == []


def test_verifier_collects_mismatches_but_never_applies(monkeypatch) -> None:
    verifier = ChunkVerifier(mode="asr")
    monkeypatch.setattr(verifier, "_check_signal", lambda t, w, d, stretch=1.0: (ChunkVerdict(True), object(), 16000))
    heard = iter(["the soron arrived", "then soron left", "soron spoke"])
    monkeypatch.setattr(verifier, "_transcribe", lambda s, r, d=None: next(heard))
    for text in ("The Sauron arrived", "Then Sauron left", "Sauron spoke"):
        verifier.check(text, b"", 1.0)
    assert verifier.mismatches.suggestions() == [("sauron", "soron", 3)]


def test_one_chunk_resynthesized_many_times_counts_once() -> None:
    tally = MismatchTally()
    for _ in range(5):   # the same bad chunk, re-made until it passes
        tally.record("meet sauron today".split(), "meet soron today".split())
    assert tally.suggestions() == []
    assert tally._pairs[("sauron", "soron")] == 1


def test_rules_apply_only_to_their_own_book() -> None:
    book_a = AudiobookConfig(pronunciation_map={"Sauron": "Sow-ron"})
    book_b = AudiobookConfig()
    text = "Sauron rose."
    assert _apply_pronunciation(text, book_a.pronunciation_map) == "Sow-ron rose."
    assert _apply_pronunciation(text, book_b.pronunciation_map) == text
    # Round trip through the stored config keeps the rules with the book only.
    assert AudiobookConfig.from_dict(dataclasses.asdict(book_a)).pronunciation_map == {"Sauron": "Sow-ron"}
