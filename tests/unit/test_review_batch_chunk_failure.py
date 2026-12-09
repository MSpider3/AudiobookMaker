"""
test_review_batch_chunk_failure.py
==================================
One bad chunk must not fail a whole chapter: verifier scores stay below the
fatal score unless the audio is unusable, tiny texts get an absolute length
allowance, and a chunk that keeps failing verification is kept (best take)
and flagged instead of raising. CPU only; no models.
"""

from __future__ import annotations

import io
import os
import queue
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from audiobook_factory import chapter_pipeline
from audiobook_factory.chapter_pipeline import _FATAL_VERDICT_SCORE, _verify_and_repair
from audiobook_factory.chunk_verifier import _MAX_SCORE, ChunkVerdict, ChunkVerifier
from audiobook_factory.pipeline import CancelToken

_LONG_TEXT: str = "This sentence has about sixty characters of ordinary narration."


def _wav(seconds: float, amplitude: float = 0.2, rate: int = 24000) -> bytes:
    t = np.arange(int(seconds * rate)) / rate
    buf = io.BytesIO()
    sf.write(buf, (amplitude * np.sin(2 * np.pi * 220 * t)).astype(np.float32), rate, format="WAV")
    return buf.getvalue()


def _config(retries: int = 2) -> SimpleNamespace:
    return SimpleNamespace(verify_max_retries=retries, seed=-1)


class _ScriptedProvider:
    """Returns the queued takes in order; an Exception item is raised."""

    def __init__(self, takes: list) -> None:
        self.takes = list(takes)
        self.config = None
        self.calls = 0

    def synthesize(self, text, voice_ref, return_bytes=True):
        self.calls += 1
        take = self.takes.pop(0)
        if isinstance(take, Exception):
            raise take
        return take


class _VerdictByAudio:
    """Fake verifier: the verdict of a take is looked up by its bytes."""

    enabled = True

    def __init__(self, verdicts: dict[bytes, ChunkVerdict]) -> None:
        self.verdicts = verdicts

    def check(self, text, audio, duration, device=None):
        return self.verdicts[audio]


class TestVerifierScores:

    def test_max_score_is_below_the_fatal_score(self):
        assert _MAX_SCORE < _FATAL_VERDICT_SCORE

    @pytest.mark.parametrize("text,seconds", [("Yes.", 3.5), ("—", 3.5), ("No!", 2.0)])
    def test_tiny_text_with_a_natural_take_is_accepted(self, text, seconds):
        # "—" used to be allowed only ~3.2 s and "Yes." ~3.9 s, then scored fatal.
        verdict = ChunkVerifier("duration").check(text, _wav(seconds), seconds)
        assert verdict.ok, verdict.reason

    def test_tiny_text_with_a_runaway_take_is_rejected_but_not_fatal(self):
        verdict = ChunkVerifier("duration").check("Yes.", _wav(8.0), 8.0)
        assert not verdict.ok
        assert "too long" in verdict.reason
        assert 0.0 < verdict.score <= _MAX_SCORE < _FATAL_VERDICT_SCORE

    @pytest.mark.parametrize("text,seconds,reason", [
        (_LONG_TEXT, 120.0, "too long"),
        (_LONG_TEXT * 4, 0.05, "too short"),
    ])
    def test_duration_scores_are_bounded(self, text, seconds, reason):
        verdict = ChunkVerifier("duration").check(text, _wav(seconds), seconds)
        assert not verdict.ok and reason in verdict.reason
        assert verdict.score <= _MAX_SCORE

    def test_asr_score_is_bounded(self, monkeypatch):
        verifier = ChunkVerifier("asr", max_error_rate=0.3)
        hallucination = " ".join(["word"] * 200)
        monkeypatch.setattr(verifier, "_transcribe", lambda samples, rate, device=None: hallucination)
        verdict = verifier.check("Hello there.", _wav(1.0), 1.0)
        assert not verdict.ok and "transcript mismatch" in verdict.reason
        assert verdict.score <= _MAX_SCORE

    def test_silent_audio_is_still_fatal(self):
        verdict = ChunkVerifier("duration").check(_LONG_TEXT, _wav(4.5, amplitude=0.0), 4.5)
        assert not verdict.ok and "silent" in verdict.reason
        assert verdict.score >= _FATAL_VERDICT_SCORE


class TestVerifyAndRepair:

    def test_three_failed_attempts_keep_the_best_take(self):
        first, second, third = b"A" * 200, b"B" * 200, b"C" * 200
        verifier = _VerdictByAudio({
            first: ChunkVerdict(False, "too long (first)", 5.0),
            second: ChunkVerdict(False, "too long (second)", 3.0),
            third: ChunkVerdict(False, "too long (third)", 4.0),
        })
        provider = _ScriptedProvider([(second, 2.0), (third, 2.5)])
        audio, duration, flag = _verify_and_repair(
            provider, verifier, 7, "Yes.", first, 3.0, b"", _config(retries=2), CancelToken(),
        )
        assert provider.calls == 2
        assert (audio, duration) == (second, 2.0)
        assert flag == "too long (second)"

    def test_short_text_that_always_runs_long_is_flagged_not_raised(self):
        # The reported bug: with the real verifier a long "Yes." scored >= 10
        # on every attempt and the chapter failed.
        take = _wav(8.0)
        provider = _ScriptedProvider([(take, 8.0), (take, 8.0)])
        audio, _, flag = _verify_and_repair(
            provider, ChunkVerifier("duration"), 0, "Yes.", take, 8.0, b"", _config(retries=2), CancelToken(),
        )
        assert audio == take
        assert flag and "too long" in flag

    def test_usable_take_beats_a_silent_one(self):
        silent, runaway = b"S" * 200, b"R" * 200
        verifier = _VerdictByAudio({
            silent: ChunkVerdict(False, "silent (rms 0.00000)", 10.0),
            runaway: ChunkVerdict(False, "too long", _MAX_SCORE),
        })
        provider = _ScriptedProvider([RuntimeError("boom"), (runaway, 9.0)])
        audio, _, flag = _verify_and_repair(
            provider, verifier, 3, "Yes.", silent, 1.0, b"", _config(retries=2), CancelToken(),
        )
        assert audio == runaway and flag == "too long"

    def test_no_usable_audio_on_any_attempt_still_raises(self):
        silent = _wav(2.0, amplitude=0.0)
        provider = _ScriptedProvider([RuntimeError("synthesis crashed"), (silent, 2.0)])
        with pytest.raises(RuntimeError, match="no usable audio"):
            _verify_and_repair(
                provider, ChunkVerifier("duration"), 4, _LONG_TEXT, silent, 2.0, b"",
                _config(retries=2), CancelToken(),
            )


class TestChapterContinues:

    def test_flagged_chunk_is_written_and_the_batch_finishes(self, tmp_path):
        bad, good = b"X" * 200, b"G" * 200

        class _BatchProvider(_ScriptedProvider):
            def synthesize_batch(self, texts, voice_ref, return_bytes=True):
                return [(bad, 6.0), (good, 1.0)]

            def get_name(self):
                return "scripted"

        verifier = _VerdictByAudio({
            bad: ChunkVerdict(False, "too long (6.0s for ~0.3s of text)", _MAX_SCORE),
            good: ChunkVerdict(True),
        })
        provider = _BatchProvider([(bad, 6.0), (bad, 6.0)])
        master: queue.Queue = queue.Queue()
        flagged: list[tuple[int, str]] = []
        finished: list[int] = []

        chapter_pipeline._synthesize_batch(
            [(0, "Yes."), (1, "A normal sentence.")], provider, b"", _config(retries=2), str(tmp_path),
            master, CancelToken(), chapter_pipeline._ProgressState(total=2, callback=None), 5,
            verifier=verifier,
            chunks_completed_cb=finished.extend,
            chunk_flagged_cb=lambda index, reason: flagged.append((index, reason)),
        )

        assert sorted(finished) == [0, 1]
        assert [index for index, _ in flagged] == [0]
        results = [master.get_nowait() for _ in range(2)]
        assert sorted(r.chunk_index for r in results) == [0, 1]
        with open(tmp_path / "chunk_ch_5_0.wav", "rb") as fh:
            assert fh.read() == bad
