"""
test_voice_similarity.py
========================
The per-chunk voice-consistency check: cosine math, the verifier mode with a
faked speaker model (no weights), and the retry path shared with the Whisper
check. CPU only.
"""

from __future__ import annotations

import io
import logging
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from audiobook_factory import voice_similarity
from audiobook_factory.chapter_pipeline import _verify_and_repair
from audiobook_factory.chunk_verifier import ChunkVerifier
from audiobook_factory.config import AudiobookConfig, validate
from audiobook_factory.pipeline import CancelToken

_TEXT: str = "This sentence has about sixty characters of ordinary narration."


def _wav(seconds: float = 4.5, amplitude: float = 0.2, rate: int = 24000) -> bytes:
    t = np.arange(int(seconds * rate)) / rate
    buf = io.BytesIO()
    sf.write(buf, (amplitude * np.sin(2 * np.pi * 220 * t)).astype(np.float32), rate, format="WAV")
    return buf.getvalue()


class _FakeModel:
    """Stands in for VoiceSimilarity: returns the queued similarities in order."""

    built = 0
    closed = 0
    sims: list = []

    def __init__(self, device: str = "cpu") -> None:
        type(self).built += 1

    def embed(self, wav, sr):
        return np.ones(4, dtype=np.float32)

    def similarity_to(self, reference, wav, sr):
        value = type(self).sims.pop(0)
        if isinstance(value, Exception):
            raise value
        return value

    def close(self):
        type(self).closed += 1


@pytest.fixture
def fake_model(monkeypatch):
    _FakeModel.built = _FakeModel.closed = 0
    _FakeModel.sims = []
    monkeypatch.setattr(voice_similarity, "VoiceSimilarity", _FakeModel)
    return _FakeModel


@pytest.fixture
def narrator(tmp_path) -> str:
    path = tmp_path / "narrator.wav"
    path.write_bytes(_wav(3.0))
    return str(path)


def _verifier(narrator_path, mode="duration", **kw) -> ChunkVerifier:
    return ChunkVerifier(mode, voice_file=narrator_path, check_voice=True, min_voice_similarity=0.5, **kw)


class TestSimilarityMath:

    def test_identical_vectors_score_one(self):
        assert voice_similarity.cosine(np.array([1.0, 2.0]), np.array([1.0, 2.0])) == pytest.approx(1.0)

    def test_orthogonal_vectors_score_zero(self):
        assert voice_similarity.cosine(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(0.0)

    def test_opposite_vectors_score_minus_one(self):
        assert voice_similarity.cosine(np.array([1.0, 0.0]), np.array([-1.0, 0.0])) == pytest.approx(-1.0)

    def test_zero_vector_does_not_divide_by_zero(self):
        assert voice_similarity.cosine(np.zeros(3), np.ones(3)) == pytest.approx(0.0)

    def test_short_audio_uses_one_window_and_long_audio_at_most_six(self):
        assert voice_similarity._window_starts(5 * 16000) == [0]
        starts = voice_similarity._window_starts(200 * 16000)
        assert len(starts) == 6 and starts[0] == 0 and starts[-1] == 180 * 16000

    def test_resample_to_16k_mono(self):
        out = voice_similarity._to_16k_mono(np.ones((24000, 2), dtype=np.float32), 24000)
        assert out.ndim == 1 and abs(len(out) - 16000) <= 1


class TestVoiceMode:

    def test_outlier_chunk_is_flagged(self, fake_model, narrator):
        fake_model.sims = [0.2]
        verdict = _verifier(narrator).check(_TEXT, _wav(), 4.5, device="cpu")
        assert not verdict.ok and "voice" in verdict.reason and verdict.score > 0

    def test_similar_chunk_is_accepted(self, fake_model, narrator):
        fake_model.sims = [0.8]
        assert _verifier(narrator).check(_TEXT, _wav(), 4.5, device="cpu").ok

    def test_voice_check_works_with_the_other_checks_off(self, fake_model, narrator):
        fake_model.sims = [0.1]
        verifier = _verifier(narrator, mode="off")
        assert verifier.enabled
        assert not verifier.check(_TEXT, _wav(), 4.5, device="cpu").ok

    def test_outlier_is_retried_like_a_whisper_failure(self, fake_model, narrator):
        fake_model.sims = [0.2, 0.3, 0.9]
        good, bad = _wav(4.5, 0.2), _wav(4.5, 0.21)
        takes = [(bad, 4.5), (good, 4.5)]

        class _Provider:
            config = None
            calls = 0

            def synthesize(self, text, voice_ref, return_bytes=True):
                self.calls += 1
                return takes.pop(0)

        provider = _Provider()
        audio, _, flag = _verify_and_repair(
            provider, _verifier(narrator), 0, _TEXT, _wav(), 4.5, b"",
            SimpleNamespace(verify_max_retries=2, seed=-1), CancelToken(), "cpu",
        )
        assert provider.calls == 2 and flag is None and audio == good

    def test_chunk_that_never_matches_keeps_the_best_take_and_flags(self, fake_model, narrator):
        fake_model.sims = [0.1, 0.4, 0.3]
        takes = [(_wav(4.5, 0.21), 4.5), (_wav(4.5, 0.22), 4.5)]

        class _Provider:
            config = None

            def synthesize(self, text, voice_ref, return_bytes=True):
                return takes.pop(0)

        _, _, flag = _verify_and_repair(
            _Provider(), _verifier(narrator), 0, _TEXT, _wav(), 4.5, b"",
            SimpleNamespace(verify_max_retries=2, seed=-1), CancelToken(), "cpu",
        )
        assert flag and "voice" in flag

    def test_checker_error_accepts_the_chunk_and_logs_once(self, fake_model, narrator, caplog):
        fake_model.sims = [RuntimeError("no model")]
        verifier = _verifier(narrator)
        with caplog.at_level(logging.WARNING):
            assert verifier.check(_TEXT, _wav(), 4.5, device="cpu").ok
            assert verifier.check(_TEXT, _wav(), 4.5, device="cpu").ok
        assert sum("Voice check unavailable" in r.message for r in caplog.records) == 1

    def test_check_off_loads_no_model(self, fake_model, narrator):
        verifier = ChunkVerifier("duration", voice_file=narrator, check_voice=False)
        assert verifier.check(_TEXT, _wav(), 4.5).ok
        assert fake_model.built == 0

    def test_no_narrator_clip_skips_the_check(self, fake_model, tmp_path, caplog):
        with caplog.at_level(logging.INFO):
            verifier = ChunkVerifier("duration", voice_file=str(tmp_path / "missing.wav"), check_voice=True)
        assert verifier.check(_TEXT, _wav(), 4.5).ok
        assert fake_model.built == 0
        assert sum("Voice check skipped" in r.message for r in caplog.records) == 1

    def test_models_load_once_and_close_releases_them(self, fake_model, narrator):
        fake_model.sims = [0.8, 0.9]
        verifier = _verifier(narrator)
        verifier.check(_TEXT, _wav(), 4.5, device="cpu")
        verifier.check(_TEXT, _wav(), 4.5, device="cpu")
        assert fake_model.built == 1
        verifier.close()
        assert fake_model.closed == 1


class _WavlmFake(_FakeModel):
    """A fake that reports the WavLM backend, like the real model after the ECAPA import fails."""

    backend = voice_similarity._WAVLM_BACKEND

    def floor(self, configured):
        return voice_similarity.floor_for(self.backend, configured)


class TestModelSpecificFloor:

    def test_ecapa_uses_the_configured_floor_and_wavlm_its_own(self):
        assert voice_similarity.floor_for(voice_similarity._ECAPA_BACKEND, 0.7) == 0.7
        assert voice_similarity.floor_for(voice_similarity._WAVLM_BACKEND, 0.5) == voice_similarity._WAVLM_DEFAULT_FLOOR

    def test_a_changed_setting_applies_to_wavlm_too(self):
        # 0.7 on the ECAPA scale maps to 0.86 + 0.2 * 0.28 = 0.916 on WavLM's.
        assert abs(voice_similarity.floor_for(voice_similarity._WAVLM_BACKEND, 0.7) - 0.916) < 1e-9
        assert voice_similarity.floor_for(voice_similarity._WAVLM_BACKEND, 1.0) == 1.0
        assert voice_similarity.floor_for(voice_similarity._ECAPA_BACKEND, 0.5) == 0.5

    def test_loaded_model_reports_and_logs_its_floor(self, monkeypatch, caplog):
        model = voice_similarity.VoiceSimilarity()
        monkeypatch.setattr(model, "_load", lambda: setattr(model, "backend", voice_similarity._WAVLM_BACKEND))
        with caplog.at_level(logging.INFO):
            assert model.floor(0.5) == voice_similarity._WAVLM_DEFAULT_FLOOR
        assert any(voice_similarity._WAVLM_BACKEND in r.message and "0.86" in r.message and "default" in r.message for r in caplog.records)

    def test_wavlm_score_between_the_two_floors_is_flagged_with_the_wavlm_floor(self, monkeypatch, narrator):
        _WavlmFake.built = _WavlmFake.closed = 0
        _WavlmFake.sims = [0.7]   # fine on the ECAPA scale (0.5), too low for WavLM
        monkeypatch.setattr(voice_similarity, "VoiceSimilarity", _WavlmFake)
        verdict = _verifier(narrator).check(_TEXT, _wav(), 4.5, device="cpu")
        assert not verdict.ok and "floor 0.86" in verdict.reason

    def test_speechbrain_is_a_real_requirement(self):
        with open(os.path.join(_ROOT, "requirements.txt"), encoding="utf-8") as fh:
            lines = [ln.split("#")[0].strip() for ln in fh]
        assert any(ln.startswith("speechbrain") for ln in lines)


class TestConfig:

    def test_defaults_and_validation(self):
        cfg = AudiobookConfig()
        assert cfg.verify_voice is False and 0.0 < cfg.verify_min_voice_similarity < 1.0
        validate(cfg)

    def test_similarity_floor_out_of_range_is_rejected(self):
        with pytest.raises(ValueError):
            validate(AudiobookConfig(verify_min_voice_similarity=2.0))


class TestShortChunks:

    def test_chunk_under_two_seconds_skips_the_voice_check_and_passes(self, fake_model, narrator):
        fake_model.sims = [0.1]   # would be flagged if scored
        verdict = _verifier(narrator, mode="off").check("No.", _wav(1.0), 1.0, device="cpu")
        assert verdict.ok and fake_model.built == 0

    def test_chunk_of_two_seconds_is_still_checked(self, fake_model, narrator):
        fake_model.sims = [0.1]
        assert not _verifier(narrator, mode="off").check(_TEXT, _wav(2.5), 2.5, device="cpu").ok


class TestPinnedRevisions:
    def test_wavlm_loads_the_pinned_commit(self, monkeypatch):
        import sys
        import types
        calls = []

        class _Loaded:
            def to(self, _device):
                return self

            def eval(self):
                return self

        def loader(source, **kwargs):
            calls.append((source, kwargs))
            return _Loaded()

        fake = types.SimpleNamespace(
            AutoFeatureExtractor=types.SimpleNamespace(from_pretrained=loader),
            WavLMForXVector=types.SimpleNamespace(from_pretrained=loader),
        )
        monkeypatch.setitem(sys.modules, "transformers", fake)
        voice_similarity.VoiceSimilarity()._load_wavlm()
        assert calls == [(voice_similarity._WAVLM_SOURCE, {"revision": voice_similarity._WAVLM_REVISION})] * 2

    def test_ecapa_loads_the_pinned_commit(self, monkeypatch):
        import sys
        import types
        seen = {}

        class _Classifier:
            @classmethod
            def from_hparams(cls, **kwargs):
                seen.update(kwargs)
                return object()

        speaker = types.ModuleType("speechbrain.inference.speaker")
        speaker.EncoderClassifier = _Classifier
        fetching = types.ModuleType("speechbrain.utils.fetching")
        fetching.FetchConfig = lambda **kw: kw
        for name, mod in {"speechbrain": types.ModuleType("speechbrain"),
                          "speechbrain.inference": types.ModuleType("speechbrain.inference"),
                          "speechbrain.inference.speaker": speaker,
                          "speechbrain.utils": types.ModuleType("speechbrain.utils"),
                          "speechbrain.utils.fetching": fetching}.items():
            monkeypatch.setitem(sys.modules, name, mod)
        voice_similarity.VoiceSimilarity()._load_ecapa()
        assert seen["source"] == voice_similarity._ECAPA_SOURCE
        assert seen["fetch_config"] == {"revision": voice_similarity._ECAPA_REVISION}
