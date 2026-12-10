"""
test_pocket_provider.py
=======================
Pocket TTS against a fake ``pocket_tts`` package: how the provider loads the
model, picks a voice (clip or built-in), falls back without voice cloning and
labels the preset voices. The real model is never loaded.
"""

from __future__ import annotations

import io
import os
import sys
import types

import numpy as np
import pytest
import soundfile as sf
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from audiobook_factory.pipeline import AudiobookConfig
from audiobook_factory.tts_providers import get_tts_provider
from audiobook_factory.tts_providers.registry import canonical_name


def _voice(seconds: float = 2.0, rate: int = 22050) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, (0.2 * np.sin(np.linspace(0, 300, int(rate * seconds)))).astype(np.float32), rate, format="WAV")
    return buffer.getvalue()


class _FakePocketModel:
    """Stands in for ``pocket_tts.TTSModel``."""

    loaded: list["_FakePocketModel"] = []
    cloning: bool = True

    def __init__(self, language):
        self.language, self.has_voice_cloning, self.sample_rate = language, type(self).cloning, 24000
        self.moved_to, self.prompts, self.generated = None, [], []

    @classmethod
    def load_model(cls, language=None, **kwargs):
        model = cls(language)
        cls.loaded.append(model)
        return model

    def to(self, device):
        self.moved_to = device
        return self

    def get_state_for_audio_prompt(self, source, truncate=False):
        self.prompts.append((source, truncate))
        return {"source": source}

    def generate_audio(self, state, text, **kwargs):
        self.generated.append((state["source"], text))
        return torch.full((24000,), 0.1)


@pytest.fixture
def pocket(monkeypatch):
    module = types.ModuleType("pocket_tts")
    module.TTSModel = _FakePocketModel
    _FakePocketModel.loaded, _FakePocketModel.cloning = [], True
    monkeypatch.setitem(sys.modules, "pocket_tts", module)


def _pocket(device="cpu", **settings):
    return get_tts_provider("pocket", AudiobookConfig(**settings), device=device)


class TestPocketInfo:

    def test_registered_with_aliases(self):
        assert canonical_name("pocket") == canonical_name("pocket-tts") == "pocket"

    def test_clones_without_a_transcript_and_has_builtin_voices(self):
        info = _pocket().info()
        assert (info.supports_voice_clone, info.transcript) == (True, "unused")
        assert len(info.preset_voices) >= 26
        assert info.license.startswith("CC-BY-4.0") and "Kyutai" in info.description

    def test_licence_caveats_are_in_the_speaker_list(self):
        voices = _pocket().info().preset_voices
        assert "cosette (Non-commercial use only)" in voices and "jean (Non-commercial use only)" in voices
        for name in ("giovanni", "lola", "juergen", "rafael"):
            assert f"{name} (licence unknown)" in voices
        assert "alba" in voices and "estelle" in voices


class TestPocket:

    def test_clone_from_the_clip_returns_24k_audio(self, pocket):
        provider = _pocket()
        audio, duration = provider.synthesize("Some text.", _voice(), return_bytes=True)
        assert duration == pytest.approx(1.0) and sf.info(io.BytesIO(audio)).samplerate == 24000
        model = _FakePocketModel.loaded[0]
        assert model.language == "english" and model.moved_to is None
        assert model.prompts[0][0].endswith(".wav") and model.prompts[0][1] is True

    def test_the_clip_is_conditioned_once(self, pocket):
        provider, voice = _pocket(), _voice()
        for text in ("One.", "Two."):
            provider.synthesize(text, voice, return_bytes=True)
        assert len(_FakePocketModel.loaded[0].prompts) == 1 and len(_FakePocketModel.loaded[0].generated) == 2

    def test_gpu_device_moves_the_model(self, pocket):
        _pocket(device="cuda:1").ensure_ready()
        assert _FakePocketModel.loaded[0].moved_to == "cuda:1"

    def test_without_the_gated_model_a_clip_falls_back_to_a_builtin_voice(self, pocket, caplog):
        _FakePocketModel.cloning = False
        provider = _pocket(tts_timbre="eve")
        with caplog.at_level("WARNING"):
            provider.synthesize("Text.", _voice(), return_bytes=True)
        assert _FakePocketModel.loaded[0].generated[0][0] == "eve"
        assert "built-in voices only" in caplog.text and "unavailable" in caplog.text
        assert "set HF_TOKEN; using a built-in voice" in caplog.text

    def test_speaker_label_with_a_licence_note_picks_the_voice(self, pocket):
        _pocket(tts_timbre="cosette (Non-commercial use only)").synthesize("Text.", b"", return_bytes=True)
        assert _FakePocketModel.loaded[0].generated[0][0] == "cosette"

    def test_foreign_or_missing_speaker_uses_the_default(self, pocket):
        _pocket(tts_timbre="Ryan").synthesize("Text.", b"", return_bytes=True)
        _pocket(tts_timbre="").synthesize("Text.", b"", return_bytes=True)
        assert [m.generated[0][0] for m in _FakePocketModel.loaded] == ["alba", "alba"]

    def test_book_language_selects_the_language_model(self, pocket):
        _pocket(language="German").synthesize("Text.", b"", return_bytes=True)
        assert _FakePocketModel.loaded[0].language == "german"

    def test_unsupported_language_is_refused(self, pocket):
        with pytest.raises(RuntimeError, match="does not speak"):
            _pocket(language="Tamil").synthesize("Text.", _voice(), return_bytes=True)

    def test_missing_package_gives_the_install_command(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "pocket_tts", None)
        with pytest.raises(RuntimeError, match="engine_envs install pocket"):
            _pocket().ensure_ready()

    def test_cleanup_releases_the_model(self, pocket):
        provider = _pocket()
        provider.ensure_ready()
        provider.cleanup()
        assert provider.is_ready is False
