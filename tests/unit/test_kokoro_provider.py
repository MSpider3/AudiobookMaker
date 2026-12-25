"""
test_kokoro_provider.py
=======================
Kokoro-82M against a fake ``kokoro`` package: language and voice mapping, the
shared model, speed, the declared sample rate and the labels. The real model
is never loaded.
"""

from __future__ import annotations

import io
import os
import sys
import types

import numpy as np
import pytest
import soundfile as sf

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from audiobook_factory import engine_envs
from audiobook_factory.narration_delivery import delivery_scope
from audiobook_factory.pipeline import AudiobookConfig
from audiobook_factory.tts_providers import get_tts_provider
from audiobook_factory.tts_providers.kokoro_provider import _REVISION
from audiobook_factory.tts_providers.registry import canonical_name


class _FakeModel:
    """Stands in for ``kokoro.KModel``."""

    instances: list["_FakeModel"] = []

    def __init__(self, repo_id=None, config=None, model=None):
        self.repo_id, self.config, self.model = repo_id, config, model
        self.moved_to, self.evaluated = None, False
        type(self).instances.append(self)

    def to(self, device):
        self.moved_to = device
        return self

    def eval(self):
        self.evaluated = True
        return self


class _FakePipeline:
    """Stands in for ``kokoro.KPipeline``: two sentence groups of half a second each."""

    instances: list["_FakePipeline"] = []

    def __init__(self, lang_code, repo_id=None, model=None):
        self.lang_code, self.repo_id, self.model, self.calls = lang_code, repo_id, model, []
        type(self).instances.append(self)

    def __call__(self, text, voice=None, speed=1, split_pattern=r"\n+"):
        self.calls.append({"text": text, "voice": voice, "speed": speed})
        for _ in range(2):
            yield types.SimpleNamespace(audio=np.full(12000, 0.1, dtype=np.float32))
        yield types.SimpleNamespace(audio=None)   # a quiet result is skipped


_SNAPSHOT_CALLS: list[dict] = []


@pytest.fixture
def kokoro(monkeypatch):
    module = types.ModuleType("kokoro")
    module.KModel, module.KPipeline = _FakeModel, _FakePipeline
    _FakeModel.instances, _FakePipeline.instances = [], []
    monkeypatch.setitem(sys.modules, "kokoro", module)
    hub = types.ModuleType("huggingface_hub")
    _SNAPSHOT_CALLS.clear()

    def snapshot_download(**kwargs):
        _SNAPSHOT_CALLS.append(kwargs)
        return "/snap"

    hub.snapshot_download = snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)


def _kokoro(device="cpu", **settings):
    return get_tts_provider("kokoro", AudiobookConfig(**settings), device=device)


class TestKokoroInfo:

    def test_registered_with_aliases(self):
        assert canonical_name("kokoro") == canonical_name("Kokoro-82M") == "kokoro"

    def test_built_in_voices_no_cloning(self):
        info = _kokoro().info()
        assert info.supports_voice_clone is False and info.transcript == "unused"
        assert info.description.startswith("Built-in voices, no cloning")
        assert info.supports_speed and info.native_sample_rate == 24000

    def test_licence_and_commercial_flag(self):
        info = _kokoro().info()
        assert info.license == "Apache-2.0" and info.commercial_use is True

    def test_presets_cover_each_language_without_japanese(self):
        voices = _kokoro().info().preset_voices
        assert len(voices) == 49 and len(set(voices)) == 49
        assert {v[0] for v in voices} == set("abefhipz")   # no "j"
        assert "af_heart" in voices and "zm_yunxi" in voices

    def test_runs_in_a_python_3_12_environment(self):
        setup = engine_envs.SETUPS["kokoro"]
        assert setup.python == "3.12" and setup.requirements == "requirements/tts-kokoro.txt"
        with open(os.path.join(_ROOT, setup.requirements), encoding="utf-8") as fh:
            assert "kokoro==0.9.4" in fh.read()

    def test_install_notes_name_espeak_ng(self):
        assert "espeak-ng" in _kokoro().info().install_notes


class TestKokoroSynthesis:

    def test_english_voice_uses_the_american_pipeline_and_declares_24_khz(self, kokoro):
        audio, duration = _kokoro(tts_timbre="af_heart", speed=1.25).synthesize("Hello.", b"", return_bytes=True)
        pipeline = _FakePipeline.instances[0]
        assert pipeline.lang_code == "a" and pipeline.repo_id == "hexgrad/Kokoro-82M"
        assert pipeline.calls == [{"text": "Hello.", "voice": "/snap/voices/af_heart.pt", "speed": 1.25}]
        assert duration == pytest.approx(1.0) and sf.info(io.BytesIO(audio)).samplerate == 24000

    def test_weights_come_from_the_pinned_revision(self, kokoro):
        _kokoro(tts_timbre="af_heart").synthesize("Hello.", b"", return_bytes=True)
        assert _SNAPSHOT_CALLS[0]["revision"] == _REVISION and _SNAPSHOT_CALLS[0]["repo_id"] == "hexgrad/Kokoro-82M"
        model = _FakeModel.instances[0]
        assert model.config == "/snap/config.json" and model.model == "/snap/kokoro-v1_0.pth"

    def test_british_voice_uses_the_british_pipeline(self, kokoro):
        _kokoro(tts_timbre="BF_Emma").synthesize("Hello.", b"", return_bytes=True)
        assert _FakePipeline.instances[0].lang_code == "b"
        assert _FakePipeline.instances[0].calls[0]["voice"] == "/snap/voices/bf_emma.pt"

    def test_book_language_picks_the_voice_language(self, kokoro):
        _kokoro(language="Italian", tts_timbre="if_sara").synthesize("Ciao.", b"", return_bytes=True)
        assert _FakePipeline.instances[0].lang_code == "i"

    def test_voice_of_another_language_falls_back_with_a_warning(self, kokoro, caplog):
        with caplog.at_level("WARNING"):
            _kokoro(language="French", tts_timbre="af_heart").synthesize("Bonjour.", b"", return_bytes=True)
        assert _FakePipeline.instances[0].lang_code == "f" and _FakePipeline.instances[0].calls[0]["voice"] == "/snap/voices/ff_siwis.pt"
        assert "not a voice of this book's language" in caplog.text

    def test_unset_speaker_uses_the_first_voice_of_the_language(self, kokoro, caplog):
        with caplog.at_level("WARNING"):
            _kokoro(language="Hindi", tts_timbre="").synthesize("Namaste.", b"", return_bytes=True)
        assert _FakePipeline.instances[0].calls[0]["voice"] == "/snap/voices/hf_alpha.pt"
        assert "not a voice" not in caplog.text   # no voice chosen is not a mistake

    def test_unsupported_language_is_refused(self, kokoro):
        with pytest.raises(RuntimeError, match="does not speak German"):
            _kokoro(language="German").synthesize("Hallo.", b"", return_bytes=True)

    def test_one_model_is_shared_by_all_pipelines_and_moved_to_the_device(self, kokoro):
        provider = _kokoro(device="cuda:1", tts_timbre="af_heart")
        provider.synthesize("One.", b"", return_bytes=True)
        provider.config = AudiobookConfig(tts_timbre="bm_george")
        provider.synthesize("Two.", b"", return_bytes=True)
        assert len(_FakeModel.instances) == 1 and _FakeModel.instances[0].moved_to == "cuda:1"
        assert _FakeModel.instances[0].evaluated
        assert [p.lang_code for p in _FakePipeline.instances] == ["a", "b"]
        assert all(p.model is _FakeModel.instances[0] for p in _FakePipeline.instances)

    def test_no_audio_raises(self, kokoro, monkeypatch):
        monkeypatch.setattr(_FakePipeline, "__call__", lambda self, *a, **k: iter(()))
        with pytest.raises(RuntimeError, match="no audio"):
            _kokoro().synthesize("Hello.", b"", return_bytes=True)

    def test_missing_package_gives_the_install_command(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "kokoro", None)
        with pytest.raises(RuntimeError, match="engine_envs install kokoro"):
            _kokoro().ensure_ready()

    def test_cleanup_releases_the_model(self, kokoro):
        provider = _kokoro()
        provider.ensure_ready()
        assert provider.is_ready
        provider.cleanup()
        assert provider.is_ready is False


class TestDialogueDelivery:

    def _speed(self, directions, **settings):
        with delivery_scope(directions):
            _kokoro(**settings).synthesize("Stop there.", None, return_bytes=True)
        return _FakePipeline.instances[-1].calls[-1]["speed"]

    @pytest.mark.parametrize("style,pace", [
        ("neutral", 1.0), ("soft", 0.95), ("tense", 1.04), ("angry", 1.04), ("projected", 1.0), (None, 1.0),
    ])
    def test_each_style_scales_the_chosen_speed(self, kokoro, style, pace):
        assert self._speed(style, speed=1.2, tts_options={"dialogue_delivery": "directed"}) == pytest.approx(1.2 * pace)

    def test_off_and_non_english_keep_the_chosen_speed(self, kokoro):
        assert self._speed("angry", speed=1.2) == 1.2
        directed = {"dialogue_delivery": "directed"}
        assert self._speed("angry", language="Hindi", tts_options=directed) == 1.0  # no cue rules
        assert self._speed("angry", language="French", tts_options=directed) == pytest.approx(1.04)
