"""
test_kitten_provider.py
=======================
Kitten TTS 2 against a fake ``kittenml`` package: the 1.7B model (preset voice
or cloned clip, transcript optional, seed, normaliser) and the small models.
The real models are never loaded.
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
from audiobook_factory.pipeline import AudiobookConfig
from audiobook_factory.tts_providers import get_tts_provider
from audiobook_factory.tts_providers.registry import canonical_name


def _voice(seconds: float = 8.0, rate: int = 16000) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, (0.2 * np.sin(np.linspace(0, 300, int(rate * seconds)))).astype(np.float32), rate, format="WAV")
    return buffer.getvalue()


class _FakeKitten:
    """Stands in for ``kittenml.KittenTTS``."""

    instances: list["_FakeKitten"] = []
    sample_rate = 24000

    def __init__(self, model_id, **kwargs):
        self.model_id, self.kwargs, self.requests = model_id, kwargs, []
        self.languages = ["en", "de"]
        self.available_voices = {"en": ["Eleanor", "Ruth"], "de": ["Anna", "Paul"]}
        type(self).instances.append(self)

    def generate(self, text, **kwargs):
        self.requests.append({"text": text, **kwargs})
        return np.full(24000, 0.1, dtype=np.float32)


_SNAPSHOT_CALLS: list[dict] = []


@pytest.fixture
def kitten(monkeypatch):
    module = types.ModuleType("kittenml")
    module.KittenTTS = _FakeKitten
    _FakeKitten.instances = []
    monkeypatch.setitem(sys.modules, "kittenml", module)
    hub = types.ModuleType("huggingface_hub")
    _SNAPSHOT_CALLS.clear()

    def snapshot_download(**kwargs):
        _SNAPSHOT_CALLS.append(kwargs)
        return "/snap/" + kwargs["repo_id"]

    hub.snapshot_download = snapshot_download
    hub.hf_hub_download = _fake_config_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    get_model = types.ModuleType("kittenml.get_model")
    get_model._kitten2_files = lambda config: ["config.json", config["lm_packed"], "lm/*.json"]
    monkeypatch.setitem(sys.modules, "kittenml.get_model", get_model)
    _VOCODER_CALLS.clear()
    package = types.ModuleType("kittenml.kittentts2")
    vocoder = types.ModuleType("kittenml.kittentts2.vocoder")
    vocoder.hf_hub_download = lambda *args, **kwargs: _VOCODER_CALLS.append(kwargs) or "/weights"
    package.vocoder = vocoder
    monkeypatch.setitem(sys.modules, "kittenml.kittentts2", package)
    monkeypatch.setitem(sys.modules, "kittenml.kittentts2.vocoder", vocoder)
    return vocoder


_VOCODER_CALLS: list[dict] = []


_CONFIG_DIR: list[str] = []


def _fake_config_download(repo_id, filename, revision=None):
    import json
    import tempfile

    folder = tempfile.mkdtemp()
    _CONFIG_DIR.append(folder)
    path = os.path.join(folder, filename)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"lm_packed": "lm/model-ternary.safetensors"}, fh)
    return path


def _kitten(device="cpu", **settings):
    return get_tts_provider("kitten", AudiobookConfig(**settings), device=device)


class TestKittenInfo:

    def test_registered_with_aliases(self):
        assert canonical_name("kitten") == canonical_name("kitten-tts-2") == "kitten"

    def test_licence_is_stated_exactly(self):
        info = _kitten().info()
        assert "Stellon Labs Community License" in info.license
        assert "USD 1M" in info.license and "attribution" in info.license
        assert "disputed" in info.description
        assert info.default_model == "KittenML/kitten-tts-2" and info.native_sample_rate == 24000

    def test_clones_with_an_optional_transcript(self):
        info = _kitten().info()
        assert (info.supports_voice_clone, info.transcript, info.supports_seed) == (True, "optional", True)

    def test_runs_in_a_python_3_12_environment(self):
        assert engine_envs.SETUPS["kitten"].python == "3.12"
        assert engine_envs.SETUPS["kitten"].requirements == "requirements/tts-kitten.txt"
        assert engine_envs.SETUPS["pocket"].python == ""


class TestKittenLarge:

    def test_default_model_loads_on_the_given_device(self, kitten):
        _kitten(device="cuda:1").ensure_ready()
        model = _FakeKitten.instances[0]
        assert model.model_id == "/snap/KittenML/kitten-tts-2" and model.kwargs == {"device": "cuda:1"}
        assert _SNAPSHOT_CALLS[0]["repo_id"] == "KittenML/kitten-tts-2"
        assert _SNAPSHOT_CALLS[0]["revision"] == "c93cb7c271baa51d9ae8204d5277988906f235a2"
        # only the packed weights kittenml would fetch, not the 3.5 GB bf16 copy or the llama.cpp bundle
        assert _SNAPSHOT_CALLS[0]["allow_patterns"] == ["config.json", "lm/model-ternary.safetensors", "lm/*.json"]

    def test_vocoder_weights_kittenml_fetches_come_from_the_pinned_revision(self, kitten):
        _kitten().ensure_ready()
        _kitten().ensure_ready()   # a second instance does not wrap the download twice
        kitten.hf_hub_download(repo_id="ResembleAI/chatterbox-turbo", filename="s3gen_meanflow.safetensors",
                               cache_dir=None)
        kitten.hf_hub_download(repo_id="other/repo", filename="x")
        assert _VOCODER_CALLS[0]["revision"] == "749d1c1a46eb10492095d68fbcf55691ccf137cd"
        assert "revision" not in _VOCODER_CALLS[1] and len(_VOCODER_CALLS) == 2

    def test_clip_is_cloned_with_its_transcript(self, kitten):
        provider = _kitten(voice_transcript="Reference words.", seed=7)
        audio, duration = provider.synthesize("Hello.", _voice(), return_bytes=True)
        request = _FakeKitten.instances[0].requests[0]
        assert duration == pytest.approx(1.0) and sf.info(io.BytesIO(audio)).samplerate == 24000
        assert request["reference"].endswith(".wav") and request["reference_text"] == "Reference words."
        assert "voice" not in request and request["advanced"] == {"seed": 7} and request["normalize"] is True

    def test_no_transcript_leaves_it_to_upstream(self, kitten):
        _kitten().synthesize("Hello.", _voice(), return_bytes=True)
        request = _FakeKitten.instances[0].requests[0]
        assert "reference_text" not in request and "advanced" not in request

    @pytest.mark.parametrize("seconds", [2.0, 45.0])
    def test_clips_outside_five_to_thirty_seconds_are_refused(self, kitten, seconds):
        with pytest.raises(RuntimeError, match="5-30 s"):
            _kitten().synthesize("Hello.", _voice(seconds), return_bytes=True)

    def test_builtin_voice_is_used_without_a_clip(self, kitten):
        _kitten(tts_timbre="luna").synthesize("Hello.", b"", return_bytes=True)
        request = _FakeKitten.instances[0].requests[0]
        assert request["voice"] == "Luna" and "reference" not in request

    def test_unknown_speaker_falls_back_to_the_default_voice(self, kitten):
        _kitten(tts_timbre="Ryan").synthesize("Hello.", b"", return_bytes=True)
        assert _FakeKitten.instances[0].requests[0]["voice"] == "Bella"

    def test_other_languages_use_their_voice_and_skip_the_normaliser(self, kitten):
        _kitten(language="German", tts_timbre="").synthesize("Guten Morgen.", b"", return_bytes=True)
        request = _FakeKitten.instances[0].requests[0]
        assert request["voice"] == "German" and request["normalize"] is False

    def test_english_voice_on_another_language_uses_that_languages_voice(self, kitten, caplog):
        # The UI always fills the speaker with the first preset (Bella), an English voice.
        with caplog.at_level("WARNING"):
            _kitten(language="German", tts_timbre="Bella").synthesize("Guten Morgen.", b"", return_bytes=True)
        assert _FakeKitten.instances[0].requests[0]["voice"] == "German" and "English voice" in caplog.text
        _kitten(language="German", tts_timbre="spanish").synthesize("Hola.", b"", return_bytes=True)
        assert _FakeKitten.instances[1].requests[0]["voice"] == "Spanish"   # a language voice is the user's call

    def test_unsupported_language_is_refused(self, kitten):
        with pytest.raises(RuntimeError, match="does not speak"):
            _kitten(language="Klingon").synthesize("Hello.", b"", return_bytes=True)

    def test_missing_package_gives_the_install_command(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "kittenml", None)
        with pytest.raises(RuntimeError, match="engine_envs install kitten"):
            _kitten().ensure_ready()


class TestKittenSmall:

    def test_mini_on_gpu_uses_torch_and_takes_a_voice_and_language(self, kitten):
        provider = _kitten(device="cuda:0", tts_model_name="KittenML/kitten-tts-2-mini",
                           tts_timbre="ruth", language="English")
        provider.synthesize("Hello.", b"", return_bytes=True)
        model = _FakeKitten.instances[0]
        assert model.kwargs == {"device": "cuda:0", "backend": "torch"}
        assert model.requests[0] == {"text": "Hello.", "language": "en", "voice": "Ruth"}

    def test_cpu_uses_the_default_onnx_backend(self, kitten):
        _kitten(tts_model_name="KittenML/kitten-tts-2-nano").ensure_ready()
        assert _FakeKitten.instances[0].kwargs == {"device": "cpu"}

    def test_language_the_model_lacks_is_refused(self, kitten):
        provider = _kitten(tts_model_name="KittenML/kitten-tts-2-pico", language="Russian")
        with pytest.raises(RuntimeError, match="does not speak ru"):
            provider.synthesize("Text.", b"", return_bytes=True)

    def test_cleanup_releases_the_model(self, kitten):
        provider = _kitten()
        provider.ensure_ready()
        provider.cleanup()
        assert provider.is_ready is False
