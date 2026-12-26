"""
test_voxcpm_provider.py
=======================
VoxCPM2 provider against a fake ``voxcpm`` package (mirrors voxcpm 2.0.3
``core.py``: ``VoxCPM.from_pretrained`` / ``generate`` / ``tts_model.sample_rate``).
No network, GPU or weights.
"""
from __future__ import annotations

import io
import json
import os
import sys
import types

import numpy as np
import pytest
import soundfile as sf

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from audiobook_factory.narration_delivery import delivery_scope
from audiobook_factory.pipeline import AudiobookConfig
from audiobook_factory.tts_providers import get_tts_provider
from audiobook_factory.tts_providers.registry import canonical_name
from audiobook_factory.tts_providers.voxcpm_provider import _REVISION


def _voice() -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, (0.2 * np.sin(np.linspace(0, 300, 22050))).astype(np.float32), 22050, format="WAV")
    return buffer.getvalue()


class _FakeVoxCPM:
    instances: list["_FakeVoxCPM"] = []

    def __init__(self, path, **kwargs):
        self.path, self.kwargs, self.requests = path, kwargs, []
        with open(os.path.join(path, "config.json"), encoding="utf-8") as fh:
            self.loaded_dtype = json.load(fh)["dtype"]
        self.weights_present = os.path.exists(os.path.join(path, "model.safetensors"))
        self.tts_model = types.SimpleNamespace(sample_rate=48000)

    @classmethod
    def from_pretrained(cls, hf_model_id, load_denoiser=True, optimize=True, device=None, **kwargs):
        model = cls(hf_model_id, load_denoiser=load_denoiser, optimize=optimize, device=device)
        cls.instances.append(model)
        return model

    def generate(self, text, **kwargs):
        self.requests.append({"text": text, **kwargs})
        return np.full(48000, 0.1, dtype=np.float32)


_SNAPSHOT_KWARGS: list[dict] = []


@pytest.fixture
def voxcpm(monkeypatch, tmp_path):
    import huggingface_hub

    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "config.json").write_text(json.dumps({"architecture": "voxcpm2", "dtype": "bfloat16"}))
    (snapshot / "model.safetensors").write_bytes(b"weights")
    asked = []
    _SNAPSHOT_KWARGS.clear()
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo_id, **kw: asked.append(repo_id) or _SNAPSHOT_KWARGS.append(kw) or str(snapshot))
    module = types.ModuleType("voxcpm")
    module.VoxCPM = _FakeVoxCPM
    monkeypatch.setitem(sys.modules, "voxcpm", module)
    _FakeVoxCPM.instances = []
    return asked


def _provider(**settings):
    return get_tts_provider("voxcpm", AudiobookConfig(**settings), device="cpu")


class TestVoxCPM:

    def test_registered_with_aliases(self):
        assert canonical_name("voxcpm") == canonical_name("VoxCPM2") == "voxcpm"
        info = get_tts_provider("voxcpm", AudiobookConfig(), device="cpu").info()
        assert info.license == "Apache-2.0" and info.commercial_use and info.native_sample_rate == 48000 and info.min_vram_gb == 12.0
        assert info.supports_voice_clone and not info.supports_voice_preset and info.transcript == "optional"

    def test_weights_are_downloaded_at_the_pinned_revision(self, voxcpm):
        _provider().ensure_ready()
        assert voxcpm == ["openbmb/VoxCPM2"] and _SNAPSHOT_KWARGS[0]["revision"] == _REVISION

    def test_returns_48k_audio(self, voxcpm):
        audio, duration = _provider().synthesize("Some text.", _voice(), return_bytes=True)
        assert duration == pytest.approx(1.0) and sf.info(io.BytesIO(audio)).samplerate == 48000
        assert voxcpm == ["openbmb/VoxCPM2"]

    def test_loads_float32_by_default_without_denoiser_or_compile(self, voxcpm):
        _provider().synthesize("Text.", _voice(), return_bytes=True)
        model = _FakeVoxCPM.instances[-1]
        assert model.loaded_dtype == "float32" and model.weights_present
        assert model.kwargs["load_denoiser"] is False and model.kwargs["optimize"] is False

    def test_dtype_override_and_option_and_unknown_value(self, voxcpm):
        # The pipeline passes its device-wide hint (float16 on a T4): the dtype option decides instead.
        get_tts_provider("voxcpm", AudiobookConfig(), device="cpu", dtype_override="float16").synthesize(
            "Text.", _voice(), return_bytes=True)
        assert _FakeVoxCPM.instances[-1].loaded_dtype == "float32"
        _provider(tts_options={"dtype": "bfloat16"}).synthesize("Text.", _voice(), return_bytes=True)
        assert _FakeVoxCPM.instances[-1].loaded_dtype == "bfloat16"
        _provider(tts_options={"dtype": "int4"}).synthesize("Text.", _voice(), return_bytes=True)
        assert _FakeVoxCPM.instances[-1].loaded_dtype == "float32"

    def test_changed_dtype_option_reloads_the_model(self, voxcpm):
        provider = _provider()
        provider.synthesize("One.", _voice(), return_bytes=True)
        provider.config = AudiobookConfig(tts_options={"dtype": "float16"})
        provider.synthesize("Two.", _voice(), return_bytes=True)
        assert [m.loaded_dtype for m in _FakeVoxCPM.instances] == ["float32", "float16"]

    def test_clip_alone_is_a_reference(self, voxcpm):
        _provider().synthesize("Text.", _voice(), return_bytes=True)
        request = _FakeVoxCPM.instances[-1].requests[-1]
        assert request["reference_wav_path"] and "prompt_text" not in request and "seed" not in request
        assert request["cfg_value"] == 2.0 and request["inference_timesteps"] == 10

    def test_transcript_adds_continuation_prompt(self, voxcpm):
        _provider(voice_transcript="Reference words.", seed=7).synthesize("Text.", _voice(), return_bytes=True)
        request = _FakeVoxCPM.instances[-1].requests[-1]
        assert request["prompt_text"] == "Reference words." and request["prompt_wav_path"] == request["reference_wav_path"]
        assert request["seed"] == 7

    def test_cleanup_removes_patched_snapshot_and_reload_works(self, voxcpm):
        provider = _provider()
        provider.synthesize("One.", _voice(), return_bytes=True)
        folder = _FakeVoxCPM.instances[-1].path
        assert os.path.isdir(folder)
        provider.cleanup()
        assert not os.path.exists(folder)
        provider.synthesize("Two.", _voice(), return_bytes=True)
        assert len(_FakeVoxCPM.instances) == 2

    def test_missing_package_points_to_the_installer(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "voxcpm", None)
        with pytest.raises(RuntimeError, match="engine_envs install voxcpm"):
            _provider().synthesize("Text.", _voice(), return_bytes=True)


_DIRECTED = {"dialogue_delivery": "directed"}


class TestDialogueDelivery:

    def _spoken(self, directions, text="Stop there.", **settings):
        with delivery_scope(directions):
            _provider(**settings).synthesize(text, _voice(), return_bytes=True)
        return _FakeVoxCPM.instances[-1].requests[-1]

    @pytest.mark.parametrize("style,prefix", [
        ("neutral", ""), ("soft", "(softer, quieter voice)"), ("tense", "(tense, restrained tone)"),
        ("angry", "(angry, firm tone)"), ("projected", "(louder, projected voice)"),
    ])
    def test_each_style_without_a_transcript(self, voxcpm, style, prefix):
        assert self._spoken(style, tts_options=_DIRECTED)["text"] == prefix + "Stop there."

    def test_off_non_english_and_uncued_lines_are_unchanged(self, voxcpm):
        assert self._spoken("angry")["text"] == "Stop there."
        assert self._spoken("angry", language="German", tts_options=_DIRECTED)["text"] == "Stop there."
        assert self._spoken(None, tts_options=_DIRECTED)["text"] == "Stop there."

    def test_nothing_is_added_beside_a_transcript(self, voxcpm):
        request = self._spoken("angry", voice_transcript="Hello.", tts_options=_DIRECTED)
        assert request["text"] == "Stop there." and request["prompt_text"] == "Hello."
