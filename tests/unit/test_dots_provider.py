"""
test_dots_provider.py
=====================
dots.tts against a fake ``dots_tts.runtime``: no GPU, network or weights.
The fake mirrors ``DotsTtsRuntime.from_pretrained`` / ``generate`` of dots.tts 0.3.1.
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

from audiobook_factory import engine_envs
from audiobook_factory.pipeline import AudiobookConfig
from audiobook_factory.tts_providers import get_tts_provider, provider_info
from audiobook_factory.tts_providers.dots_provider import _REVISIONS


class _FakeRuntime:
    loads: list[dict] = []
    calls: list[dict] = []

    @classmethod
    def from_pretrained(cls, model_name_or_path, *, precision="bfloat16", **kwargs):
        cls.loads.append({"model": model_name_or_path, "precision": precision, **kwargs})
        return cls()

    def generate(self, **kwargs):
        type(self).calls.append(kwargs)
        return {"audio": torch.full((1, 48000), 0.1), "sample_rate": 48000}


@pytest.fixture
def dots(monkeypatch):
    runtime = types.ModuleType("dots_tts.runtime")
    runtime.DotsTtsRuntime = _FakeRuntime
    package = types.ModuleType("dots_tts")
    package.runtime = runtime
    monkeypatch.setitem(sys.modules, "dots_tts", package)
    monkeypatch.setitem(sys.modules, "dots_tts.runtime", runtime)
    _FakeRuntime.loads, _FakeRuntime.calls = [], []
    # The provider may set the KV backend variable; restore it after the test.
    monkeypatch.setenv("DOTS_TTS_DELAYED_DIT_BACKEND", "x")
    monkeypatch.delenv("DOTS_TTS_DELAYED_DIT_BACKEND")


def _voice() -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, (0.2 * np.sin(np.linspace(0, 300, 22050))).astype(np.float32), 22050, format="WAV")
    return buffer.getvalue()


def _provider(**settings):
    return get_tts_provider("dots", AudiobookConfig(**settings), device="cpu")


def test_registry_aliases_and_env_setup_point_at_the_provider():
    assert provider_info("dots-tts").name == "dots" == provider_info("dots.tts").name
    setup = engine_envs.SETUPS["dots"]
    assert setup.python == "3.12" and os.path.exists(os.path.join(_ROOT, setup.requirements))


def test_info_declares_apache_clone_with_optional_transcript():
    info = provider_info("dots")
    assert info.commercial_use and info.license == "Apache-2.0" and info.native_sample_rate == 48000
    assert info.transcript == "optional" and not info.supports_voice_preset
    assert info.default_model in info.models


def test_clone_with_transcript_passes_the_prompt_and_defaults_to_float32(dots):
    audio, seconds = _provider(voice_transcript="Reference words.").synthesize("Hello.", _voice(), return_bytes=True)
    assert seconds == pytest.approx(1.0) and isinstance(audio, bytes)
    assert _FakeRuntime.loads == [{"model": "dots-studio/dots.tts-soar", "precision": "float32",
                                   "revision": "2f9b3e18d70d670d4c701da2dc55ded5755815ce"}]
    call = _FakeRuntime.calls[0]
    assert call["text"] == "Hello." and call["prompt_text"] == "Reference words."
    assert call["num_steps"] == 10 and call["guidance_scale"] == pytest.approx(1.2)


def test_pipeline_dtype_hint_does_not_override_the_precision_option(dots):
    get_tts_provider("dots", AudiobookConfig(), device="cuda:0", dtype_override="float16").synthesize(
        "Hello.", _voice(), return_bytes=True)
    get_tts_provider("dots", AudiobookConfig(tts_options={"precision": "float16"}), device="cuda:0",
                     dtype_override="bfloat16").synthesize("Hello.", _voice(), return_bytes=True)
    assert [load["precision"] for load in _FakeRuntime.loads] == ["float32", "float16"]


def test_without_transcript_falls_back_to_x_vector_mode(dots, caplog):
    with caplog.at_level("WARNING"):
        _provider().synthesize("Hello.", _voice(), return_bytes=True)
    assert _FakeRuntime.calls[0]["prompt_text"] is None
    assert "x-vector only" in caplog.text


def test_mf_model_gets_no_sampling_overrides(dots):
    _provider(tts_model_name="dots-studio/dots.tts-mf").synthesize("Hello.", _voice(), return_bytes=True)
    call = _FakeRuntime.calls[0]
    assert "num_steps" not in call and "guidance_scale" not in call
    assert _FakeRuntime.loads[0]["model"] == "dots-studio/dots.tts-mf"


def test_foreign_model_name_falls_back_to_default(dots):
    _provider(tts_model_name="someone/else").synthesize("Hello.", _voice(), return_bytes=True)
    assert _FakeRuntime.loads[0]["model"] == "dots-studio/dots.tts-soar"


def test_model_loads_once_for_many_chunks_and_cleanup_drops_it(dots):
    provider = _provider()
    for _ in range(3):
        provider.synthesize("Hello.", _voice(), return_bytes=True)
    assert len(_FakeRuntime.loads) == 1
    provider.cleanup()
    provider.synthesize("Hello.", _voice(), return_bytes=True)
    assert len(_FakeRuntime.loads) == 2


def test_missing_package_names_the_install_command(monkeypatch):
    monkeypatch.setitem(sys.modules, "dots_tts", None)
    monkeypatch.setitem(sys.modules, "dots_tts.runtime", None)
    with pytest.raises(RuntimeError, match="engine_envs install dots"):
        _provider().synthesize("Hello.", _voice(), return_bytes=True)


def test_missing_reference_clip_is_an_error(dots):
    with pytest.raises(RuntimeError, match="reference clip"):
        _provider().synthesize("Hello.", b"", return_bytes=True)


def test_optimised_runtime_is_requested_on_cuda_only(dots):
    get_tts_provider("dots", AudiobookConfig(), device="cuda:0").synthesize("Hello.", _voice(), return_bytes=True)
    _provider().synthesize("Hello.", _voice(), return_bytes=True)
    assert _FakeRuntime.loads[0].get("optimize") is True
    assert "optimize" not in _FakeRuntime.loads[1]


def test_default_model_is_loaded_at_its_pinned_revision(dots):
    _provider().synthesize("Hello.", _voice(), return_bytes=True)
    assert _FakeRuntime.loads[0]["model"] == "dots-studio/dots.tts-soar"
    assert _FakeRuntime.loads[0]["revision"] == _REVISIONS["dots-studio/dots.tts-soar"]


def test_optimize_option_off_loads_the_plain_runtime(dots):
    get_tts_provider("dots", AudiobookConfig(tts_options={"optimize": False}), device="cuda:0").synthesize(
        "Hello.", _voice(), return_bytes=True)
    assert "optimize" not in _FakeRuntime.loads[0]


def test_failed_optimised_load_falls_back_to_the_plain_runtime(dots, monkeypatch):
    real = _FakeRuntime.from_pretrained.__func__

    def flaky(cls, model, **kwargs):
        if kwargs.get("optimize"):
            raise RuntimeError("compile failed")
        return real(cls, model, **kwargs)

    monkeypatch.setattr(_FakeRuntime, "from_pretrained", classmethod(flaky))
    provider = get_tts_provider("dots", AudiobookConfig(), device="cuda:0")
    provider.synthesize("Hello.", _voice(), return_bytes=True)
    assert [("optimize" in load) for load in _FakeRuntime.loads] == [False]
    provider.synthesize("Hello.", _voice(), return_bytes=True)
    assert len(_FakeRuntime.loads) == 1   # stays loaded, no retry of the optimised path


def test_failed_optimised_generate_reloads_plain_but_oom_is_not_masked(dots, monkeypatch):
    original = _FakeRuntime.generate
    state = {"fail": "compile error"}

    def generate(self, **kwargs):
        if state["fail"] and "optimize" in _FakeRuntime.loads[-1]:
            raise RuntimeError(state["fail"])
        return original(self, **kwargs)

    monkeypatch.setattr(_FakeRuntime, "generate", generate)
    provider = get_tts_provider("dots", AudiobookConfig(), device="cuda:0")
    provider.synthesize("Hello.", _voice(), return_bytes=True)
    assert "optimize" in _FakeRuntime.loads[0] and "optimize" not in _FakeRuntime.loads[1]

    oom = get_tts_provider("dots", AudiobookConfig(), device="cuda:0")
    state["fail"] = "CUDA out of memory"
    with pytest.raises(RuntimeError, match="out of memory"):
        oom.synthesize("Hello.", _voice(), return_bytes=True)


def test_long_reference_clip_is_warned_about_once(dots, caplog):
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(22050 * 20, dtype=np.float32), 22050, format="WAV")
    provider = _provider()
    with caplog.at_level("WARNING"):
        provider.synthesize("Hello.", buffer.getvalue(), return_bytes=True)
        provider.synthesize("Hello.", buffer.getvalue(), return_bytes=True)
    assert caplog.text.count("~10 s is enough") == 1


def test_info_notes_the_slow_t4():
    info = provider_info("dots")
    assert "Slow on a T4" in info.description and "newer GPU" in info.description


class _Props:
    def __init__(self, gb: float) -> None:
        self.total_memory = int(gb * 1024 ** 3)


def _on_gpu(monkeypatch, gb: float, **options):
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: _Props(gb))
    config = AudiobookConfig(voice_transcript="Reference words.", tts_options=options)
    return get_tts_provider("dots", config, device="cuda:0")


def test_small_gpu_with_optimize_drops_the_transcript_for_the_whole_run(dots, monkeypatch, caplog):
    provider = _on_gpu(monkeypatch, 14.6)
    with caplog.at_level("WARNING"):
        for _ in range(2):
            provider.synthesize("Hello.", _voice(), return_bytes=True)
    assert all(call["prompt_text"] is None for call in _FakeRuntime.calls)
    assert caplog.text.count("does not fit the optimised runtime") == 1
    assert _FakeRuntime.loads[0]["optimize"] is True and _FakeRuntime.loads[0]["max_generate_length"] == 256


def test_small_gpu_keeps_the_transcript_without_optimize(dots, monkeypatch):
    _on_gpu(monkeypatch, 14.6, optimize=False).synthesize("Hello.", _voice(), return_bytes=True)
    assert _FakeRuntime.calls[0]["prompt_text"] == "Reference words."
    assert "optimize" not in _FakeRuntime.loads[0] and "max_generate_length" not in _FakeRuntime.loads[0]


def test_large_gpu_keeps_the_transcript_and_the_default_length(dots, monkeypatch):
    _on_gpu(monkeypatch, 24.0).synthesize("Hello.", _voice(), return_bytes=True)
    assert _FakeRuntime.calls[0]["prompt_text"] == "Reference words."
    assert _FakeRuntime.loads[0]["optimize"] is True and "max_generate_length" not in _FakeRuntime.loads[0]


def test_clip_only_mode_survives_a_fallback_to_the_plain_runtime(dots, monkeypatch):
    original = _FakeRuntime.generate

    def generate(self, **kwargs):
        if "optimize" in _FakeRuntime.loads[-1]:
            raise RuntimeError("compile error")
        return original(self, **kwargs)

    monkeypatch.setattr(_FakeRuntime, "generate", generate)
    _on_gpu(monkeypatch, 14.6).synthesize("Hello.", _voice(), return_bytes=True)
    assert _FakeRuntime.calls[-1]["prompt_text"] is None   # no mid-book switch of voice mode


def test_cache_key_marks_clip_only_runs(monkeypatch):
    from audiobook_factory.tts_providers.dots_provider import DotsTTSProvider

    def extra(gb: float, **options) -> str:
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: _Props(gb))
        return DotsTTSProvider.cache_key_extra(AudiobookConfig(tts_provider_name="dots", tts_options=options))

    assert extra(14.6) == "clip-only"
    assert extra(24.0) == ""
    assert extra(14.6, optimize=False) == ""


def test_clip_only_chunks_are_not_reused_on_a_bigger_gpu(monkeypatch):
    from audiobook_factory import chapter_text

    def key(gb: float, engine: str = "dots") -> str:
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: _Props(gb))
        config = AudiobookConfig(tts_provider_name=engine, voice_transcript="Reference words.")
        return chapter_text._chunk_cache_fingerprint(config, ["Hello."])

    assert key(14.6) != key(24.0)
    assert key(14.6, "mock") == key(24.0, "mock")  # engines without an extra keep their old keys
