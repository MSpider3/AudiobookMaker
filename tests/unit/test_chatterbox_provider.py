"""
test_chatterbox_provider.py
===========================
Chatterbox Multilingual v3 against a fake upstream (``chatterbox.mtl_tts``).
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
from audiobook_factory.tts_providers.chatterbox_provider import _REVISION
from audiobook_factory.tts_providers.remote_provider import RemoteProvider


class _FakeChatterbox:
    """Stands in for ``ChatterboxMultilingualTTS``: records loads and requests."""

    instances: list["_FakeChatterbox"] = []

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.sr = 24000

    @classmethod
    def from_pretrained(cls, device, t3_model=None):  # upstream's signature
        model = cls()
        model.device_arg, model.t3_model = device, t3_model
        cls.instances.append(model)
        return model

    def generate(self, text, language_id, audio_prompt_path=None, **kwargs):
        self.requests.append({"text": text, "language_id": language_id, "audio_prompt_path": audio_prompt_path, **kwargs})
        import torch
        return torch.full((1, 24000), 0.1)


@pytest.fixture
def chatterbox(monkeypatch):
    package = types.ModuleType("chatterbox")
    package.__path__ = []
    module = types.ModuleType("chatterbox.mtl_tts")
    module.ChatterboxMultilingualTTS = _FakeChatterbox
    _FakeChatterbox.instances = []
    monkeypatch.setitem(sys.modules, "chatterbox", package)
    monkeypatch.setitem(sys.modules, "chatterbox.mtl_tts", module)


def _voice() -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, (0.2 * np.sin(np.linspace(0, 300, 22050))).astype(np.float32), 22050, format="WAV")
    return buffer.getvalue()


def _provider(**settings):
    return get_tts_provider("chatterbox", AudiobookConfig(**settings), device="cpu")


class TestChatterbox:

    def test_loads_v3_explicitly(self, chatterbox):
        _provider().synthesize("Text.", _voice(), return_bytes=True)
        assert _FakeChatterbox.instances[-1].t3_model == "v3"

    def test_pinned_snapshot_goes_to_from_local_when_available(self, chatterbox, monkeypatch):
        calls: dict = {}

        def from_local(cls, ckpt_dir, device, t3_model=None):
            calls["local"] = (ckpt_dir, device, t3_model)
            return cls()

        hub = types.ModuleType("huggingface_hub")
        hub.snapshot_download = lambda **kw: calls.setdefault("download", kw) and "/snap"
        monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
        monkeypatch.setattr(_FakeChatterbox, "from_local", classmethod(from_local), raising=False)
        _provider().synthesize("Text.", _voice(), return_bytes=True)
        assert calls["download"]["revision"] == _REVISION and calls["download"]["repo_id"] == "ResembleAI/chatterbox"
        assert "t3_mtl23ls_v3.safetensors" in calls["download"]["allow_patterns"]
        assert calls["local"] == ("/snap", "cpu", "v3")

    def test_falls_back_to_v2_when_install_has_no_t3_model(self, chatterbox, monkeypatch, caplog):
        loads: list[tuple] = []

        def old_from_pretrained(device):   # PyPI 0.1.7 signature
            loads.append((device,))
            return _FakeChatterbox()

        monkeypatch.setattr(_FakeChatterbox, "from_pretrained", staticmethod(old_from_pretrained))
        with caplog.at_level("WARNING"):
            _, duration = _provider().synthesize("Text.", _voice(), return_bytes=True)
        assert loads == [("cpu",)] and duration == pytest.approx(1.0)
        assert "Chatterbox v3 not available in this install; using v2" in caplog.text

    def test_no_warning_when_v3_is_available(self, chatterbox, caplog):
        with caplog.at_level("WARNING"):
            _provider().synthesize("Text.", _voice(), return_bytes=True)
        assert "v3 not available" not in caplog.text

    @pytest.mark.parametrize("language, code", [("English", "en"), ("german", "de"), ("Chinese", "zh")])
    def test_book_language_is_the_language_id(self, chatterbox, language, code):
        audio, duration = _provider(language=language).synthesize("Some text.", _voice(), return_bytes=True)
        request = _FakeChatterbox.instances[-1].requests[-1]
        assert request["language_id"] == code and request["text"] == "Some text."
        assert os.path.isfile(request["audio_prompt_path"])
        assert duration == pytest.approx(1.0) and sf.info(io.BytesIO(audio)).samplerate == 24000

    def test_unsupported_language_is_refused(self, chatterbox):
        with pytest.raises(RuntimeError, match="does not speak"):
            _provider(language="Klingon").synthesize("Text.", _voice(), return_bytes=True)

    def test_a_reference_clip_is_required(self, chatterbox):
        with pytest.raises(RuntimeError, match="reference clip is required"):
            _provider().synthesize("Text.", b"", return_bytes=True)
        assert not _FakeChatterbox.instances   # refused before loading the model

    def test_a_take_at_upstreams_token_cap_is_reported(self, chatterbox, monkeypatch, caplog):
        import torch

        with caplog.at_level("WARNING"):
            _provider().synthesize("Short.", _voice(), return_bytes=True)   # 1 s
        assert "40 s limit" not in caplog.text
        # 999 tokens x 960 samples: what upstream returns when generation hit its 1000-token cap.
        monkeypatch.setattr(_FakeChatterbox, "generate", lambda self, *a, **k: torch.full((1, 999 * 960), 0.1))
        with caplog.at_level("WARNING"):
            _, duration = _provider().synthesize("A very long chunk.", _voice(), return_bytes=True)
        assert duration == pytest.approx(39.96) and "40 s limit" in caplog.text

    def test_registry_alias_and_info(self):
        info = get_tts_provider("chatterbox-v3", AudiobookConfig(), device="cpu").INFO
        assert info.name == "chatterbox" and info.commercial_use and info.supports_voice_clone
        assert info.transcript == "unused" and "retired" in info.description


_STYLE_KWARGS = {
    "neutral": {}, "soft": {"exaggeration": 0.4}, "tense": {"exaggeration": 0.6, "cfg_weight": 0.4},
    "angry": {"exaggeration": 0.7, "cfg_weight": 0.3}, "projected": {"exaggeration": 0.65, "cfg_weight": 0.35},
}


class TestDialogueDelivery:

    def _spoken(self, text, directions, **settings):
        with delivery_scope(directions):
            _provider(**settings).synthesize(text, _voice(), return_bytes=True)
        request = _FakeChatterbox.instances[-1].requests[-1]
        return {k: v for k, v in request.items() if k in ("exaggeration", "cfg_weight")}

    @pytest.mark.parametrize("style", _STYLE_KWARGS)
    def test_each_style_has_its_own_setting(self, chatterbox, style):
        directed = {"tts_options": {"dialogue_delivery": "directed"}}
        assert self._spoken("Text.", style, **directed) == _STYLE_KWARGS[style]

    def test_off_and_non_english_send_nothing_extra(self, chatterbox):
        assert self._spoken('"Go!" he shouted.', "angry") == {}
        directed = {"dialogue_delivery": "directed"}
        assert self._spoken('"Go!"', "angry", language="Japanese", tts_options=directed) == {}  # no cue rules
        assert self._spoken("„Los!“, rief er.", None, language="German", tts_options=directed) == \
            _STYLE_KWARGS["projected"]

    def test_a_line_without_a_scope_is_read_from_its_cue(self, chatterbox):
        directed = {"tts_options": {"dialogue_delivery": "directed"}}
        assert self._spoken("Text.", None, **directed) == {}
        assert self._spoken('"Go!" he snapped.', None, **directed) == _STYLE_KWARGS["angry"]

    def test_direction_reaches_the_engine_in_its_own_process(self, tmp_path):
        package = tmp_path / "chatterbox"
        package.mkdir()
        (package / "__init__.py").write_text("")
        (package / "mtl_tts.py").write_text(
            "import json, torch\n"
            "class ChatterboxMultilingualTTS:\n"
            "    sr = 24000\n"
            "    @classmethod\n"
            "    def from_pretrained(cls, device, t3_model=None):\n"
            "        return cls()\n"
            "    def generate(self, text, language_id, audio_prompt_path=None, **kwargs):\n"
            f"        open({str(tmp_path / 'seen.json')!r}, 'w').write(json.dumps(kwargs))\n"
            "        return torch.full((1, 2400), 0.1)\n"
        )
        config = AudiobookConfig(tts_provider_name="chatterbox", tts_options={"dialogue_delivery": "directed"})
        python = tmp_path / "python"   # RemoteProvider sets PYTHONPATH itself: add the fake in a wrapper
        python.write_text(f'#!/bin/sh\nPYTHONPATH="{tmp_path}:$PYTHONPATH" exec "{sys.executable}" "$@"\n')
        python.chmod(0o755)
        provider = RemoteProvider("chatterbox", str(python), {}, config, device="cpu")
        try:
            with delivery_scope("angry"):
                provider.synthesize("Text.", _voice(), return_bytes=True)
        finally:
            provider.cleanup()
        assert json.loads((tmp_path / "seen.json").read_text()) == _STYLE_KWARGS["angry"]
