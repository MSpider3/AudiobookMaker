"""
test_phonon_provider.py
=======================
Phonon 31m (``phonon``) and 40m (``phonon40``) against a fake ``ptts`` package:
language and model choice, voices, the labels (the 40m weights are CC BY-NC and
gated), the missing-token message and the declared sample rate. The real models
are never loaded.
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
from audiobook_factory.tts_providers import phonon_provider
from audiobook_factory.tts_providers.registry import canonical_name


class _FakeTTS:
    """Stands in for ``ptts.TTS``."""

    instances: list["_FakeTTS"] = []
    fail_with: Exception | None = None
    sample_rate = 24000

    def __init__(self, model=None, device=None, *, lang=None, **kwargs):
        if type(self).fail_with:
            raise type(self).fail_with
        self.model, self.device, self.lang, self.requests = model, device, lang, []
        self.kwargs = kwargs
        type(self).instances.append(self)

    def synth(self, text, *, voice=None, seed=None, **kwargs):
        self.requests.append({"text": text, "voice": voice, "seed": seed})
        return np.full(24000, 0.1, dtype=np.float32)


@pytest.fixture
def ptts(monkeypatch):
    module = types.ModuleType("ptts")
    module.TTS = _FakeTTS
    module.threads = []
    module.set_num_threads = module.threads.append
    _FakeTTS.instances, _FakeTTS.fail_with = [], None
    monkeypatch.setitem(sys.modules, "ptts", module)
    monkeypatch.setattr(phonon_provider, "_hf_token", lambda: "hf_test_token")
    return module


def _phonon(name="phonon", device="cpu", **settings):
    return get_tts_provider(name, AudiobookConfig(**settings), device=device)


class TestPhononInfo:

    def test_registered_with_aliases(self):
        assert canonical_name("phonon") == canonical_name("phonon-31m") == "phonon"
        assert canonical_name("phonon40") == canonical_name("phonon-40m") == "phonon40"

    @pytest.mark.parametrize("name", ["phonon", "phonon40"])
    def test_built_in_voices_no_cloning_at_24_khz(self, name):
        info = _phonon(name).info()
        assert info.supports_voice_clone is False and info.transcript == "unused"
        assert info.description.startswith("Built-in voices, no cloning")
        assert info.native_sample_rate == 24000 and info.min_vram_gb == 0.0

    def test_31m_is_english_apache_and_commercial(self):
        info = _phonon("phonon").info()
        assert info.commercial_use is True and info.license.startswith("Apache-2.0")
        assert info.languages == ("English",) and info.models == ("gradium/phonon-31m-en",)
        assert len(info.preset_voices) == 37 and "Zoey" in info.preset_voices

    def test_40m_is_non_commercial_and_says_so(self):
        info = _phonon("phonon40").info()
        assert info.commercial_use is False and info.license.startswith("CC BY-NC 4.0")
        assert "Non-commercial use only" in info.description and "HF_TOKEN" in info.description

    def test_40m_has_15_languages_16_models_and_160_voices(self):
        info = _phonon("phonon40").info()
        assert len(info.languages) == 15 and {"Italian", "Japanese", "Norwegian"} <= set(info.languages)
        assert len(info.models) == 16 == len(set(info.models))
        assert "gradium/phonon-40m-multilingual" in info.models and "gradium/phonon-40m-sv" in info.models
        assert len(info.preset_voices) == 160 == len(set(info.preset_voices))

    def test_setups_install_the_pinned_wheel_without_torch(self):
        for name in ("phonon", "phonon40"):
            setup = engine_envs.SETUPS[name]
            assert setup.requirements == "requirements/tts-phonon.txt" and setup.python == ""
        with open(os.path.join(_ROOT, "requirements", "tts-phonon.txt"), encoding="utf-8") as fh:
            lines = [line.strip() for line in fh if line.strip() and not line.startswith("#")]
        assert "ptts==0.8.4" in lines and not any("torch" in line for line in lines)


class TestPhonon31m:

    def test_loads_the_english_model_on_the_cpu_and_declares_24_khz(self, ptts):
        audio, duration = _phonon(tts_timbre="Easton").synthesize("Hello.", b"", return_bytes=True)
        model = _FakeTTS.instances[0]
        assert (model.model, model.lang, model.device) == (phonon_provider._hf_uri("gradium/phonon-31m-en"), "en", "cpu")
        assert model.requests == [{"text": "Hello.", "voice": "Easton", "seed": None}]
        assert duration == pytest.approx(1.0) and sf.info(io.BytesIO(audio)).samplerate == 24000
        assert ptts.threads and 1 <= ptts.threads[0] <= 4

    def test_voice_name_is_matched_in_any_case_and_seed_is_passed(self, ptts):
        _phonon(tts_timbre="zoey", seed=7).synthesize("Hello.", b"", return_bytes=True)
        assert _FakeTTS.instances[0].requests[0]["voice"] == "Zoey" and _FakeTTS.instances[0].requests[0]["seed"] == 7

    def test_unknown_voice_falls_back_to_the_first_one(self, ptts, caplog):
        with caplog.at_level("WARNING"):
            _phonon(tts_timbre="alba").synthesize("Hello.", b"", return_bytes=True)
        assert _FakeTTS.instances[0].requests[0]["voice"] == "Zoey" and "not a voice" in caplog.text

    def test_no_voice_chosen_uses_the_first_one_without_a_warning(self, ptts, caplog):
        with caplog.at_level("WARNING"):
            _phonon(tts_timbre="").synthesize("Hello.", b"", return_bytes=True)
        assert _FakeTTS.instances[0].requests[0]["voice"] == "Zoey" and "not a voice" not in caplog.text

    def test_other_languages_are_refused(self, ptts):
        with pytest.raises(RuntimeError, match="does not speak French"):
            _phonon(language="French").synthesize("Bonjour.", b"", return_bytes=True)

    def test_device_option_auto_lets_the_runtime_choose(self, ptts):
        _phonon(tts_options={"device": "auto"}).ensure_ready()
        assert _FakeTTS.instances[0].device is None

    def test_model_is_loaded_once_and_cleanup_releases_it(self, ptts):
        provider = _phonon()
        provider.synthesize("One.", b"", return_bytes=True)
        provider.synthesize("Two.", b"", return_bytes=True)
        assert len(_FakeTTS.instances) == 1 and provider.is_ready
        provider.cleanup()
        assert provider.is_ready is False

    def test_missing_package_gives_the_install_command(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "ptts", None)
        with pytest.raises(RuntimeError, match="engine_envs install phonon"):
            _phonon().ensure_ready()


class TestPhonon40m:

    def test_book_language_picks_its_model_and_voice_language(self, ptts):
        _phonon("phonon40", language="French", tts_timbre="").synthesize("Bonjour.", b"", return_bytes=True)
        model = _FakeTTS.instances[0]
        assert (model.model, model.lang) == (phonon_provider._hf_uri("gradium/phonon-40m-fr"), "fr")
        assert model.requests[0]["voice"] == phonon_provider._VOICES["fr"][0]

    @pytest.mark.parametrize("language,code", [("Japanese", "ja"), ("Norwegian", "no"), ("Hindi", "hi")])
    def test_each_language_has_a_model_and_voices(self, ptts, language, code):
        _phonon("phonon40", language=language).synthesize("Text.", b"", return_bytes=True)
        assert _FakeTTS.instances[0].model == phonon_provider._hf_uri(f"gradium/phonon-40m-{code}")
        assert phonon_provider._VOICES[code]

    def test_models_and_voice_catalogue_are_pinned_to_a_commit(self, ptts):
        _phonon("phonon").ensure_ready()
        model = _FakeTTS.instances[0]
        assert model.model == "hf://gradium/phonon-31m-en@" + phonon_provider._REVISIONS["gradium/phonon-31m-en"]
        assert model.kwargs["voice_catalog"] == phonon_provider._VOICES_CATALOG and "@" in model.kwargs["voice_catalog"]

    def test_every_listed_40m_model_has_a_pinned_revision(self):
        for repo in phonon_provider.Phonon40Provider.INFO.models:
            assert len(phonon_provider._REVISIONS[repo]) == 40

    def test_multilingual_model_is_used_when_chosen_for_one_of_its_five_languages(self, ptts):
        _phonon("phonon40", language="German", tts_model_name="gradium/phonon-40m-multilingual").ensure_ready()
        assert _FakeTTS.instances[0].model == phonon_provider._hf_uri("gradium/phonon-40m-multilingual")

    def test_multilingual_model_is_not_used_for_a_language_it_lacks(self, ptts):
        _phonon("phonon40", language="Dutch", tts_model_name="gradium/phonon-40m-multilingual").ensure_ready()
        assert _FakeTTS.instances[0].model == phonon_provider._hf_uri("gradium/phonon-40m-nl")

    def test_a_single_language_model_of_another_language_is_replaced(self, ptts):
        _phonon("phonon40", language="Italian", tts_model_name="gradium/phonon-40m-fr").ensure_ready()
        assert _FakeTTS.instances[0].model == phonon_provider._hf_uri("gradium/phonon-40m-it")

    def test_missing_token_says_how_to_get_access(self, ptts, monkeypatch):
        monkeypatch.setattr(phonon_provider, "_hf_token", lambda: "")
        with pytest.raises(RuntimeError) as caught:
            _phonon("phonon40", language="French").ensure_ready()
        message = str(caught.value)
        assert "HF_TOKEN" in message and "https://huggingface.co/gradium/phonon-40m-fr" in message
        assert "non-commercial use only" in message and not _FakeTTS.instances

    def test_31m_needs_no_token(self, ptts, monkeypatch):
        monkeypatch.setattr(phonon_provider, "_hf_token", lambda: "")
        _phonon("phonon").ensure_ready()
        assert _FakeTTS.instances[0].model == phonon_provider._hf_uri("gradium/phonon-31m-en")

    def test_a_refused_download_is_reported_as_the_gating_problem(self, ptts):
        _FakeTTS.fail_with = RuntimeError("403 Forbidden: access to this repo is gated")
        with pytest.raises(RuntimeError, match="Accept the terms"):
            _phonon("phonon40").ensure_ready()

    def test_other_load_errors_name_the_model(self, ptts):
        _FakeTTS.fail_with = RuntimeError("disk full")
        with pytest.raises(RuntimeError, match="could not load gradium/phonon-40m-en: disk full"):
            _phonon("phonon40").ensure_ready()

    def test_token_comes_from_the_environment(self, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf_from_env")
        assert phonon_provider._hf_token() == "hf_from_env"
