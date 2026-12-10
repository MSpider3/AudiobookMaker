"""
test_silero_provider.py
=======================
Silero TTS against a fake model file and a fake download: language to model
mapping, speaker choice, the per-model licence, the sample rate and the error
when the model cannot be fetched. No real model, network or torch.package.
"""

from __future__ import annotations

import io
import os
import sys

import pytest
import soundfile as sf
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from audiobook_factory.pipeline import AudiobookConfig
from audiobook_factory.tts_providers import get_tts_provider
from audiobook_factory.tts_providers import silero_provider as sp
from audiobook_factory.tts_providers.registry import canonical_name


class _FakeSileroModel:
    def __init__(self, speakers=None):
        if speakers is not None:
            self.speakers = speakers
        self.moved_to, self.calls = None, []

    def to(self, device):
        self.moved_to = device

    def apply_tts(self, text, speaker, sample_rate):
        self.calls.append((text, speaker, sample_rate))
        return torch.full((sample_rate,), 0.1)


@pytest.fixture
def silero(monkeypatch, tmp_path):
    monkeypatch.setenv("ABM_SILERO_DIR", str(tmp_path))
    state = {"downloads": [], "loaded": [], "speakers": None}

    def fake_download(url, destination, sha256=None):
        state["downloads"].append(url)
        with open(destination, "wb") as fh:
            fh.write(b"model")

    def fake_load(path):
        model = _FakeSileroModel(state["speakers"])
        state["loaded"].append((os.path.basename(path), model))
        return model

    monkeypatch.setattr(sp, "_download", fake_download)
    monkeypatch.setattr(sp, "_load_package", fake_load)
    return state


def _silero(device="cpu", **settings):
    return get_tts_provider("silero", AudiobookConfig(**settings), device=device)


class TestSileroInfo:

    def test_registered_with_aliases(self):
        assert canonical_name("silero") == canonical_name("silero-tts") == "silero"

    def test_built_in_voices_no_cloning_non_commercial(self):
        info = _silero().info()
        assert (info.supports_voice_clone, info.commercial_use) == (False, False)
        assert "CC BY-NC-SA 4.0" in info.license and "MIT" in info.license
        assert "Non-commercial use only" in info.description and "no cloning" in info.description
        assert info.min_vram_gb == 0 and info.native_sample_rate == 24000

    def test_speaker_list_covers_each_model(self):
        voices = _silero().info().preset_voices
        for name in ("en_0", "en_117", "eva_k", "karlsson", "es_2", "fr_5", "aidar", "eugene", "kaz_zhazira", "ru_ukr_igor"):
            assert name in voices
        assert "random" not in voices and len(set(voices)) == len(voices)

    def test_only_the_two_cis_base_models_are_commercial(self):
        provider = _silero()
        commercial = {m for m in provider.info().models if provider.model_commercial_use(m)}
        assert commercial == {"v5_cis_base", "v5_cis_base_nostress"}
        assert not provider.model_commercial_use("v5_6_ru") and not provider.model_commercial_use("v3_en")

    def test_every_model_has_a_download_folder_and_speakers(self):
        for model in _silero().info().models:
            assert model in sp._MODEL_FOLDERS and sp._SPEAKERS[model]


class TestSilero:

    def test_english_book_uses_v3_en_at_24k(self, silero):
        audio, duration = _silero(tts_timbre="en_5").synthesize("Hello.", b"", return_bytes=True)
        assert duration == pytest.approx(1.0) and sf.info(io.BytesIO(audio)).samplerate == 24000
        name, model = silero["loaded"][0]
        assert name == "v3_en.pt" and silero["downloads"] == ["https://models.silero.ai/models/tts/en/v3_en.pt"]
        assert model.calls == [("Hello.", "en_5", 24000)] and model.moved_to == "cpu"

    @pytest.mark.parametrize("language, model, folder", [
        ("German", "v3_de", "de"), ("Spanish", "v3_es", "es"), ("French", "v3_fr", "fr"),
        ("Russian", "v5_6_ru", "ru"), ("Kazakh", "v5_cis_base_nostress", "ru"),
    ])
    def test_book_language_selects_the_model(self, silero, language, model, folder):
        _silero(language=language).synthesize("Text.", b"", return_bytes=True)
        assert silero["downloads"] == [f"https://models.silero.ai/models/tts/{folder}/{model}.pt"]

    def test_unsupported_language_is_refused(self, silero):
        with pytest.raises(RuntimeError, match="does not speak"):
            _silero(language="Tamil").synthesize("Text.", b"", return_bytes=True)
        assert silero["downloads"] == []

    def test_requested_model_is_used_only_when_it_speaks_the_language(self, silero):
        _silero(language="Russian", tts_model_name="v5_cis_base", tts_timbre="ru_kaz_zhazira").synthesize(
            "Text.", b"", return_bytes=True)
        _silero(language="English", tts_model_name="v5_cis_base").synthesize("Text.", b"", return_bytes=True)
        assert [n for n, _ in silero["loaded"]] == ["v5_cis_base.pt", "v3_en.pt"]

    def test_foreign_speaker_falls_back_to_one_of_the_language(self, silero):
        _silero(language="French", tts_timbre="en_3").synthesize("Text.", b"", return_bytes=True)
        _silero(language="Ukrainian", tts_timbre="").synthesize("Text.", b"", return_bytes=True)
        assert [m.calls[0][1] for _, m in silero["loaded"]] == ["fr_0", "ukr_igor"]

    def test_speakers_are_read_from_the_loaded_model_when_it_has_them(self, silero):
        silero["speakers"] = ["bernd", "eva_k", "random"]
        _silero(language="German", tts_timbre="bernd").synthesize("Text.", b"", return_bytes=True)
        assert silero["loaded"][0][1].calls[0][1] == "bernd"

    def test_gpu_device_moves_the_model_and_the_model_is_cached(self, silero):
        provider = _silero(device="cuda:1")
        provider.synthesize("One.", b"", return_bytes=True)
        provider.synthesize("Two.", b"", return_bytes=True)
        assert len(silero["loaded"]) == 1 and silero["loaded"][0][1].moved_to == "cuda:1"

    def test_download_failure_names_the_model_and_url(self, monkeypatch, tmp_path):
        monkeypatch.setenv("ABM_SILERO_DIR", str(tmp_path))

        def refuse(url, destination, sha256=None):
            raise OSError("offline")

        monkeypatch.setattr(sp, "_download", refuse)
        with pytest.raises(RuntimeError, match=r"v3_en could not be downloaded from https://models\.silero\.ai"):
            _silero().ensure_ready()

    def test_pinned_checksum_mismatch_keeps_no_file(self, monkeypatch, tmp_path):
        import hashlib
        import io

        class Reply(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        monkeypatch.setattr(sp.urllib.request, "urlopen", lambda url, timeout: Reply(b"model"))
        target = tmp_path / "v3_en.pt"
        with pytest.raises(OSError, match="checksum mismatch"):
            sp._download("https://example.invalid/v3_en.pt", str(target), "0" * 64)
        assert list(tmp_path.iterdir()) == []
        sp._download("https://example.invalid/v3_en.pt", str(target), hashlib.sha256(b"model").hexdigest())
        assert target.read_bytes() == b"model"

    def test_english_model_download_is_checked(self, silero, monkeypatch):
        seen = []

        def download(url, destination, sha256=None):
            seen.append(sha256)
            open(destination, "wb").close()

        monkeypatch.setattr(sp, "_download", download)
        _silero().ensure_ready()
        assert seen == [sp._SHA256["v3_en"]]

    def test_missing_omegaconf_gives_the_install_command(self, monkeypatch, tmp_path):
        monkeypatch.setenv("ABM_SILERO_DIR", str(tmp_path))
        (tmp_path / "v3_en.pt").write_bytes(b"x")

        def missing(path):
            raise ModuleNotFoundError("No module named 'omegaconf'")

        monkeypatch.setattr(sp, "_load_package", missing)
        with pytest.raises(RuntimeError, match="engine_envs install silero"):
            _silero().ensure_ready()

    def test_cleanup_releases_the_model(self, silero):
        provider = _silero()
        provider.ensure_ready()
        assert provider.is_ready
        provider.cleanup()
        assert not provider.is_ready
