"""
test_voxtral_provider.py
========================
Voxtral TTS through a fake ``crispasr`` program: the command line it builds,
voice and language handling, the declared and the real sample rate, the
per-device switches and the errors when the program or the weights are
missing. Nothing is downloaded and no program is started.
"""

from __future__ import annotations

import hashlib
import io
import os
import subprocess
import sys
import tarfile

import numpy as np
import pytest
import soundfile as sf

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from audiobook_factory.pipeline import AudiobookConfig
from audiobook_factory.tts_providers import get_tts_provider
from audiobook_factory.tts_providers.base_tts_provider import CHILD_PREEXEC_FN
from audiobook_factory.tts_providers import voxtral_provider as vp
from audiobook_factory.tts_providers.registry import canonical_name


@pytest.fixture
def crisp(monkeypatch, tmp_path):
    """A fake program and weights; ``state['rate']`` is the rate the fake writes."""
    binary = tmp_path / "crispasr"
    binary.write_text("#!/bin/sh\n")
    binary.chmod(0o755)
    monkeypatch.setenv("ABM_CRISPASR_BIN", str(binary))
    monkeypatch.setenv("ABM_VOXTRAL_DIR", str(tmp_path / "home"))
    state = {"rate": 24000, "returncode": 0, "stderr": "", "calls": [], "fetched": []}

    def fake_fetch(url, destination, sha256):
        state["fetched"].append((url, sha256))
        os.makedirs(os.path.dirname(destination), exist_ok=True)
        with open(destination, "wb") as fh:
            fh.write(b"gguf")

    def fake_run(command, **kwargs):
        state["calls"].append((command, kwargs))
        if state["returncode"] == 0:
            wav = command[command.index("--tts-output") + 1]
            sf.write(wav, np.full(state["rate"], 0.1, dtype=np.float32), state["rate"])
        return subprocess.CompletedProcess(command, state["returncode"], "", state["stderr"])

    monkeypatch.setattr(vp, "_fetch", fake_fetch)
    monkeypatch.setattr(vp.subprocess, "run", fake_run)
    return state


def _voxtral(device="cpu", **settings):
    return get_tts_provider("voxtral", AudiobookConfig(**settings), device=device)


class TestVoxtralInfo:

    def test_registered_with_aliases(self):
        assert canonical_name("voxtral") == canonical_name("voxtral-tts") == "voxtral"

    def test_labels_and_licence(self):
        info = _voxtral().info()
        assert (info.supports_voice_clone, info.commercial_use) == (False, False)
        assert info.license.startswith("CC BY-NC 4.0")
        assert "Experimental on T4: not verified on Linux" in info.description
        assert "Non-commercial use only" in info.description and "no cloning" in info.description
        assert info.native_sample_rate == 24000

    def test_twenty_unique_presets(self):
        voices = _voxtral().info().preset_voices
        assert len(voices) == 20 == len(set(voices))
        assert {"neutral_female", "fr_female", "ar_male", "hi_male", "casual_male"} <= set(voices)

    def test_every_language_default_voice_is_a_preset(self):
        assert set(vp._LANGUAGES.values()) <= set(vp._PRESETS)

    def test_pins_are_full_length_checksums(self):
        assert all(len(h) == 64 for h in (*vp._MODELS.values(), vp._BINARY_CPU[1], vp._BINARY_CUDA[1]))
        assert len(vp._WEIGHTS_REVISION) == 40 and vp._RELEASE in vp._RELEASE_URL


class TestVoxtral:

    def test_command_line_and_24k_audio(self, crisp):
        audio, duration = _voxtral(tts_timbre="casual_male").synthesize("Hello there.", b"", return_bytes=True)
        assert duration == pytest.approx(1.0) and sf.info(io.BytesIO(audio)).samplerate == 24000
        command = crisp["calls"][0][0]
        assert command[1:4] == ["--backend", "voxtral-tts", "-m"] and command[4].endswith("voxtral-4b-tts-q4_k.gguf")
        assert command[command.index("--tts") + 1] == "Hello there."
        assert command[command.index("--voice") + 1] == "casual_male"
        assert "-ng" in command and "--seed" not in command

    def test_child_dies_with_the_app(self, crisp):
        _voxtral().synthesize("Text.", b"", return_bytes=True)
        assert crisp["calls"][0][1]["preexec_fn"] is CHILD_PREEXEC_FN

    def test_gpu_device_selects_the_card_and_keeps_the_gpu(self, crisp):
        _voxtral(device="cuda:1", seed=7).synthesize("Text.", b"", return_bytes=True)
        command, kwargs = crisp["calls"][0]
        assert "-ng" not in command and command[command.index("--seed") + 1] == "7"
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "1"

    def test_gpu_run_finds_the_pip_cuda12_libraries(self, crisp, monkeypatch, tmp_path):
        site = tmp_path / "site"
        for sub, lib in (("cuda_runtime", "libcudart.so.12"), ("cublas", "libcublas.so.12")):
            (site / "nvidia" / sub / "lib").mkdir(parents=True)
            (site / "nvidia" / sub / "lib" / lib).write_bytes(b"")
        monkeypatch.setattr(vp.sys, "path", [str(site)])
        _voxtral(device="cuda:0").synthesize("Text.", b"", return_bytes=True)
        paths = crisp["calls"][0][1]["env"]["LD_LIBRARY_PATH"].split(os.pathsep)
        assert str(site / "nvidia" / "cuda_runtime" / "lib") in paths
        assert str(site / "nvidia" / "cublas" / "lib") in paths

    def test_cpu_fallback_of_the_cuda_build_is_warned_about(self, crisp, caplog):
        crisp["stderr"] = "CUDA backend not available, running on CPU: libcudart.so.12: cannot open\n"
        with caplog.at_level("WARNING"):
            _voxtral(device="cuda:0").synthesize("Text.", b"", return_bytes=True)
        assert "ran on the CPU" in caplog.text and "libcudart.so.12" in caplog.text

    @pytest.mark.parametrize("language, voice", [("French", "fr_female"), ("Hindi", "hi_female"), ("English", "neutral_female")])
    def test_book_language_picks_the_default_voice(self, crisp, language, voice):
        _voxtral(language=language).synthesize("Text.", b"", return_bytes=True)
        command = crisp["calls"][0][0]
        assert command[command.index("--voice") + 1] == voice

    def test_foreign_speaker_falls_back_to_the_language_voice(self, crisp):
        _voxtral(language="German", tts_timbre="Ryan").synthesize("Text.", b"", return_bytes=True)
        command = crisp["calls"][0][0]
        assert command[command.index("--voice") + 1] == "de_female"

    def test_unsupported_language_is_refused(self, crisp):
        with pytest.raises(RuntimeError, match="does not speak"):
            _voxtral(language="Tamil").synthesize("Text.", b"", return_bytes=True)
        assert crisp["calls"] == []

    def test_text_starting_with_a_dash_is_not_an_option(self, crisp):
        _voxtral().synthesize("-- She said hi.", b"", return_bytes=True)
        assert crisp["calls"][0][0][crisp["calls"][0][0].index("--tts") + 1] == "She said hi."

    def test_actual_sample_rate_wins_over_the_documented_one(self, crisp, caplog):
        crisp["rate"] = 16000
        with caplog.at_level("WARNING"):
            audio, duration = _voxtral().synthesize("Text.", b"", return_bytes=True)
        assert sf.info(io.BytesIO(audio)).samplerate == 16000 and duration == pytest.approx(1.0)
        assert "16000 Hz" in caplog.text

    def test_weights_download_once_with_the_pinned_revision_and_checksum(self, crisp):
        provider = _voxtral()
        provider.synthesize("One.", b"", return_bytes=True)
        provider.synthesize("Two.", b"", return_bytes=True)
        assert crisp["fetched"] == [(
            f"https://huggingface.co/cstr/voxtral-4b-tts-GGUF/resolve/{vp._WEIGHTS_REVISION}/voxtral-4b-tts-q4_k.gguf",
            vp._MODELS["voxtral-4b-tts-q4_k.gguf"])]

    def test_a_failing_program_reports_its_error(self, crisp):
        crisp["returncode"], crisp["stderr"] = 3, "unknown backend voxtral-tts"
        with pytest.raises(RuntimeError, match=r"exited with 3.*unknown backend voxtral-tts"):
            _voxtral().synthesize("Text.", b"", return_bytes=True)

    def test_missing_program_override_is_reported(self, crisp, monkeypatch, tmp_path):
        monkeypatch.setenv("ABM_CRISPASR_BIN", str(tmp_path / "nowhere"))
        with pytest.raises(RuntimeError, match="not an executable"):
            _voxtral().ensure_ready()

    def test_failed_weights_download_is_reported(self, crisp, monkeypatch):
        def refuse(url, destination, sha256):
            raise OSError("offline")

        monkeypatch.setattr(vp, "_fetch", refuse)
        with pytest.raises(RuntimeError, match="weights voxtral-4b-tts-q4_k.gguf could not be downloaded"):
            _voxtral().ensure_ready()

    def test_cleanup_forgets_the_program_and_weights(self, crisp):
        provider = _voxtral()
        provider.ensure_ready()
        assert provider.is_ready
        provider.cleanup()
        assert not provider.is_ready


class _Reply(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class TestDownloadAndUnpack:

    def test_checksum_mismatch_leaves_nothing_behind(self, monkeypatch, tmp_path):
        monkeypatch.setattr(vp.urllib.request, "urlopen", lambda url, timeout: _Reply(b"payload"))
        target = tmp_path / "file.bin"
        with pytest.raises(RuntimeError, match="Checksum mismatch"):
            vp._fetch("https://example.invalid/f", str(target), "0" * 64)
        assert list(tmp_path.iterdir()) == []

    def test_matching_checksum_writes_the_file(self, monkeypatch, tmp_path):
        monkeypatch.setattr(vp.urllib.request, "urlopen", lambda url, timeout: _Reply(b"payload"))
        target = tmp_path / "file.bin"
        vp._fetch("https://example.invalid/f", str(target), hashlib.sha256(b"payload").hexdigest())
        assert target.read_bytes() == b"payload"

    def test_unpack_finds_the_binary_and_refuses_path_escapes(self, tmp_path):
        good = tmp_path / "good.tar.gz"
        source = tmp_path / "src"
        (source / "bin").mkdir(parents=True)
        (source / "bin" / "crispasr").write_text("x")
        with tarfile.open(good, "w:gz") as tar:
            tar.add(source / "bin" / "crispasr", arcname="bin/crispasr")
        vp._unpack(str(good), str(tmp_path / "out"))
        assert vp._find_binary(str(tmp_path / "out")) == str(tmp_path / "out" / "bin" / "crispasr")

        bad = tmp_path / "bad.tar.gz"
        with tarfile.open(bad, "w:gz") as tar:
            info = tarfile.TarInfo("../escape.txt")
            info.size = 1
            tar.addfile(info, io.BytesIO(b"x"))
        with pytest.raises(RuntimeError, match="Unsafe path"):
            vp._unpack(str(bad), str(tmp_path / "out2"))

    def test_unpack_refuses_writing_through_chained_links(self, tmp_path):
        bad = tmp_path / "chain.tar"
        with tarfile.open(bad, "w") as tar:
            for name, target in (("l1", "."), ("l1/l2", "..")):
                info = tarfile.TarInfo(name)
                info.type, info.linkname = tarfile.SYMTYPE, target
                tar.addfile(info)
            info = tarfile.TarInfo("l2/escaped.txt")
            info.size = 1
            tar.addfile(info, io.BytesIO(b"x"))
        with pytest.raises(RuntimeError, match="Unsafe path"):
            vp._unpack(str(bad), str(tmp_path / "out3"))
        assert not (tmp_path / "escaped.txt").exists()

    def test_unpack_keeps_an_inside_library_link(self, tmp_path):
        good = tmp_path / "libs.tar"
        with tarfile.open(good, "w") as tar:
            info = tarfile.TarInfo("lib/libfoo.so.1")
            info.size = 1
            tar.addfile(info, io.BytesIO(b"x"))
            link = tarfile.TarInfo("lib/libfoo.so")
            link.type, link.linkname = tarfile.SYMTYPE, "libfoo.so.1"
            tar.addfile(link)
        vp._unpack(str(good), str(tmp_path / "out4"))
        assert (tmp_path / "out4" / "lib" / "libfoo.so").read_bytes() == b"x"
