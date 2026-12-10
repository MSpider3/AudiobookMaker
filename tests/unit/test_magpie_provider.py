"""
test_magpie_provider.py
=======================
MagpieTTS through NeMo-Speech.cpp against a fake ``nemo-speech`` program: the
command line the provider builds, language / speaker / device / seed mapping,
errors, the declared sample rate and the labels; plus the engine setup step
that downloads, checks and unpacks the program. Nothing real is downloaded or
run.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import stat
import subprocess
import sys
import tarfile

import pytest
import soundfile as sf

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from audiobook_factory import engine_envs
from audiobook_factory.pipeline import AudiobookConfig
from audiobook_factory.tts_providers import get_tts_provider
from audiobook_factory.tts_providers.base_tts_provider import CHILD_PREEXEC_FN
from audiobook_factory.tts_providers.registry import canonical_name

_FAKE_PROGRAM = """#!{python}
import json, os, sys
import numpy as np
import soundfile as sf

args = sys.argv[1:]
log = os.environ["FAKE_NEMO_LOG"]
opts = {{args[i]: args[i + 1] for i in range(1, len(args) - 1) if args[i].startswith("--") or args[i] == "-i"}}
with open(opts["--input"], encoding="utf-8") as fh:
    text = fh.read()
with open(log, "w", encoding="utf-8") as fh:
    json.dump({{"args": args, "text": text}}, fh)
if os.environ.get("FAKE_NEMO_FAIL"):
    print("error: model not found", file=sys.stderr)
    sys.exit(3)
sf.write(opts["--output"], np.full(22050, 0.1, dtype=np.float32), 22050)
"""


@pytest.fixture
def nemo(tmp_path, monkeypatch):
    """A fake program on ABM_NEMO_SPEECH_BIN; returns a function reading what it was called with."""
    program = tmp_path / "nemo-speech"
    program.write_text(_FAKE_PROGRAM.format(python=sys.executable), encoding="utf-8")
    program.chmod(program.stat().st_mode | stat.S_IXUSR)
    log = tmp_path / "call.json"
    monkeypatch.setenv("ABM_NEMO_SPEECH_BIN", str(program))
    monkeypatch.setenv("FAKE_NEMO_LOG", str(log))
    monkeypatch.delenv("FAKE_NEMO_FAIL", raising=False)

    def call() -> dict:
        return json.loads(log.read_text(encoding="utf-8"))
    return call


def _magpie(device="cpu", **settings):
    return get_tts_provider("magpie", AudiobookConfig(**settings), device=device)


def _option(args: list[str], name: str) -> str:
    return args[args.index(name) + 1]


class TestMagpieInfo:

    def test_registered_with_aliases(self):
        assert canonical_name("magpie") == canonical_name("MagpieTTS") == "magpie"

    def test_built_in_voices_no_cloning_at_22_khz(self):
        info = _magpie().info()
        assert info.supports_voice_clone is False and info.description.startswith("Built-in voices, no cloning")
        assert info.native_sample_rate == 22050 and info.preset_voices == ("Aria", "Jason", "John", "Leo", "Sofia")

    def test_licence_is_the_nvidia_open_model_licence_and_commercial(self):
        info = _magpie().info()
        assert "NVIDIA Open Model License" in info.license and info.commercial_use is True

    def test_japanese_and_mandarin_are_not_offered(self):
        languages = _magpie().info().languages
        assert "English" in languages and "Portuguese" in languages and len(languages) == 10
        assert "Japanese" not in languages and "Chinese" not in languages

    def test_setup_pins_the_release_and_its_checksums(self):
        binary = engine_envs.SETUPS["magpie"].binary
        assert engine_envs.SETUPS["magpie"].own_env is False and binary.pull == ("pull", "magpie")
        for flavour, (url, digest) in binary.archives.items():
            assert url.startswith("https://github.com/NVIDIA/NeMo-Speech.cpp/releases/download/v0.3.1/")
            assert url.endswith(f"linux-x86_64-{flavour}.tar.gz") and re.fullmatch(r"[0-9a-f]{64}", digest)


class TestMagpieSynthesis:

    def test_english_book_builds_the_documented_command(self, nemo):
        audio, duration = _magpie(tts_timbre="Sofia").synthesize("Hello there.", b"", return_bytes=True)
        call = nemo()
        args = call["args"]
        assert args[0] == "synthesize" and _option(args, "--language") == "en-US"
        assert _option(args, "--speaker") == "4" and _option(args, "--device") == "cpu" and "--force" in args
        assert "--seed" not in args and call["text"] == "Hello there."
        assert duration == pytest.approx(1.0) and sf.info(io.BytesIO(audio)).samplerate == 22050

    def test_child_dies_with_the_app(self, nemo, monkeypatch):
        seen = {}
        real_run = subprocess.run

        def spy(command, **kwargs):
            seen.update(kwargs)
            return real_run(command, **kwargs)

        monkeypatch.setattr("audiobook_factory.tts_providers.magpie_provider.subprocess.run", spy)
        _magpie().synthesize("Hello.", b"", return_bytes=True)
        assert seen["preexec_fn"] is CHILD_PREEXEC_FN

    def test_text_starting_with_a_dash_goes_through_the_input_file(self, nemo):
        _magpie().synthesize("- Not an option, a line of dialogue.", b"", return_bytes=True)
        assert nemo()["text"] == "- Not an option, a line of dialogue."

    def test_writes_the_file_when_asked(self, nemo, tmp_path):
        path, duration = _magpie().synthesize("Hello.", b"", str(tmp_path / "out.wav"))
        assert path == str(tmp_path / "out.wav") and sf.info(path).samplerate == 22050 and duration == pytest.approx(1.0)

    @pytest.mark.parametrize("name,index", [("Aria", "0"), ("jason", "1"), ("JOHN", "2"), ("Leo", "3")])
    def test_speaker_names_map_to_baked_indexes(self, nemo, name, index):
        _magpie(tts_timbre=name).synthesize("Hello.", b"", return_bytes=True)
        assert _option(nemo()["args"], "--speaker") == index

    def test_unknown_speaker_uses_the_first_with_a_warning(self, nemo, caplog):
        with caplog.at_level("WARNING"):
            _magpie(tts_timbre="af_heart").synthesize("Hello.", b"", return_bytes=True)
        assert _option(nemo()["args"], "--speaker") == "0" and "Unknown speaker" in caplog.text

    @pytest.mark.parametrize("language,code", [("Spanish", "es"), ("Portuguese", "pt-BR"), ("Arabic", "ar-MSA"),
                                               ("Hindi", "hi"), ("Korean", "ko")])
    def test_book_language_maps_to_the_language_code(self, nemo, language, code):
        _magpie(language=language).synthesize("Texto.", b"", return_bytes=True)
        assert _option(nemo()["args"], "--language") == code

    def test_unsupported_language_is_refused(self, nemo):
        with pytest.raises(RuntimeError, match="does not speak Japanese"):
            _magpie(language="Japanese").synthesize("Text.", b"", return_bytes=True)

    def test_gpu_device_and_seed_are_passed(self, nemo):
        _magpie(device="cuda:1", seed=5).synthesize("Hello.", b"", return_bytes=True)
        args = nemo()["args"]
        assert _option(args, "--device") == "cuda:1" and _option(args, "--seed") == "5"

    def test_program_failure_reports_its_error(self, nemo, monkeypatch):
        monkeypatch.setenv("FAKE_NEMO_FAIL", "1")
        with pytest.raises(RuntimeError, match=r"exit 3.*model not found"):
            _magpie().synthesize("Hello.", b"", return_bytes=True)

    def test_missing_program_gives_the_install_command(self, monkeypatch):
        monkeypatch.setenv("ABM_NEMO_SPEECH_BIN", "/nonexistent/nemo-speech")
        monkeypatch.setattr("shutil.which", lambda name: None)
        provider = _magpie()
        assert provider.is_ready is False
        with pytest.raises(RuntimeError, match="engine_envs install magpie"):
            provider.synthesize("Hello.", b"", return_bytes=True)

    def test_ready_when_the_program_exists(self, nemo):
        provider = _magpie()
        provider.ensure_ready()
        assert provider.is_ready


def _archive(tmp_path, member: str = "nemo-speech-0.3.1-linux-x86_64-cpu/bin/nemo-speech") -> tuple[str, str]:
    path = tmp_path / "release.tar.gz"
    payload = tmp_path / "payload"
    payload.write_text("#!/bin/sh\n", encoding="utf-8")
    with tarfile.open(path, "w:gz") as tar:
        tar.add(payload, arcname=member)
    return str(path), hashlib.sha256(path.read_bytes()).hexdigest()


class TestBinaryInstall:

    def _setup(self, tmp_path, monkeypatch, member=None, digest=None):
        archive, real = _archive(tmp_path) if member is None else _archive(tmp_path, member)
        downloads: list[str] = []
        pulls: list[list[str]] = []

        def fake_download(url, destination, log):
            downloads.append(url)
            with open(archive, "rb") as src, open(destination, "wb") as dst:
                dst.write(src.read())

        monkeypatch.setattr(engine_envs, "_download", fake_download)
        monkeypatch.setattr(engine_envs, "_run", lambda command, log, env=None: pulls.append([*command, env["NEMO_SPEECH_MODEL_DIR"]]))
        monkeypatch.setattr(engine_envs.shutil, "which", lambda name: None)   # no GPU: the CPU archive
        spec = engine_envs.BinarySetup(
            archives={"cpu": ("https://example.test/cpu.tar.gz", digest or real),
                      "cuda": ("https://example.test/cuda.tar.gz", "0" * 64)},
            executable="nemo-speech", env_var="ABM_NEMO_SPEECH_BIN", pull=("pull", "magpie"),
            model_dir_var="NEMO_SPEECH_MODEL_DIR")
        return spec, downloads, pulls

    def test_downloads_unpacks_and_pulls_the_model(self, tmp_path, monkeypatch):
        spec, downloads, pulls = self._setup(tmp_path, monkeypatch)
        folder = tmp_path / "engine"
        folder.mkdir()
        variables = engine_envs._install_binary(spec, str(folder), lambda line: None)
        program = variables["ABM_NEMO_SPEECH_BIN"]
        assert downloads == ["https://example.test/cpu.tar.gz"]
        assert program.endswith(os.path.join("bin", "nemo-speech")) and os.access(program, os.X_OK)
        assert variables["NEMO_SPEECH_MODEL_DIR"] == str(folder / "models") and (folder / "models").is_dir()
        assert pulls == [[program, "pull", "magpie", str(folder / "models")]]
        assert not list(folder.glob("*.tar.gz"))   # the archive is removed

    def test_a_second_install_reuses_the_unpacked_program(self, tmp_path, monkeypatch):
        spec, downloads, _ = self._setup(tmp_path, monkeypatch)
        folder = tmp_path / "engine"
        folder.mkdir()
        engine_envs._install_binary(spec, str(folder), lambda line: None)
        engine_envs._install_binary(spec, str(folder), lambda line: None)
        assert len(downloads) == 1

    def test_checksum_mismatch_is_refused(self, tmp_path, monkeypatch):
        spec, _, pulls = self._setup(tmp_path, monkeypatch, digest="f" * 64)
        folder = tmp_path / "engine"
        folder.mkdir()
        with pytest.raises(RuntimeError, match="Checksum mismatch"):
            engine_envs._install_binary(spec, str(folder), lambda line: None)
        assert not pulls and not list(folder.glob("*.tar.gz"))

    def test_paths_outside_the_folder_are_refused(self, tmp_path, monkeypatch):
        spec, _, pulls = self._setup(tmp_path, monkeypatch, member="../escape/nemo-speech")
        folder = tmp_path / "engine"
        folder.mkdir()
        with pytest.raises(RuntimeError, match="Unsafe path"):
            engine_envs._install_binary(spec, str(folder), lambda line: None)
        assert not pulls and not (tmp_path / "escape").exists()

    def test_non_https_downloads_are_refused(self, tmp_path):
        with pytest.raises(RuntimeError, match="non-HTTPS"):
            engine_envs._download("http://example.test/x.tar.gz", str(tmp_path / "x"), lambda line: None)
