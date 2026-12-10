"""
audiobook_factory/tts_providers/voxtral_provider.py
====================================================
Voxtral-4B-TTS-2603 (Mistral) through CrispASR, a community C++ runtime with
GGUF weights that fit a 16 GB Tesla T4. Built-in voices only: the open
checkpoint has no codec encoder, so it cannot clone.

Upstream facts used (read 2026-12-10):

* Runtime: https://github.com/CrispStrobe/CrispASR release v0.8.58 (MIT); the
  Linux x86_64 tarballs ``crispasr-linux-x86_64.tar.gz`` (CPU) and
  ``crispasr-linux-x86_64-cuda.tar.gz`` (CUDA) with the sha256 values below.
* Weights: https://huggingface.co/cstr/voxtral-4b-tts-GGUF at the pinned
  revision below (CC-BY-NC-4.0, inherited from mistralai/Voxtral-4B-TTS-2603).
* Command line (that model card)::

      crispasr --backend voxtral-tts -m <file>.gguf --tts "<text>" \\
               --voice <preset> --tts-output out.wav [--seed N]

  Output is 24 kHz. ``-ng`` (CPU only) is documented in the CrispASR README
  for the other backends; it is assumed to apply here.

UNVERIFIED: that v0.8.58's Linux CUDA build runs on a T4 (sm75) and supports
the voxtral-tts backend, the archive layout (the binary is searched for by
name), and speed. The engine starts one process per chunk (the model is
reloaded each time).
"""
from __future__ import annotations

import hashlib
import logging
import os
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import urllib.request
from typing import TYPE_CHECKING

from audiobook_factory.tts_providers.base_tts_provider import (
    BaseTTSProvider,
    ProviderInfo,
)

if TYPE_CHECKING:
    from audiobook_factory.pipeline import AudiobookConfig

logger = logging.getLogger(__name__)

_SAMPLE_RATE: int = 24000
_RELEASE: str = "v0.8.58"
_RELEASE_URL: str = f"https://github.com/CrispStrobe/CrispASR/releases/download/{_RELEASE}"
# (archive name, sha256) from the GitHub release assets API.
_BINARY_CPU: tuple[str, str] = (
    "crispasr-linux-x86_64.tar.gz", "aae26dc8092ebd81e37665baef6ddd8f8b405d3f5223d8a6c35b19fcebe59baf")
_BINARY_CUDA: tuple[str, str] = (
    "crispasr-linux-x86_64-cuda.tar.gz", "43dfc055a184fa320acd4d0a189ce8ab6d871a13d3f1cf91e32ba4e46f3d44a9")
_WEIGHTS_REVISION: str = "aec6a93fb3a1dcb6c71ead7132ecc97a0a42cfa6"
_WEIGHTS_URL: str = f"https://huggingface.co/cstr/voxtral-4b-tts-GGUF/resolve/{_WEIGHTS_REVISION}"
# model id -> file sha256 (Hugging Face LFS metadata).
_MODELS: dict[str, str] = {
    "voxtral-4b-tts-q4_k.gguf": "8cde56a6506dd78bf143352e96502e76d951ce506e9dfbeec92666c16bbed53b",
    "voxtral-4b-tts-q8_0.gguf": "75c8049e1242b288caffae27211c415c4a6c647bc9c00a3eda3b56daab90dfb9",
}
_DEFAULT_MODEL: str = "voxtral-4b-tts-q4_k.gguf"
_SYNTHESIS_TIMEOUT_S: float = 900.0
_DOWNLOAD_TIMEOUT_S: float = 60.0

_PRESETS: tuple[str, ...] = (
    "neutral_female", "neutral_male", "casual_female", "casual_male", "cheerful_female", "ar_male",
    "de_female", "de_male", "es_female", "es_male", "fr_female", "fr_male", "hi_female", "hi_male",
    "it_female", "it_male", "nl_female", "nl_male", "pt_female", "pt_male",
)
# config.language (lower case) -> default voice for that language.
_LANGUAGES: dict[str, str] = {
    "english": "neutral_female", "french": "fr_female", "german": "de_female", "spanish": "es_female",
    "italian": "it_female", "portuguese": "pt_female", "dutch": "nl_female", "arabic": "ar_male",
    "hindi": "hi_female",
}


def _home() -> str:
    return os.environ.get("ABM_VOXTRAL_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "audiobookmaker", "voxtral")


def _fetch(url: str, destination: str, sha256: str) -> None:
    """Downloads *url* to *destination*; refuses a file whose sha256 differs."""
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    handle, partial = tempfile.mkstemp(dir=os.path.dirname(destination), suffix=".part")
    digest = hashlib.sha256()
    try:
        with os.fdopen(handle, "wb") as out, urllib.request.urlopen(url, timeout=_DOWNLOAD_TIMEOUT_S) as reply:
            while block := reply.read(1 << 20):
                digest.update(block)
                out.write(block)
        if digest.hexdigest() != sha256:
            raise RuntimeError(f"Checksum mismatch for {url}: got {digest.hexdigest()}, expected {sha256}.")
        os.replace(partial, destination)
    finally:
        if os.path.exists(partial):
            os.remove(partial)


def _cuda12_lib_dirs() -> list[str]:
    """Folders of the pip ``nvidia-*-cu12`` runtime libraries the CUDA build of CrispASR links against.

    Kaggle's system CUDA is 13, so without these the binary quietly falls back to the CPU (~10x slower).
    """
    found: list[str] = []
    for root in sys.path:
        for sub, lib in (("cuda_runtime", "libcudart.so.12"), ("cublas", "libcublas.so.12")):
            folder = os.path.join(root or ".", "nvidia", sub, "lib")
            if folder not in found and os.path.exists(os.path.join(folder, lib)):
                found.append(folder)
    return found


def _cuda_fallback_reason(stderr: str) -> str:
    return next((line.strip() for line in stderr.splitlines() if "CUDA backend not available" in line), "")


def _unpack(archive: str, folder: str) -> None:
    """Extracts a tarball, refusing members and links that would land outside *folder*."""
    root = os.path.realpath(folder)

    def inside(path: str) -> bool:
        real = os.path.realpath(path)
        return real == root or real.startswith(root + os.sep)

    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        for member in members:
            target = os.path.join(root, member.name)
            link = os.path.join(os.path.dirname(target), member.linkname) if member.issym() else (
                os.path.join(root, member.linkname) if member.islnk() else target)
            if not (inside(target) and inside(link)) or member.isdev():
                raise RuntimeError(f"Unsafe entry in {archive}: {member.name}")
        # members were checked above; "filter" exists from Python 3.12 (and 3.10.12+), where it avoids a warning
        extra = {"filter": "fully_trusted"} if hasattr(tarfile, "fully_trusted_filter") else {}
        tar.extractall(folder, members=members, **extra)


def _find_binary(folder: str) -> str | None:
    for current, _, files in os.walk(folder):
        if "crispasr" in files:
            return os.path.join(current, "crispasr")
    return None


class VoxtralProvider(BaseTTSProvider):
    """Voxtral TTS (CrispASR GGUF) bound to one device."""

    INFO = ProviderInfo(
        name="voxtral",
        display_name="Voxtral TTS (experimental)",
        description="Built-in voices, no cloning: 20 presets in 9 languages from Mistral's Voxtral-4B-TTS-2603, "
                    "run as a 4-bit GGUF through the community CrispASR program. Experimental on T4: not verified "
                    "on Linux. Non-commercial use only: CC BY-NC 4.0 (some Hugging Face ports are tagged "
                    "Apache-2.0 by mistake).",
        license="CC BY-NC 4.0 (weights); CrispASR runtime MIT",
        commercial_use=False,
        homepage="https://huggingface.co/mistralai/Voxtral-4B-TTS-2603",
        default_model=_DEFAULT_MODEL,
        models=tuple(_MODELS),
        native_sample_rate=_SAMPLE_RATE,
        min_vram_gb=6.0,
        languages=tuple(name.title() for name in _LANGUAGES),
        supports_voice_clone=False,
        transcript="unused",
        supports_batch=False,
        supports_seed=True,
        supports_voice_preset=False,
        preset_voices=_PRESETS,
        pip_requirements=(),
        install_notes=(
            f"python -m audiobook_factory.engine_envs install voxtral (records the engine; no Python packages). "
            f"On first use it downloads CrispASR {_RELEASE} (45-280 MB) and the 2.4 GB Q4_K weights from "
            f"Hugging Face into ~/.cache/audiobookmaker/voxtral (override: ABM_VOXTRAL_DIR), checking sha256. "
            "Set ABM_CRISPASR_BIN to use your own crispasr binary. Linux x86_64 only."
        ),
    )

    def __init__(
        self,
        config: "AudiobookConfig",
        device: str | None = None,
        dtype_override: str | None = None,
    ) -> None:
        super().__init__(config)
        self._device = device or getattr(config, "device", None) or "cpu"
        self._binary: str | None = None
        self._weights: str | None = None
        self._lock = threading.RLock()

    @property
    def device(self) -> str:
        return self._device

    @property
    def is_ready(self) -> bool:
        return self._binary is not None and self._weights is not None

    def _book_voice(self) -> str:
        language = str(getattr(self.config, "language", "") or "English").strip().lower()
        if language not in _LANGUAGES:
            raise RuntimeError(
                f"Voxtral TTS does not speak {language.title()}. It speaks: "
                f"{', '.join(n.title() for n in _LANGUAGES)}."
            )
        requested = str(getattr(self.config, "tts_timbre", "") or "").strip()
        if requested in _PRESETS:
            return requested
        voice = _LANGUAGES[language]
        if requested:
            self._warn_once(f"voice:{requested}", "[Voxtral] No preset voice %r; using %r.", requested, voice)
        return voice

    def _ensure_binary(self) -> str:
        override = os.environ.get("ABM_CRISPASR_BIN")
        if override:
            if not os.access(override, os.X_OK):
                raise RuntimeError(f"ABM_CRISPASR_BIN={override} is not an executable file.")
            return override
        name, sha256 = _BINARY_CUDA if self._device.startswith("cuda") else _BINARY_CPU
        folder = os.path.join(_home(), _RELEASE, name.removesuffix(".tar.gz"))
        found = _find_binary(folder) if os.path.isdir(folder) else None
        if found is None:
            archive = os.path.join(_home(), _RELEASE, name)
            try:
                _fetch(f"{_RELEASE_URL}/{name}", archive, sha256)
                _unpack(archive, folder)
            except OSError as exc:
                raise RuntimeError(f"CrispASR {_RELEASE} ({name}) could not be downloaded or unpacked: {exc}") from exc
            found = _find_binary(folder)
            if found is None:
                raise RuntimeError(f"No 'crispasr' program inside {name}; set ABM_CRISPASR_BIN to your own build.")
        mode = os.stat(found).st_mode
        os.chmod(found, mode | stat.S_IXUSR)
        return found

    def _ensure_weights(self) -> str:
        model = self.resolve_model_id()
        path = os.path.join(_home(), model)
        if not os.path.exists(path):
            logger.info("[Voxtral] Downloading %s ...", model)
            try:
                _fetch(f"{_WEIGHTS_URL}/{model}", path, _MODELS[model])
            except OSError as exc:
                raise RuntimeError(f"Voxtral weights {model} could not be downloaded: {exc}") from exc
        return path

    def _ensure_initialised(self) -> None:
        with self._lock:
            if self._binary is None:
                self._binary = self._ensure_binary()
            self._weights = self._ensure_weights()

    def cleanup(self) -> None:
        self._binary = self._weights = None

    def _command(self, text: str, voice: str, wav: str) -> list[str]:
        command = [self._binary or "", "--backend", "voxtral-tts", "-m", self._weights or "",
                   "--tts", text, "--voice", voice, "--tts-output", wav]
        seed = getattr(self.config, "seed", -1)
        if seed is not None and int(seed) >= 0:
            command += ["--seed", str(int(seed))]
        if not self._device.startswith("cuda"):
            command.append("-ng")
        return command

    def synthesize(
        self,
        text: str,
        voice_ref: str | bytes,
        out_path: str | None = None,
        *,
        return_bytes: bool = False,
    ) -> tuple[str | bytes, float]:
        import soundfile as sf

        voice = self._book_voice()
        self._ensure_initialised()
        # A text starting with "-" would be read as an option.
        text = text.strip().lstrip("-–— ")
        env = dict(os.environ)
        if self._device.startswith("cuda"):
            env["CUDA_VISIBLE_DEVICES"] = str(self._cuda_index())
        cuda_libs = _cuda12_lib_dirs() if self._device.startswith("cuda") else []
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            p for p in (os.path.dirname(self._binary or ""), *cuda_libs, env.get("LD_LIBRARY_PATH", "")) if p)
        with tempfile.TemporaryDirectory(prefix="abm_voxtral_") as scratch:
            wav = os.path.join(scratch, "out.wav")
            try:
                result = subprocess.run(self._command(text, voice, wav), env=env, capture_output=True, text=True,
                                        timeout=_SYNTHESIS_TIMEOUT_S, check=False)
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise RuntimeError(f"CrispASR failed to run: {exc}") from exc
            if result.returncode != 0 or not os.path.exists(wav):
                tail = (result.stderr or result.stdout or "").strip()[-600:]
                raise RuntimeError(f"CrispASR exited with {result.returncode} on {self._device}: {tail}")
            if self._device.startswith("cuda") and "CUDA backend not available" in (result.stderr or ""):
                logger.warning("[Voxtral] CrispASR ran on the CPU, not %s (about 10x slower): %s", self._device,
                               _cuda_fallback_reason(result.stderr))
            audio, rate = sf.read(wav, dtype="float32")
        if int(rate) != _SAMPLE_RATE:
            logger.warning("[Voxtral] CrispASR wrote %d Hz, not the documented %d Hz; using %d.",
                           rate, _SAMPLE_RATE, rate)
        return self.finish(audio, int(rate), out_path=out_path, return_bytes=return_bytes or not out_path)
