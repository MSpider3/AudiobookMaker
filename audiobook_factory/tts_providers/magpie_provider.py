"""
audiobook_factory/tts_providers/magpie_provider.py
===================================================
MagpieTTS Multilingual 357M (NVIDIA) through NVIDIA's own C++ runtime,
NeMo-Speech.cpp: built-in voices only, no cloning, 22.05 kHz output.

Upstream: https://github.com/NVIDIA/NeMo-Speech.cpp (Apache-2.0; release
v0.3.1 pinned in ``engine_envs.SETUPS["magpie"]``), model
https://huggingface.co/nvidia/magpie_tts_multilingual_357m (NVIDIA Open Model
License, commercial use allowed).

There is no Python package: each chunk runs one command,
``nemo-speech synthesize --input <text file> --output <wav> --language <code>
--speaker <index> [--seed N] --device cpu|cuda:N --force`` (options as printed
by ``app/synthesize.cpp`` upstream). The CLI downloads and checks the model
(``nemo-speech pull magpie``: the v2607 GGUF, tokenizer files and NanoCodec)
itself; ``engine_envs install magpie`` does that once. The model is loaded
again on every call, so a chunk costs the load time plus the synthesis time.

Speakers are passed by index, which is the baked speaker id and does not depend
on the names stored in the GGUF (upstream docs/tts/models.md: v2607 speakers
0 Aria, 1 Jason, 2 John, 3 Leo, 4 Sofia).
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
from typing import TYPE_CHECKING

from audiobook_factory.tts_providers.base_tts_provider import (
    CHILD_PREEXEC_FN,
    BaseTTSProvider,
    ProviderInfo,
)

if TYPE_CHECKING:
    from audiobook_factory.pipeline import AudiobookConfig

logger = logging.getLogger(__name__)

_BINARY_VARIABLE: str = "ABM_NEMO_SPEECH_BIN"
_BINARY_NAME: str = "nemo-speech"
_SAMPLE_RATE: int = 22050
_TIMEOUT_SECONDS: float = 900.0
_MODEL: str = "nvidia/magpie_tts_multilingual_357m"
# MagpieTTS v2607 baked speaker ids (the speaker index is the argument; names are the list shown to the user).
_SPEAKERS: tuple[str, ...] = ("Aria", "Jason", "John", "Leo", "Sofia")
# config.language (lower case) -> NeMo-Speech.cpp language code. Japanese and Mandarin need build options that are
# off in the release archives, so they are not offered.
_LANGUAGES: dict[str, str] = {
    "english": "en-US", "spanish": "es", "german": "de", "french": "fr", "italian": "it", "vietnamese": "vi",
    "hindi": "hi", "arabic": "ar-MSA", "korean": "ko", "portuguese": "pt-BR",
}


def _speaker_index(requested: str) -> tuple[int, bool]:
    """Index of the speaker *requested* (name, any case), else 0; True when it matched."""
    key = (requested or "").strip().lower()
    for index, name in enumerate(_SPEAKERS):
        if name.lower() == key:
            return index, True
    return 0, False


class MagpieProvider(BaseTTSProvider):
    """MagpieTTS through the NeMo-Speech.cpp command line, bound to one device."""

    INFO = ProviderInfo(
        name="magpie",
        display_name="MagpieTTS 357M",
        description="Built-in voices, no cloning. NVIDIA's multilingual 357M model with 5 voices (Aria, Jason, "
                    "John, Leo, Sofia) in 10 languages, run by NVIDIA's C++ runtime (no PyTorch). Weights under "
                    "the NVIDIA Open Model License (commercial use allowed).",
        license="NVIDIA Open Model License (weights; commercial use allowed; code Apache-2.0)",
        commercial_use=True,
        homepage="https://huggingface.co/nvidia/magpie_tts_multilingual_357m",
        default_model=_MODEL,
        models=(_MODEL,),
        native_sample_rate=_SAMPLE_RATE,
        min_vram_gb=0.0,
        languages=tuple(name.title() for name in _LANGUAGES),
        supports_voice_clone=False,
        transcript="unused",
        supports_batch=False,
        supports_seed=True,
        supports_voice_preset=False,
        preset_voices=_SPEAKERS,
        pip_requirements=(),
        install_notes=(
            "python -m audiobook_factory.engine_envs install magpie: downloads NVIDIA's NeMo-Speech.cpp v0.3.1 "
            "(Linux x86_64, CUDA build when nvidia-smi exists, else CPU; SHA-256 checked) and the model (~1 GB, "
            "needs the system curl). Not offered: Japanese and Mandarin (off in the release build). Numbers and "
            "abbreviations are read as written (the text normaliser is not in the release build)."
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

    @property
    def device(self) -> str:
        return self._device

    @property
    def is_ready(self) -> bool:
        return self._binary() is not None

    def ensure_ready(self) -> None:
        self._require_binary()

    @staticmethod
    def _binary() -> str | None:
        path = os.environ.get(_BINARY_VARIABLE, "")
        if path and os.path.isfile(path):
            return path
        return shutil.which(_BINARY_NAME)

    def _require_binary(self) -> str:
        binary = self._binary()
        if binary is None:
            raise RuntimeError(
                f"The NeMo-Speech.cpp program ({_BINARY_NAME}) was not found. "
                "Run: python -m audiobook_factory.engine_envs install magpie"
            )
        return binary

    def _language_code(self) -> str:
        language = str(getattr(self.config, "language", "") or "English").strip().lower()
        if language not in _LANGUAGES:
            raise RuntimeError(
                f"MagpieTTS does not speak {language.title()} here. It speaks: "
                f"{', '.join(n.title() for n in _LANGUAGES)}."
            )
        return _LANGUAGES[language]

    def _command(self, binary: str, text_path: str, wav_path: str) -> list[str]:
        speaker, matched = _speaker_index(str(getattr(self.config, "tts_timbre", "") or ""))
        if not matched:   # another engine's speaker left in the settings
            self._warn_once("voice", "[Magpie] Unknown speaker '%s'; using %s.",
                            getattr(self.config, "tts_timbre", ""), _SPEAKERS[speaker])
        command = [binary, "synthesize", "--input", text_path, "--output", wav_path, "--force",
                   "--language", self._language_code(), "--speaker", str(speaker),
                   "--device", self._device if self._device.startswith("cuda") else "cpu"]
        seed = getattr(self.config, "seed", -1)
        if seed is not None and int(seed) >= 0:
            command += ["--seed", str(int(seed))]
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

        binary = self._require_binary()
        with tempfile.TemporaryDirectory(prefix="abm_magpie_") as folder:
            text_path, wav_path = os.path.join(folder, "text.txt"), os.path.join(folder, "speech.wav")
            with open(text_path, "w", encoding="utf-8") as fh:
                fh.write(text)   # a file, not an argument: a chunk may start with "-"
            command = self._command(binary, text_path, wav_path)
            try:
                result = subprocess.run(command, capture_output=True, text=True, timeout=_TIMEOUT_SECONDS,
                                        preexec_fn=CHILD_PREEXEC_FN)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(f"MagpieTTS took longer than {_TIMEOUT_SECONDS:.0f} s for one chunk.") from exc
            if result.returncode != 0 or not os.path.isfile(wav_path):
                tail = " | ".join((result.stderr or result.stdout or "").strip().splitlines()[-3:])
                raise RuntimeError(f"MagpieTTS failed (exit {result.returncode}): {tail}")
            audio, rate = sf.read(wav_path, dtype="float32")
        return self.finish(audio, int(rate), out_path=out_path, return_bytes=return_bytes or not out_path)
