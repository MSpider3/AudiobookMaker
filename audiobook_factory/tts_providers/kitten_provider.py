"""
audiobook_factory/tts_providers/kitten_provider.py
===================================================
Kitten TTS 2 (KittenML): the 1.7B speech language model (voice cloning from a
5-30 s clip, 115 built-in voices) and the small mini / nano / pico models
(built-in voices only).

Upstream: https://github.com/KittenML/KittenTTS (PyPI ``kittenml`` 0.9.9; API:
docs/api.md and docs/kitten-tts-2-tiny.md in that repository).

* ``KittenTTS(model_id, device=..., [backend="torch"])`` loads whichever family
  the repository's ``config.json`` declares; ``model.sample_rate`` is 24 kHz.
* 1.7B: ``generate(text, voice=<name>)`` or ``generate(text, reference=<clip
  path>[, reference_text=...])`` (exactly one of the two; without a
  transcript upstream runs Whisper on the clip), ``normalize=`` (English-tuned
  text expansion), ``advanced={"seed": n}``. The voice carries the language.
* mini / nano / pico: ``generate(text, voice=..., language=<code>, speed=)``;
  ``available_voices`` is a dict ``{language code: [names]}``. ONNX on CPU by
  default, ``backend="torch"`` for CUDA.

The package needs ``misaki>=0.9.4``, which runs on Python <3.13 only, so the
engine lives in its own Python 3.12 environment (``engine_envs install kitten``).
"""
from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING, Any

from audiobook_factory.tts_providers.base_tts_provider import (
    BaseTTSProvider,
    ProviderInfo,
)

if TYPE_CHECKING:
    from audiobook_factory.pipeline import AudiobookConfig

logger = logging.getLogger(__name__)

_LARGE_MODEL: str = "KittenML/kitten-tts-2"
_SMALL_MODELS: tuple[str, ...] = (
    "KittenML/kitten-tts-2-mini", "KittenML/kitten-tts-2-nano", "KittenML/kitten-tts-2-pico",
)
# Pinned Hugging Face commits as of 2026-12-11: KittenTTS accepts a local directory, so each is fetched here.
_REVISIONS: dict[str, str] = {
    _LARGE_MODEL: "c93cb7c271baa51d9ae8204d5277988906f235a2",
    "KittenML/kitten-tts-2-mini": "8e89ae2a718ee4bb893c67d67657e520e6112faf",
    "KittenML/kitten-tts-2-nano": "0843ae614780b04e4260c91b601e374c4b81250d",
    "KittenML/kitten-tts-2-pico": "a5632deac7d92f6178db814d933eba746a97f2dc",
}
# kittenml fetches the 1.7B's vocoder (chatterbox-turbo s3gen weights) itself, without a revision.
_VOCODER_REPO: str = "ResembleAI/chatterbox-turbo"
_VOCODER_REVISION: str = "749d1c1a46eb10492095d68fbcf55691ccf137cd"   # as of 2026-12-13 (unchanged since 2025-12-15)
_SAMPLE_RATE: int = 24000
_MIN_REFERENCE_SECONDS: float = 5.0    # upstream asks for 5-30 s of one speaker
_MAX_REFERENCE_SECONDS: float = 30.0
_DEFAULT_VOICE: str = "Bella"
# config.language (lower case) -> (code of the small models, built-in language voice of the 1.7B or "").
_LANGUAGES: dict[str, tuple[str, str]] = {
    "english": ("en", ""), "german": ("de", "German"), "spanish": ("es", "Spanish"),
    "italian": ("it", "Italian"), "portuguese": ("pt", "Portuguese"), "russian": ("ru", "Russian"),
    "hindi": ("hi", "Hindi"), "french": ("fr", "French"), "chinese": ("zh", "Chinese"),
    "arabic": ("ar", "Arabic"),
}
# The 1.7B's English character voices (docs/voices-and-expression.md); the 1.7B also has per-language voices.
_PRESETS: tuple[str, ...] = (
    "Bella", "Jasper", "Luna", "Bruno", "Rosie", "Hugo", "Kiki", "Leo", "Matthew", "Elliot", "Willow",
    "Dolores", "Victor", "Dante", "Alfred", "Saoirse", "Claire", "Raven", "Marcus", "Herbert", "Diana",
    "Laurence", "Maeve", "Walter", "Edith", "Miles", "Grace", "Reginald", "Iris", "Frank", "Serena",
    "Julian", "Eleanor", "Otis", "Vincent", "Martha", "Sable", "Victoria",
)


def _download(model_id: str) -> str:
    """The pinned repository in a local folder, with only the files the Python backend reads.

    For the 1.7B model that is the file list kittenml itself fetches (about 1 GB of its 8 GB repo:
    the packed weights, not the bf16 copy or the llama.cpp bundle); the small repos are fetched whole.
    """
    import json

    from huggingface_hub import hf_hub_download, snapshot_download

    revision = _REVISIONS.get(model_id)
    patterns: list[str] | None = None
    if model_id == _LARGE_MODEL:
        try:
            from kittenml.get_model import _kitten2_files  # type: ignore  # kittenml==0.9.9 (requirements)
            with open(hf_hub_download(repo_id=model_id, filename="config.json", revision=revision),
                      encoding="utf-8") as fh:
                patterns = _kitten2_files(json.load(fh))
        except (ImportError, OSError, ValueError) as exc:
            logger.warning("[Kitten] Could not narrow the download (%s); fetching all but cpp/.", exc)
    if patterns:
        return snapshot_download(repo_id=model_id, revision=revision, allow_patterns=patterns)
    # "cpp/*" is the llama.cpp bundle; the Python backend never reads it.
    return snapshot_download(repo_id=model_id, revision=revision, ignore_patterns=["cpp/*"])


def _pin_vocoder() -> None:
    """Makes kittenml's own download of the vocoder weights use the pinned revision."""
    import importlib

    try:
        vocoder = importlib.import_module("kittenml.kittentts2.vocoder")   # kittenml==0.9.9 (requirements)
    except ImportError as exc:
        logger.warning("[Kitten] Could not pin the vocoder download (%s).", exc)
        return
    fetch = vocoder.hf_hub_download
    if getattr(fetch, "abm_pinned", False):
        return

    def pinned(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("repo_id", args[0] if args else None) == _VOCODER_REPO:
            kwargs.setdefault("revision", _VOCODER_REVISION)
        return fetch(*args, **kwargs)

    pinned.abm_pinned = True  # type: ignore[attr-defined]
    vocoder.hf_hub_download = pinned


class KittenTTSProvider(BaseTTSProvider):
    """Kitten TTS 2 bound to one device."""

    INFO = ProviderInfo(
        name="kitten",
        display_name="Kitten TTS 2",
        description="1.7B model: clones a voice from a 5-30 s clip (transcript optional) or uses 115 built-in "
                    "voices; ~8 GB. Weights under the Stellon Labs Community License: commercial use only below "
                    "USD 1M annual revenue or cumulative funding, attribution required. The small mini/nano/pico "
                    "models (built-in voices, CPU) have a disputed licence: their cards say Apache-2.0, the "
                    "README says Stellon Labs (upstream issue #203).",
        license="Stellon Labs Community License (1.7B weights; commercial use only below USD 1M annual revenue "
                "or funding, attribution required; code Apache-2.0)",
        commercial_use=True,
        homepage="https://github.com/KittenML/KittenTTS",
        default_model=_LARGE_MODEL,
        models=(_LARGE_MODEL, *_SMALL_MODELS),
        native_sample_rate=_SAMPLE_RATE,
        min_vram_gb=8.0,
        languages=tuple(name.title() for name in _LANGUAGES),
        supports_voice_clone=True,
        transcript="optional",
        supports_batch=False,
        supports_seed=True,
        supports_voice_preset=False,
        preset_voices=_PRESETS,
        pip_requirements=("kittenml==0.9.9",),
        install_notes=(
            "Own environment on Python 3.12 (built with uv): python -m audiobook_factory.engine_envs install kitten. "
            "The 1.7B needs ~8 GB of GPU memory (weights ~2 GB download). The reference clip must be 5-30 s; "
            "without a transcript upstream transcribes it with Whisper (extra download). Text normalisation is "
            "English-tuned, so it is switched off for other languages."
        ),
    )

    def __init__(
        self,
        config: "AudiobookConfig",
        device: str | None = None,
        dtype_override: str | None = None,
    ) -> None:
        super().__init__(config)
        self._device = device or getattr(config, "device", None) or "cuda"
        self._model: Any = None
        self._model_id: str = ""
        self._lock = threading.RLock()

    @property
    def device(self) -> str:
        return self._device

    def _is_large(self) -> bool:
        return self._model_id == _LARGE_MODEL

    def _ensure_initialised(self) -> None:
        model_id = self.resolve_model_id()
        with self._lock:
            if self._model is not None and self._model_id == model_id:
                return
            try:
                from kittenml import KittenTTS  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    f"Kitten TTS is not installed ({exc}). Run: python -m audiobook_factory.engine_envs install kitten"
                ) from exc
            self.bind_device()
            logger.info("[Kitten] Loading %s on %s...", model_id, self._device)
            kwargs: dict[str, Any] = {"device": self._device}
            if model_id != _LARGE_MODEL and self._device.startswith("cuda"):
                kwargs["backend"] = "torch"   # the small models are ONNX on CPU unless asked for torch
            elif model_id != _LARGE_MODEL:
                kwargs["device"] = "cpu"
            else:
                _pin_vocoder()
            self._model, self._model_id = KittenTTS(_download(model_id), **kwargs), model_id
            logger.info("[Kitten] Ready on %s.", self._device)

    def cleanup(self) -> None:
        with self._lock:
            self._model, self._model_id = None, ""
        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:
            logger.debug("Could not empty the CUDA cache: %s", exc)

    def _book_language(self) -> tuple[str, str]:
        language = str(getattr(self.config, "language", "") or "English").strip().lower()
        if language not in _LANGUAGES:
            raise RuntimeError(
                f"Kitten TTS does not speak {language.title()} here. It speaks: "
                f"{', '.join(n.title() for n in _LANGUAGES)}."
            )
        return _LANGUAGES[language]

    def _check_reference(self, path: str) -> None:
        import soundfile as sf

        seconds = sf.info(path).duration
        if not _MIN_REFERENCE_SECONDS <= seconds <= _MAX_REFERENCE_SECONDS:
            raise RuntimeError(
                f"Kitten TTS takes a reference clip of {_MIN_REFERENCE_SECONDS:g}-{_MAX_REFERENCE_SECONDS:.0f} s; "
                f"this one is {seconds:.1f} s. Use a clean passage of one speaker."
            )

    def _large_request(self, voice_path: str | None, code_voice: str) -> dict[str, Any]:
        """Keyword arguments of ``generate`` for the 1.7B model."""
        request: dict[str, Any] = {"normalize": self._book_language()[0] == "en"}   # normalizer is English-tuned
        if voice_path:
            self._check_reference(voice_path)
            request["reference"] = voice_path
            transcript = self.reference_transcript(voice_path)
            if transcript:
                request["reference_text"] = transcript
        else:
            requested = str(getattr(self.config, "tts_timbre", "") or "").strip()
            language_voices = {v.lower(): v for _, v in _LANGUAGES.values() if v}
            known = {**{name.lower(): name for name in _PRESETS}, **language_voices}
            voice = known.get(requested.lower())
            if code_voice and voice not in language_voices.values():
                # Upstream: "the voice carries the language"; an English voice reads German badly.
                if voice:
                    self._warn_once(f"voice:{voice}", "[Kitten] '%s' is an English voice; using the '%s' voice "
                                    "for this book's language.", voice, code_voice)
                voice = code_voice
            request["voice"] = voice or _DEFAULT_VOICE
        seed = getattr(self.config, "seed", -1)
        if seed is not None and int(seed) >= 0:
            request["advanced"] = {"seed": int(seed)}
        return request

    def _small_request(self) -> dict[str, Any]:
        """Keyword arguments of ``generate`` for mini / nano / pico."""
        code = self._book_language()[0]
        languages = list(getattr(self._model, "languages", None) or [])
        if languages and code not in languages:
            raise RuntimeError(
                f"{self._model_id} does not speak {code}. It speaks: {', '.join(languages)}."
            )
        request: dict[str, Any] = {"language": code}
        requested = str(getattr(self.config, "tts_timbre", "") or "").strip()
        voices = getattr(self._model, "available_voices", None) or {}
        names = voices.get(code, []) if isinstance(voices, dict) else list(voices)
        match = next((n for n in names if n.lower() == requested.lower()), None)
        if match:
            request["voice"] = match   # otherwise upstream's first voice of the language
        return request

    def synthesize(
        self,
        text: str,
        voice_ref: str | bytes,
        out_path: str | None = None,
        *,
        return_bytes: bool = False,
    ) -> tuple[str | bytes, float]:
        voice_path = self.resolve_voice_path(voice_ref)
        with self._lock:
            self._ensure_initialised()   # under the lock: a cleanup() cannot slip in between
            self.bind_device()
            if self._is_large():
                code_voice = self._book_language()[1]
                waveform = self._model.generate(text, **self._large_request(voice_path, code_voice))
            else:
                waveform = self._model.generate(text, **self._small_request())
        return self.finish(waveform, _SAMPLE_RATE, out_path=out_path, return_bytes=return_bytes or not out_path)
