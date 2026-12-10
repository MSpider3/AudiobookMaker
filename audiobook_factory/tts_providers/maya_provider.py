"""
audiobook_factory/tts_providers/maya_provider.py
==================================================
Maya 2 Native (Maya Research): voice cloning in English and twelve Indian
languages. Apache-2.0.

Upstream: https://github.com/MayaResearch/maya2-native (package ``maya3``).
It needs Python 3.10-3.12 and torch 2.8 for CUDA 12.8, so it always runs in
an environment of its own (``engine_envs install maya``).

The narrator clip (at most 30 s, with its transcript) is registered once as
a named voice; each chunk is then one ``generate`` call. Upstream's own
sampling defaults are kept. Measured in the app on Kaggle (2 x T4, 22 s clip,
seed 1234): 2.1-2.5% word errors, about 150 words a minute, ~2.5x real time.
"""
from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING, Any

from audiobook_factory.tts_providers.base_tts_provider import (
    BaseTTSProvider,
    ProviderInfo,
    sha256_of_file,
)

if TYPE_CHECKING:
    from audiobook_factory.pipeline import AudiobookConfig

logger = logging.getLogger(__name__)

_MODEL_ID: str = "maya-research/maya2-native"
_SAMPLE_RATE: int = 24000
_MIN_REFERENCE_SECONDS: float = 0.1    # upstream rejects clips outside 0.1-30 s
_MAX_REFERENCE_SECONDS: float = 30.0
# Kaggle 2 x T4, same book and seed: a 22 s clip gave 2.1-2.5% word errors, a 6 s
# clip 5.6-5.8%, mostly whole sentences said twice.
_RECOMMENDED_MIN_SECONDS: float = 10.0
# Devanagari to Malayalam: every Indian script upstream reads.
_INDIC_FIRST, _INDIC_LAST = "\u0900", "\u0dff"
# config.language (lower case) -> upstream language code.
_LANGUAGE_CODES: dict[str, str] = {
    "english": "en", "hindi": "hi", "bengali": "bn", "tamil": "ta", "telugu": "te", "marathi": "mr",
    "gujarati": "gu", "kannada": "kn", "malayalam": "ml", "punjabi": "pa", "odia": "or", "assamese": "as",
}


class MayaTTSProvider(BaseTTSProvider):
    """Maya 2 Native bound to one device."""

    INFO = ProviderInfo(
        name="maya",
        display_name="Maya 2 Native",
        description="Voice cloning from a clip and its transcript in English and 12 Indian languages. "
                    "Apache-2.0 (commercial use).",
        license="Apache-2.0",
        commercial_use=True,
        homepage="https://github.com/MayaResearch/maya2-native",
        default_model=_MODEL_ID,
        models=(_MODEL_ID,),
        native_sample_rate=_SAMPLE_RATE,
        min_vram_gb=10.0,
        languages=tuple(name.title() for name in _LANGUAGE_CODES),
        supports_voice_clone=True,
        transcript="required",
        supports_batch=False,
        supports_seed=True,
        pip_requirements=("maya3 @ git+https://github.com/MayaResearch/maya2-native",),
        install_notes=(
            "Own environment on Python 3.12 (built with uv): python -m audiobook_factory.engine_envs install maya. "
            "Needs an NVIDIA GPU with ~10 GB free; weights (~4 GB) download on first use. Use a 10-30 s narrator "
            "clip and verify_chunks='asr' (preset 'best'): it sometimes repeats a sentence."
        ),
    )

    def __init__(
        self,
        config: "AudiobookConfig",
        device: str | None = None,
        dtype_override: str | None = None,
    ) -> None:
        super().__init__(config)
        self._device = device or getattr(config, "device", "cuda")
        self._model: Any = None
        self._voices: dict[tuple[str, str, str], str] = {}
        self._lock = threading.RLock()

    @property
    def device(self) -> str:
        return self._device

    def _ensure_initialised(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            try:
                from maya3 import Maya3TTS  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    f"Maya 2 Native is not installed ({exc}). "
                    "Run: python -m audiobook_factory.engine_envs install maya"
                ) from exc
            self.bind_device()
            logger.info("[Maya] Loading %s on %s...", _MODEL_ID, self._device)
            # One seat: chunks arrive one at a time; each extra seat costs ~0.25 GB.
            self._model = Maya3TTS.from_pretrained(_MODEL_ID, device=self._device, max_seats=1)
            self._voices = {}
            logger.info("[Maya] Ready on %s.", self._device)
            if getattr(self.config, "verify_chunks", "") != "asr":
                logger.warning(
                    "[Maya] Maya sometimes repeats a sentence, and the duration check does not catch it. "
                    "verify_chunks='asr' (preset 'best') checks each chunk with Whisper and re-synthesizes such chunks."
                )

    def cleanup(self) -> None:
        with self._lock:   # not while a chunk is being generated
            model, self._model, self._voices = self._model, None, {}
            if model is not None:
                try:
                    model.close()
                except Exception as exc:
                    logger.debug("Maya engine did not close cleanly: %s", exc)
        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:
            logger.debug("Could not empty the CUDA cache: %s", exc)

    def _language(self) -> str:
        """Upstream code for ``config.language``."""
        language = str(getattr(self.config, "language", "") or "English").strip()
        code = _LANGUAGE_CODES.get(language.lower())
        if code is None:
            raise RuntimeError(
                f"Maya 2 Native does not speak {language}. It speaks: "
                f"{', '.join(name.title() for name in _LANGUAGE_CODES)}."
            )
        return code

    def _voice_id(self, path: str, transcript: str, book_language: str) -> str:
        """Registers the clip once per (clip, transcript, language) and returns its voice id."""
        import soundfile as sf

        key = (sha256_of_file(path), transcript, book_language)
        if key in self._voices:
            return self._voices[key]
        seconds = sf.info(path).duration
        if not _MIN_REFERENCE_SECONDS <= seconds <= _MAX_REFERENCE_SECONDS:
            raise RuntimeError(
                f"Maya 2 Native takes a reference clip of {_MIN_REFERENCE_SECONDS:g}-{_MAX_REFERENCE_SECONDS:.0f} s; "
                f"this one is {seconds:.1f} s. Use a clean 3-10 s passage and its transcript."
            )
        if seconds < _RECOMMENDED_MIN_SECONDS:
            logger.warning(
                "[Maya] The reference clip is %.1f s; Maya repeats sentences more often with short clips. "
                "A clean 10-30 s passage and its transcript is recommended.", seconds,
            )
        # The clip's language is not a setting: a transcript with no Indian
        # script is an English clip (the usual narrator for an Indian-language
        # book too); curly quotes or accents do not change that.
        indic = any(_INDIC_FIRST <= ch <= _INDIC_LAST for ch in transcript)
        clip_language = book_language if indic else "en"
        voice_id = f"abm-{key[0][:12]}-{len(self._voices)}"
        self._model.register_voice(voice_id, ref_audio=path, ref_text=transcript, lang=clip_language)
        self._voices[key] = voice_id
        return voice_id

    def synthesize(
        self,
        text: str,
        voice_ref: str | bytes,
        out_path: str | None = None,
        *,
        return_bytes: bool = False,
    ) -> tuple[str | bytes, float]:
        voice_path = self.resolve_voice_path(voice_ref)
        if not voice_path:
            raise RuntimeError("Maya 2 Native clones a voice: a reference clip is required.")
        transcript = self.reference_transcript(voice_path)
        if not transcript:
            raise RuntimeError("Maya 2 Native needs the transcript of the reference clip (voice transcript setting).")
        language = self._language()
        kwargs: dict[str, Any] = {"normalize": True}   # upstream's text normalizer, as measured
        seed = getattr(self.config, "seed", -1)
        if seed is not None and int(seed) >= 0:
            kwargs["seed"] = int(seed)
        with self._lock:
            self._ensure_initialised()   # under the lock: a cleanup() cannot slip in between
            self.bind_device()
            voice = self._voice_id(voice_path, transcript, language)
            waveform = self._model.generate(text, lang=language, voice=voice, **kwargs)
        return self.finish(waveform, _SAMPLE_RATE, out_path=out_path, return_bytes=return_bytes or not out_path)
