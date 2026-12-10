"""
audiobook_factory/tts_providers/pocket_provider.py
===================================================
Pocket TTS (Kyutai): a 100M-parameter engine that clones a voice from a clip
(the transcript is not used) or speaks with one of 27 built-in voices.

Upstream: https://github.com/kyutai-labs/pocket-tts (PyPI ``pocket-tts`` 4.0.1,
code MIT, weights CC-BY-4.0).

* ``TTSModel.load_model(language=...)`` tries the gated ``kyutai/pocket-tts``
  repository (voice cloning; needs an accepted licence and a Hugging Face
  token) and itself falls back to the ungated
  ``kyutai/pocket-tts-without-voice-cloning`` (``model.has_voice_cloning`` is
  then False; the built-in voices still work).
* ``get_state_for_audio_prompt(<clip path> | <voice name>)`` then
  ``generate_audio(state, text)`` returns a 1-D float tensor at
  ``model.sample_rate`` (24 kHz). Long text is chunked inside upstream.
* No device option: the model is a plain ``nn.Module``, so a CUDA device is
  used by ``.to(device)`` (README "Running on GPU": ~2.6x faster than CPU on
  a Tesla T4). Generation is not thread-safe, hence one lock per instance.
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

_GATED_MODEL: str = "kyutai/pocket-tts"
_OPEN_MODEL: str = "kyutai/pocket-tts-without-voice-cloning"
_DEFAULT_VOICE: str = "alba"
# config.language (lower case) -> upstream language config name.
_LANGUAGES: tuple[str, ...] = ("english", "french", "german", "portuguese", "italian", "spanish", "dutch")

# Licences from https://huggingface.co/kyutai/tts-voices (README); the four
# voices that live in the gated repository state none.
_NON_COMMERCIAL: frozenset[str] = frozenset({"cosette", "jean"})
_LICENCE_UNKNOWN: frozenset[str] = frozenset({"giovanni", "lola", "juergen", "rafael", "daan"})
_VOICE_NAMES: tuple[str, ...] = (
    "alba", "anna", "azelma", "bill_boerst", "caro_davy", "charles", "cosette", "eponine", "estelle", "eve",
    "fantine", "george", "jane", "javert", "jean", "marius", "mary", "michael", "paul", "peter_yearsley",
    "stuart_bell", "vera", "daan", "giovanni", "juergen", "lola", "rafael",
)


def _label(name: str) -> str:
    """Name shown in the speaker list, with its licence caveat."""
    if name in _NON_COMMERCIAL:
        return f"{name} (Non-commercial use only)"
    if name in _LICENCE_UNKNOWN:
        return f"{name} (licence unknown)"
    return name


_PRESETS: tuple[str, ...] = tuple(_label(name) for name in _VOICE_NAMES)


def _voice_key(label: str) -> str:
    """Upstream voice name for a speaker-list entry (drops the licence note)."""
    return label.split(" (")[0].strip().lower().replace(" ", "_")


class PocketTTSProvider(BaseTTSProvider):
    """Pocket TTS bound to one device."""

    INFO = ProviderInfo(
        name="pocket",
        display_name="Pocket TTS",
        description="Small and fast (100M): clones a voice from a clip, no transcript needed, or uses built-in "
                    "voices. Weights CC-BY-4.0 (attribution: Kyutai). Cloning needs the gated kyutai/pocket-tts "
                    "model (accept its terms, log in to Hugging Face); without access only the built-in voices "
                    "work. Voices marked Non-commercial use only are CC BY-NC 4.0.",
        license="CC-BY-4.0 (weights; code MIT)",
        commercial_use=True,
        homepage="https://github.com/kyutai-labs/pocket-tts",
        default_model=_GATED_MODEL,
        models=(_GATED_MODEL, _OPEN_MODEL),
        native_sample_rate=24000,
        min_vram_gb=0.0,
        languages=tuple(name.title() for name in _LANGUAGES),
        supports_voice_clone=True,
        transcript="unused",
        supports_batch=False,
        supports_seed=True,
        supports_voice_preset=False,
        preset_voices=_PRESETS,
        pip_requirements=("pocket-tts==4.0.1",),
        install_notes=(
            "python -m audiobook_factory.engine_envs install pocket. Voice cloning needs the gated model: accept "
            "https://huggingface.co/kyutai/pocket-tts and log in (hf auth login or HF_TOKEN); otherwise the "
            "built-in voices of kyutai/pocket-tts-without-voice-cloning are used. Runs on CPU or GPU."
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
        self._model: Any = None
        self._language: str = ""
        self._states: dict[tuple[str, str], Any] = {}
        self._lock = threading.RLock()

    @property
    def device(self) -> str:
        return self._device

    def _book_language(self) -> str:
        language = str(getattr(self.config, "language", "") or "English").strip().lower()
        if language not in _LANGUAGES:
            raise RuntimeError(
                f"Pocket TTS does not speak {language.title()}. It speaks: {', '.join(n.title() for n in _LANGUAGES)}."
            )
        return language

    def _ensure_initialised(self) -> None:
        language = self._book_language()
        with self._lock:
            if self._model is not None and self._language == language:
                return
            try:
                from pocket_tts import TTSModel  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    f"Pocket TTS is not installed ({exc}). Run: python -m audiobook_factory.engine_envs install pocket"
                ) from exc
            logger.info("[Pocket] Loading the %s model on %s...", language, self._device)
            model = TTSModel.load_model(language=language)
            if self._device.startswith("cuda"):
                model = model.to(self._device)
            if not getattr(model, "has_voice_cloning", True):
                logger.warning(
                    "[Pocket] Voice cloning needs the gated model: accept its licence at "
                    "https://huggingface.co/%s and set HF_TOKEN; using a built-in voice (%s, built-in voices only), "
                    "so the narrator will not sound like the reference clip.",
                    _GATED_MODEL, _OPEN_MODEL,
                )
            self._model, self._language, self._states = model, language, {}
            logger.info("[Pocket] Ready on %s.", self._device)

    def cleanup(self) -> None:
        with self._lock:
            self._model, self._states = None, {}
        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:
            logger.debug("Could not empty the CUDA cache: %s", exc)

    def _voice_state(self, voice_path: str | None) -> Any:
        """Conditioned state for the clip (cloning) or the chosen built-in voice; cached."""
        if voice_path and not getattr(self._model, "has_voice_cloning", True):
            self._warn_once(
                "no-clone",
                "[Pocket] Voice cloning is unavailable without the gated model; using a built-in voice instead.",
            )
            voice_path = None
        if voice_path:
            key = ("clip", sha256_of_file(voice_path))
            source: str = voice_path
        else:
            name = _voice_key(str(getattr(self.config, "tts_timbre", "") or "")) or _DEFAULT_VOICE
            if name not in _VOICE_NAMES:   # e.g. another engine's speaker left in the settings
                self._warn_once(f"voice:{name}", "[Pocket] No built-in voice '%s'; using '%s'.", name, _DEFAULT_VOICE)
                name = _DEFAULT_VOICE
            key, source = ("voice", name), name
        if key not in self._states:
            # truncate: upstream cuts an over-long clip to 30 s instead of exhausting memory
            self._states[key] = (
                self._model.get_state_for_audio_prompt(source, truncate=True) if key[0] == "clip"
                else self._model.get_state_for_audio_prompt(source)
            )
        return self._states[key]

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
            self._ensure_initialised()
            self.seed_everything()
            state = self._voice_state(voice_path)
            waveform = self._model.generate_audio(state, text)   # copy_state=True keeps the voice reusable
            rate = int(getattr(self._model, "sample_rate", 0) or 24000)
        return self.finish(waveform, rate, out_path=out_path, return_bytes=return_bytes or not out_path)
