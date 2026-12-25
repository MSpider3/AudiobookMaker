"""
audiobook_factory/tts_providers/chatterbox_provider.py
=======================================================
Chatterbox Multilingual v3 (Resemble AI): voice cloning from a short clip in
23 languages. Code and weights MIT (HF ``ResembleAI/chatterbox``, not gated).

Upstream: https://github.com/resemble-ai/chatterbox (package ``chatterbox-tts``;
the v3 checkpoint option is only on master, not in PyPI 0.1.7, so it is pinned to a
master commit). It pins torch 2.6.0 and transformers 5.2.0, which the main environment
cannot share, so it always runs in an environment of its own
(``engine_envs install chatterbox``). The upstream README calls the project
retired research (Aug 2026): it works, but expect no further updates.

Each chunk is one ``generate`` call; the clip is re-encoded per call by
upstream. fp32 (no official fp16); the 0.5B model fits a T4.
"""
from __future__ import annotations

import inspect
import logging
import os
import threading
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from audiobook_factory.tts_providers.base_tts_provider import DIALOGUE_DELIVERY_OPTION, BaseTTSProvider, ProviderInfo

if TYPE_CHECKING:
    from audiobook_factory.pipeline import AudiobookConfig

logger = logging.getLogger(__name__)

_MODEL_ID: str = "ResembleAI/chatterbox"
_REVISION: str = "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18"  # ResembleAI/chatterbox as of 2026-12-11
_T3_FILE: str = "t3_mtl23ls_v3.safetensors"   # file of _T3_MODEL in the repo
_T3_MODEL: str = "v3"   # omitting it loads v2 (upstream's code default)
# Upstream generate() caps every call at 1000 speech tokens of 40 ms (mtl_tts.py, not configurable)
# and trims the last token, so a take this long was cut off (or never stopped).
_CAPPED_TAKE_SECONDS: float = (1000 - 2) * 0.04
# config.language (lower case) -> upstream language_id (mtl_tts.SUPPORTED_LANGUAGES).
_LANGUAGE_CODES: dict[str, str] = {
    "arabic": "ar", "danish": "da", "german": "de", "greek": "el", "english": "en", "spanish": "es",
    "finnish": "fi", "french": "fr", "hebrew": "he", "hindi": "hi", "italian": "it", "japanese": "ja",
    "korean": "ko", "malay": "ms", "dutch": "nl", "norwegian": "no", "polish": "pl", "portuguese": "pt",
    "russian": "ru", "swedish": "sv", "swahili": "sw", "turkish": "tr", "chinese": "zh",
}


def _load_model(model_cls: Any, device: str) -> Any:
    """Load with the v3 checkpoint when this install's ``from_pretrained`` accepts ``t3_model``."""
    try:
        accepted = inspect.signature(model_cls.from_pretrained).parameters
    except (TypeError, ValueError):   # no introspectable signature: try v3 and let it fail loudly
        accepted = {"t3_model": None}
    if "t3_model" in accepted or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in accepted.values()):
        if hasattr(model_cls, "from_local"):   # upstream's from_pretrained hardcodes revision="main": pin it here
            from huggingface_hub import snapshot_download
            checkpoint = snapshot_download(
                repo_id=_MODEL_ID, revision=_REVISION, token=os.getenv("HF_TOKEN"),
                allow_patterns=["ve.pt", _T3_FILE, "s3gen.pt", "grapheme_mtl_merged_expanded_v1.json",
                                "conds.pt", "Cangjie5_TC.json"])
            return model_cls.from_local(checkpoint, device, t3_model=_T3_MODEL)
        return model_cls.from_pretrained(device, t3_model=_T3_MODEL)
    logger.warning("Chatterbox v3 not available in this install; using v2")
    return model_cls.from_pretrained(device)


class ChatterboxProvider(BaseTTSProvider):
    """Chatterbox Multilingual v3 bound to one device."""

    INFO = ProviderInfo(
        name="chatterbox",
        display_name="Chatterbox Multilingual v3",
        description="Voice cloning from a clip (no transcript needed) in 23 languages, 0.5B, fits a T4. "
                    "MIT (commercial use). Upstream calls the project retired research (Aug 2026).",
        license="MIT",
        commercial_use=True,
        homepage="https://github.com/resemble-ai/chatterbox",
        default_model=_MODEL_ID,
        models=(_MODEL_ID,),
        native_sample_rate=24000,
        min_vram_gb=6.0,
        languages=tuple(name.title() for name in _LANGUAGE_CODES),
        supports_voice_clone=True,
        transcript="unused",
        supports_batch=False,
        supports_seed=True,
        options=(
            replace(DIALOGUE_DELIVERY_OPTION,
                    help="Experimental, for English, Spanish, French, German, Italian and Portuguese: angry, tense, soft or shouted dialogue is read with a little "
                         "more or less of the engine's own exaggeration setting."),
        ),
        pip_requirements=("chatterbox-tts @ git+https://github.com/resemble-ai/chatterbox@ab55923c27757c90cfcc407baa57dc25a7d25217",),
        install_notes=(
            "Own environment on Python 3.12 (built with uv): python -m audiobook_factory.engine_envs install "
            "chatterbox. Weights (~3 GB) download on first use. Runs in fp32."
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
        self._lock = threading.RLock()

    def _ensure_initialised(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            try:
                from chatterbox.mtl_tts import ChatterboxMultilingualTTS  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    f"Chatterbox is not installed ({exc}). "
                    "Run: python -m audiobook_factory.engine_envs install chatterbox"
                ) from exc
            self.bind_device()
            logger.info("[Chatterbox] Loading %s (%s) on %s...", _MODEL_ID, _T3_MODEL, self._device)
            self._model = _load_model(ChatterboxMultilingualTTS, self._device)
            logger.info("[Chatterbox] Ready on %s.", self._device)

    def cleanup(self) -> None:
        with self._lock:   # not while a chunk is being generated
            self._model = None
        self._release_cuda_memory()

    def _language(self) -> str:
        """Upstream ``language_id`` for ``config.language``."""
        language = str(getattr(self.config, "language", "") or "English").strip()
        code = _LANGUAGE_CODES.get(language.lower())
        if code is None:
            raise RuntimeError(
                f"Chatterbox does not speak {language}. It speaks: "
                f"{', '.join(name.title() for name in _LANGUAGE_CODES)}."
            )
        return code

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
            raise RuntimeError("Chatterbox clones a voice: a reference clip is required.")
        language = self._language()
        with self._lock:
            self._ensure_initialised()   # under the lock: a cleanup() cannot slip in between
            self.bind_device()
            seed = getattr(self.config, "seed", -1)
            if seed is not None and int(seed) >= 0:
                import torch
                torch.manual_seed(int(seed))
            waveform = self._model.generate(text, language_id=language, audio_prompt_path=voice_path,
                                            **(self.delivery_control(text) or {}))
            rate = int(getattr(self._model, "sr", 24000))
        result = self.finish(waveform, rate, out_path=out_path, return_bytes=return_bytes or not out_path)
        if result[1] >= _CAPPED_TAKE_SECONDS:
            # The chunk verifier rejects such a take by duration; say why it happened.
            logger.warning(
                "[Chatterbox] A chunk hit upstream's 40 s limit and was cut off (%d chars, starts %r). "
                "Lower max_len if this repeats.", len(text), text[:60],
            )
        return result
