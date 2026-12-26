"""
audiobook_factory/tts_providers/kokoro_provider.py
===================================================
Kokoro-82M (hexgrad): an 82M-parameter StyleTTS2-type model with built-in
voices only, no cloning. Apache-2.0 weights and code, 24 kHz output.

Upstream: https://github.com/hexgrad/kokoro (PyPI ``kokoro`` 0.9.4, which with
``misaki`` 0.9.4 needs Python <3.13: the engine runs in its own Python 3.12
environment, ``engine_envs install kokoro``). Voices:
https://huggingface.co/hexgrad/Kokoro-82M/tree/main/voices

* One ``KModel`` is shared by one ``KPipeline`` per language code
  (``KPipeline(lang_code, repo_id=..., model=<KModel>)``).
* ``pipeline(text, voice=<id>, speed=<float>, split_pattern=r"\\n+")`` yields
  results whose ``.audio`` is a 1-D float tensor at 24 kHz, one per sentence
  group; they are joined here.
* The first letter of a voice id is its language code (a/b English US/UK,
  e Spanish, f French, h Hindi, i Italian, p Portuguese, z Mandarin); the
  second is the sex. A voice speaks only its own language.
* Japanese (voice prefix ``j``) needs ``misaki[ja]`` (pyopenjtalk, a 500 MB
  unidic download) and is not installed, so the Japanese voices are not listed.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from audiobook_factory.tts_providers.base_tts_provider import (
    DIALOGUE_DELIVERY_OPTION,
    BaseTTSProvider,
    ProviderInfo,
)

if TYPE_CHECKING:
    from audiobook_factory.pipeline import AudiobookConfig

logger = logging.getLogger(__name__)

_REPO_ID: str = "hexgrad/Kokoro-82M"
_REVISION: str = "f3ff3571791e39611d31c381e3a41a3af07b4987"  # hexgrad/Kokoro-82M as of 2026-12-11
_WEIGHTS_FILE: str = "kokoro-v1_0.pth"
_SAMPLE_RATE: int = 24000
_DEFAULT_VOICE: str = "af_heart"
# config.language (lower case) -> language codes of its voices ("a" American, "b" British English).
_LANGUAGES: dict[str, tuple[str, ...]] = {
    "english": ("a", "b"), "spanish": ("e",), "french": ("f",), "hindi": ("h",),
    "italian": ("i",), "portuguese": ("p",), "chinese": ("z",),
}
# Voice ids of hexgrad/Kokoro-82M (voices/*.pt), minus the five Japanese ones; grouped by language code.
_PRESETS: tuple[str, ...] = (
    "af_heart", "af_alloy", "af_aoede", "af_bella", "af_jessica", "af_kore", "af_nicole", "af_nova", "af_river",
    "af_sarah", "af_sky", "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael", "am_onyx",
    "am_puck", "am_santa",
    "bf_alice", "bf_emma", "bf_isabella", "bf_lily", "bm_daniel", "bm_fable", "bm_george", "bm_lewis",
    "ef_dora", "em_alex", "em_santa", "ff_siwis", "hf_alpha", "hf_beta", "hm_omega", "hm_psi", "if_sara",
    "im_nicola", "pf_dora", "pm_alex", "pm_santa",
    "zf_xiaobei", "zf_xiaoni", "zf_xiaoxiao", "zf_xiaoyi", "zm_yunjian", "zm_yunxi", "zm_yunxia", "zm_yunyang",
)


def _voice_for(requested: str, codes: tuple[str, ...]) -> tuple[str, bool]:
    """Voice to use for a book whose language has the given voice codes.

    Returns ``(voice id, True)`` when *requested* is a voice of that language, else the language's first
    voice and False.
    """
    key = (requested or "").strip().lower()
    if key in _PRESETS and key[0] in codes:
        return key, True
    first = next(name for name in _PRESETS if name[0] in codes)
    return first, False


class KokoroProvider(BaseTTSProvider):
    """Kokoro-82M bound to one device."""

    INFO = ProviderInfo(
        name="kokoro",
        display_name="Kokoro-82M",
        description="Built-in voices, no cloning. Small and fast (82M): 49 voices in English (US and UK), "
                    "Spanish, French, Hindi, Italian, Portuguese and Mandarin; pick a voice of the book's "
                    "language. Apache-2.0 weights. Runs on CPU or GPU.",
        license="Apache-2.0",
        commercial_use=True,
        homepage="https://huggingface.co/hexgrad/Kokoro-82M",
        default_model=_REPO_ID,
        models=(_REPO_ID,),
        native_sample_rate=_SAMPLE_RATE,
        min_vram_gb=0.0,
        languages=tuple(name.title() for name in _LANGUAGES),
        supports_voice_clone=False,
        transcript="unused",
        supports_batch=False,
        supports_speed=True,
        supports_seed=False,
        supports_voice_preset=False,
        preset_voices=_PRESETS,
        options=(
            replace(DIALOGUE_DELIVERY_OPTION,
                    help="Experimental, for English, Spanish, French, Italian and Portuguese: soft dialogue is read very slightly slower, tense "
                         "and angry dialogue very slightly faster. Nothing else changes."),
        ),
        pip_requirements=("kokoro==0.9.4", "misaki[zh]==0.9.4"),
        install_notes=(
            "Own environment on Python 3.12 (built with uv): python -m audiobook_factory.engine_envs install "
            "kokoro. Needs the espeak-ng system package for the non-English languages and unknown English words "
            "(apt-get install espeak-ng; the pip package espeakng-loader bundles a copy that is used first). "
            "Japanese is not installed (needs misaki[ja])."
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
        self._snapshot: Path | None = None   # pinned copy of the repo; KModel/KPipeline get paths into it
        self._pipelines: dict[str, Any] = {}
        self._lock = threading.RLock()

    def _book_codes(self) -> tuple[str, ...]:
        language = str(getattr(self.config, "language", "") or "English").strip().lower()
        if language not in _LANGUAGES:
            raise RuntimeError(
                f"Kokoro does not speak {language.title()} here. It speaks: "
                f"{', '.join(n.title() for n in _LANGUAGES)}."
            )
        return _LANGUAGES[language]

    def _ensure_initialised(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            try:
                from kokoro import KModel  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    f"Kokoro is not installed ({exc}). Run: python -m audiobook_factory.engine_envs install kokoro"
                ) from exc
            self.bind_device()
            logger.info("[Kokoro] Loading %s on %s...", _REPO_ID, self._device)
            from huggingface_hub import snapshot_download

            # KModel/KPipeline download "latest main" themselves, so hand them local paths of a pinned snapshot.
            self._snapshot = Path(snapshot_download(
                repo_id=_REPO_ID, revision=_REVISION,
                allow_patterns=["config.json", _WEIGHTS_FILE, "voices/*.pt"]))
            self._model = KModel(repo_id=_REPO_ID, config=str(self._snapshot / "config.json"),
                                 model=str(self._snapshot / _WEIGHTS_FILE)).to(self._device).eval()
            logger.info("[Kokoro] Ready on %s.", self._device)

    def _pipeline(self, code: str) -> Any:
        if code not in self._pipelines:
            from kokoro import KPipeline  # type: ignore

            self._pipelines[code] = KPipeline(lang_code=code, repo_id=_REPO_ID, model=self._model)
        return self._pipelines[code]

    def cleanup(self) -> None:
        with self._lock:
            self._model, self._snapshot, self._pipelines = None, None, {}
        self._release_cuda_memory()

    def synthesize(
        self,
        text: str,
        voice_ref: str | bytes,
        out_path: str | None = None,
        *,
        return_bytes: bool = False,
    ) -> tuple[str | bytes, float]:
        import numpy as np

        codes = self._book_codes()
        requested = str(getattr(self.config, "tts_timbre", "") or "")
        voice, matched = _voice_for(requested, codes)
        if requested.strip() and not matched:   # a voice of another engine or language; none chosen: the default, silently
            self._warn_once(f"voice:{requested}", "[Kokoro] '%s' is not a voice of this book's language; using '%s'.",
                            requested, voice)
        speed = float(getattr(self.config, "speed", 1.0) or 1.0) * (self.delivery_control(text) or 1.0)
        with self._lock:
            self._ensure_initialised()
            self.bind_device()
            pipeline = self._pipeline(voice[0])
            parts = [self.to_mono_float32(result.audio) for result in pipeline(text, voice=str(self._snapshot / "voices" / f"{voice}.pt"), speed=speed)
                     if result.audio is not None]
        if not parts:
            raise RuntimeError(f"Kokoro produced no audio for: {text[:60]!r}")
        return self.finish(np.concatenate(parts), _SAMPLE_RATE, out_path=out_path, return_bytes=return_bytes or not out_path)
