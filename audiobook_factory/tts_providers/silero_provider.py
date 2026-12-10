"""
audiobook_factory/tts_providers/silero_provider.py
===================================================
Silero TTS: small CPU-friendly models with built-in voices (no cloning).

Upstream: https://github.com/snakers4/silero-models (README "Models and
Speakers"; model list ``models.yml``).

* Each model is a ``torch.package`` archive ``https://models.silero.ai/models/tts/<lang>/<model>.pt``.
  It is downloaded once (the model id carries its version, so the file a name
  points to does not change; Silero publishes no checksums) and loaded with
  ``torch.package.PackageImporter(path).load_pickle("tts_models", "model")``,
  exactly what the ``silero`` pip package does. The pip package is not used:
  without its own ``models.yml`` it fetches the model list from the
  repository's ``master`` branch at run time (unpinned).
* ``model.apply_tts(text=..., speaker=..., sample_rate=24000)`` returns a 1-D
  float tensor; 8000, 24000 and 48000 Hz are supported.
* Licences: the repository (all models except two) is CC BY-NC-SA 4.0. The
  ``v5_cis_base`` and ``v5_cis_base_nostress`` models are MIT (LICENSE_CIS).
  ``ProviderInfo.commercial_use`` is False for the engine as a whole; the
  per-model answer is :meth:`SileroProvider.model_commercial_use`.
"""
from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import threading
import urllib.request
from typing import TYPE_CHECKING, Any

from audiobook_factory.tts_providers.base_tts_provider import (
    BaseTTSProvider,
    ProviderInfo,
)

if TYPE_CHECKING:
    from audiobook_factory.pipeline import AudiobookConfig

logger = logging.getLogger(__name__)

_SAMPLE_RATE: int = 24000
_BASE_URL: str = "https://models.silero.ai/models/tts"
_DOWNLOAD_TIMEOUT_S: float = 60.0
_DEFAULT_MODEL: str = "v3_en"
_CIS_MODELS: tuple[str, ...] = ("v5_cis_base", "v5_cis_base_nostress")
# model id -> folder on models.silero.ai
_MODEL_FOLDERS: dict[str, str] = {
    "v3_en": "en", "v3_de": "de", "v3_es": "es", "v3_fr": "fr", "v5_6_ru": "ru",
    "v5_cis_base": "ru", "v5_cis_base_nostress": "ru",
}
# MIT models (LICENSE_CIS); every other Silero model is CC BY-NC-SA 4.0.
_MIT_MODELS: frozenset[str] = frozenset(_CIS_MODELS)

_CIS_SPEAKERS: tuple[str, ...] = (
    "aze_gamat", "hye_zara", "bak_aigul", "bak_alfia", "bak_alfia2", "bak_miyau", "bak_ramilia",
    "bel_anatoliy", "bel_dmitriy", "bel_larisa", "kat_vika", "kbd_eduard", "kaz_zhadyra", "kaz_zhazira",
    "xal_kejilgan", "xal_kermen", "kir_nurgul", "mdf_oksana", "tgk_onaoy", "tgk_safarhuja",
    "tat_albina", "tat_marat", "udm_bogdan", "uzb_saida", "ukr_igor", "ukr_roman", "kjh_karina",
    "kjh_sibday", "chv_ekaterina", "erz_alexandr", "sah_zinaida",
)
# Speakers per model (README tables). v3_de lists "eva_k, ..., karlsson": only the two ends are
# known, so the real list is read from the loaded model (``model.speakers``) when it has one.
_SPEAKERS: dict[str, tuple[str, ...]] = {
    "v3_en": tuple(f"en_{i}" for i in range(118)),
    "v3_de": ("eva_k", "karlsson"),
    "v3_es": ("es_0", "es_1", "es_2"),
    "v3_fr": tuple(f"fr_{i}" for i in range(6)),
    "v5_6_ru": ("aidar", "baya", "kseniya", "xenia", "eugene"),
    "v5_cis_base": _CIS_SPEAKERS + tuple("ru_" + s for s in _CIS_SPEAKERS),
    "v5_cis_base_nostress": _CIS_SPEAKERS + tuple("ru_" + s for s in _CIS_SPEAKERS),
}
# config.language (lower case) -> (models that speak it, best first, speaker prefix or "")
_LANGUAGES: dict[str, tuple[tuple[str, ...], str]] = {
    "english": (("v3_en",), ""), "german": (("v3_de",), ""), "spanish": (("v3_es",), ""),
    "french": (("v3_fr",), ""),
    "russian": (("v5_6_ru", "v5_cis_base", "v5_cis_base_nostress"), "ru_"),
    "ukrainian": (_CIS_MODELS[::-1], "ukr_"), "belarusian": (_CIS_MODELS[::-1], "bel_"),
    "kazakh": (_CIS_MODELS[::-1], "kaz_"), "tatar": (_CIS_MODELS[::-1], "tat_"),
    "uzbek": (_CIS_MODELS[::-1], "uzb_"), "kyrgyz": (_CIS_MODELS[::-1], "kir_"),
    "tajik": (_CIS_MODELS[::-1], "tgk_"), "azerbaijani": (_CIS_MODELS[::-1], "aze_"),
    "armenian": (_CIS_MODELS[::-1], "hye_"), "georgian": (_CIS_MODELS[::-1], "kat_"),
}


def _all_speakers() -> tuple[str, ...]:
    seen: dict[str, None] = {}
    for speakers in _SPEAKERS.values():
        seen.update(dict.fromkeys(speakers))
    return tuple(seen)


def _cache_dir() -> str:
    return os.environ.get("ABM_SILERO_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "audiobookmaker", "silero")


# sha256 of the files on models.silero.ai, recorded on Kaggle (2026-12). Models not listed are not checked.
_SHA256: dict[str, str] = {
    "v3_en": "02b71034d9f13bc4001195017bac9db1c6bb6115e03fea52983e8abcff13b665",
    "v5_cis_base": "ba41b18f6a707ad93605a162998865e7c087153d2e010a26dd02229dab0e672a",
}


def _download(url: str, destination: str, sha256: str | None = None) -> None:
    """Fetches *url* to *destination* (atomically); raises on any failure or a *sha256* mismatch."""
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    handle, partial = tempfile.mkstemp(dir=os.path.dirname(destination), suffix=".part")
    digest = hashlib.sha256()
    try:
        with os.fdopen(handle, "wb") as out, urllib.request.urlopen(url, timeout=_DOWNLOAD_TIMEOUT_S) as reply:
            while block := reply.read(1 << 20):
                digest.update(block)
                out.write(block)
        if sha256 and digest.hexdigest() != sha256:
            raise OSError(f"checksum mismatch: got {digest.hexdigest()}, expected {sha256}")
        os.replace(partial, destination)
    finally:
        if os.path.exists(partial):
            os.remove(partial)


def _load_package(path: str) -> Any:
    """Loads a Silero ``torch.package`` model file."""
    from torch import package  # type: ignore

    return package.PackageImporter(path).load_pickle("tts_models", "model")


class SileroProvider(BaseTTSProvider):
    """Silero TTS bound to one device."""

    INFO = ProviderInfo(
        name="silero",
        display_name="Silero TTS",
        description="Built-in voices, no cloning. Small and fast on a CPU; English, German, Spanish, French, "
                    "Russian and ten CIS / Caucasian languages. Non-commercial use only (CC BY-NC-SA 4.0), "
                    "except the v5_cis_base and v5_cis_base_nostress models (Russian and CIS voices), which "
                    "are MIT and may be used commercially. Pick the voice in the speaker list: its prefix "
                    "(en_, fr_, ru_, kaz_ ...) shows the language.",
        license="CC BY-NC-SA 4.0 (weights); MIT for the v5_cis_base and v5_cis_base_nostress models (LICENSE_CIS)",
        commercial_use=False,
        homepage="https://github.com/snakers4/silero-models",
        default_model=_DEFAULT_MODEL,
        models=tuple(_MODEL_FOLDERS),
        native_sample_rate=_SAMPLE_RATE,
        min_vram_gb=0.0,
        languages=tuple(name.title() for name in _LANGUAGES),
        supports_voice_clone=False,
        transcript="unused",
        supports_batch=False,
        supports_seed=False,
        supports_voice_preset=False,
        preset_voices=_all_speakers(),
        pip_requirements=("omegaconf>=2.1.0",),
        install_notes=(
            "python -m audiobook_factory.engine_envs install silero. Each model (about 100 MB) downloads from "
            "models.silero.ai on first use into ~/.cache/audiobookmaker/silero (override: ABM_SILERO_DIR). "
            "The v5 CIS models expect stress marks (к+ошка) in the text; without them the speech is worse."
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
        self._model_id: str = ""
        self._lock = threading.RLock()

    @property
    def device(self) -> str:
        return self._device

    @staticmethod
    def model_commercial_use(model_id: str) -> bool:
        """True when the weights of *model_id* may be used commercially (MIT)."""
        return model_id in _MIT_MODELS

    def _book_language(self) -> tuple[tuple[str, ...], str]:
        language = str(getattr(self.config, "language", "") or "English").strip().lower()
        if language not in _LANGUAGES:
            raise RuntimeError(
                f"Silero TTS does not speak {language.title()}. It speaks: "
                f"{', '.join(n.title() for n in _LANGUAGES)}."
            )
        return _LANGUAGES[language]

    def _pick_model(self) -> str:
        """The model for the book's language; ``config.tts_model_name`` wins when it speaks that language."""
        candidates, _ = self._book_language()
        requested = (getattr(self.config, "tts_model_name", "") or "").strip()
        return requested if requested in candidates else candidates[0]

    def _ensure_model(self) -> tuple[Any, str]:
        model_id = self._pick_model()
        with self._lock:
            if self._model is not None and self._model_id == model_id:
                return self._model, model_id
            path = os.path.join(_cache_dir(), f"{model_id}.pt")
            if not os.path.exists(path):
                url = f"{_BASE_URL}/{_MODEL_FOLDERS[model_id]}/{model_id}.pt"
                logger.info("[Silero] Downloading %s ...", url)
                try:
                    if model_id not in _SHA256:
                        logger.warning("[Silero] No pinned checksum for %s; the download is not verified.", model_id)
                    _download(url, path, _SHA256.get(model_id))
                except OSError as exc:
                    raise RuntimeError(f"Silero model {model_id} could not be downloaded from {url}: {exc}") from exc
            try:
                model = _load_package(path)
            except ImportError as exc:
                raise RuntimeError(
                    f"Silero TTS is not installed ({exc}). Run: python -m audiobook_factory.engine_envs install silero"
                ) from exc
            model.to(self._device)
            self._model, self._model_id = model, model_id
            logger.info("[Silero] %s ready on %s.", model_id, self._device)
            return model, model_id

    def ensure_ready(self) -> None:
        self._ensure_model()

    def cleanup(self) -> None:
        with self._lock:
            self._model, self._model_id = None, ""
        import gc
        gc.collect()

    def _speaker(self, model: Any, model_id: str) -> str:
        """The chosen speaker when this model has it, else the first speaker for the book's language."""
        _, prefix = self._book_language()
        known = tuple(getattr(model, "speakers", None) or _SPEAKERS[model_id])
        known = tuple(s for s in known if s != "random")
        requested = str(getattr(self.config, "tts_timbre", "") or "").strip()
        if requested in known:
            return requested
        fallback = next((s for s in known if s.startswith(prefix)), known[0])
        self._warn_once(f"voice:{requested}", "[Silero] Model %s has no speaker %r; using %r.",
                        model_id, requested, fallback)
        return fallback

    def synthesize(
        self,
        text: str,
        voice_ref: str | bytes,
        out_path: str | None = None,
        *,
        return_bytes: bool = False,
    ) -> tuple[str | bytes, float]:
        with self._lock:
            model, model_id = self._ensure_model()
            speaker = self._speaker(model, model_id)
            audio = model.apply_tts(text=text, speaker=speaker, sample_rate=_SAMPLE_RATE)
        return self.finish(audio, _SAMPLE_RATE, out_path=out_path, return_bytes=return_bytes or not out_path)
