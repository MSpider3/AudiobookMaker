"""
audiobook_factory/tts_providers/dots_provider.py
==================================================
dots.tts (dots.ai / Xiaohongshu): a 2B continuous autoregressive TTS with a
48 kHz AudioVAE, voice cloning in about 24 languages. Apache-2.0 (code and weights).

Upstream: https://github.com/studio-dots-ai/dots.tts (PyPI ``dots.tts`` 0.3.1,
Python 3.10-3.12, torch >= 2.8). It runs in an environment of its own
(``engine_envs install dots``).

Two cloning modes, both from ``DotsTtsRuntime.generate``:

* reference clip + exact transcript ("continuation", best similarity);
* clip alone (x-vector only) when no transcript is set. The mode used is logged.

The checkpoint ships in bf16; upstream's own default is bf16, which a T4 only
emulates, so this provider defaults to float32 (``precision`` option). Upstream
documents and benchmarks only bf16 (README "Efficiency": H800, ``--optimize``); fp16 is
accepted by its dtype table but has no stability claim, so it stays opt-in.

Speed: ``DotsTtsRuntime(optimize=False)`` (upstream's default) runs the DiT with no
KV cache, so every ODE step of every patch recomputes the whole sequence, prompt
patches included (dit_inference.py, ``EagerDiTRunner``: "No KV cache, no bucketing").
That is why a clip + transcript prompt (~138 patches) measured ~24x real time on a T4
against 6-9x without one. ``optimize=True`` switches to the cached, torch.compile'd
runner (upstream's 0.2x RTF numbers) at the price of a compile warm-up at load, so the
``optimize`` option is on by default and the provider falls back to eager if it fails.
The KV-cache attention backend defaults to flex attention on CUDA; below Ampere
``DOTS_TTS_DELAYED_DIT_BACKEND=sdpa`` (an upstream-supported value) is set instead.
"""
from __future__ import annotations

import logging
import os
import threading
from typing import TYPE_CHECKING, Any

from audiobook_factory.tts_providers.base_tts_provider import (
    BaseTTSProvider,
    ProviderInfo,
    ProviderOption,
)

if TYPE_CHECKING:
    from audiobook_factory.pipeline import AudiobookConfig

logger = logging.getLogger(__name__)

_SOAR_ID: str = "dots-studio/dots.tts-soar"
_BASE_ID: str = "dots-studio/dots.tts-base"
_MF_ID: str = "dots-studio/dots.tts-mf"
# Pinned Hugging Face commits as of 2026-12-11; from_pretrained(revision=...) downloads exactly these.
_REVISIONS: dict[str, str] = {
    _SOAR_ID: "2f9b3e18d70d670d4c701da2dc55ded5755815ce",
    _BASE_ID: "b5aac65a395e04a60a8dacd4e2f4aadc5ad3dbe1",
    _MF_ID: "c28105adc8228143392b4e346994ff613ee48a06",
}
_SAMPLE_RATE: int = 48000
_PRECISIONS: tuple[str, ...] = ("float32", "float16", "bfloat16")
# MeanFlow checkpoints carry their own step count and fused guidance.
_FIXED_SAMPLING_MODELS: frozenset[str] = frozenset({_MF_ID})
_LONG_REFERENCE_SECONDS: float = 15.0   # upstream: ~10 s is enough, longer does not help
_BACKEND_ENV: str = "DOTS_TTS_DELAYED_DIT_BACKEND"
# T4 trial: the optimised runtime with a transcript (138 prompt patches) OOMs on every attempt at 14.6 GB
# (fp32 weights 12.85 GiB + 1.5 GiB CUDA-graph pools + 1.76 GiB KV cache); clip-only fits.
_OPTIMIZED_CONTINUATION_MIN_GB: float = 20.0
# Smallest upstream bucket (64, 128, 256, 512 patches of 160 ms) that holds a ~400-character chunk (~30 s);
# the KV cache of bucket 512 is the 1.76 GiB allocation that ran out of memory.
_SMALL_GPU_MAX_PATCHES: int = 256


class DotsTTSProvider(BaseTTSProvider):
    """dots.tts bound to one device."""

    INFO = ProviderInfo(
        name="dots",
        display_name="dots.tts",
        description="Voice cloning from a clip (with its transcript for best similarity, or without) in about "
                    "24 languages, 48 kHz. Apache-2.0 (commercial use). "
                    "Slow on a T4 (about 6-24x real time without the optimize option); needs a newer GPU.",
        license="Apache-2.0",
        commercial_use=True,
        homepage="https://github.com/studio-dots-ai/dots.tts",
        default_model=_SOAR_ID,
        models=(_SOAR_ID, _BASE_ID, _MF_ID),
        native_sample_rate=_SAMPLE_RATE,
        min_vram_gb=12.0,
        languages=(
            "English", "Chinese", "Cantonese", "Arabic", "Czech", "Dutch", "Finnish", "French", "German", "Greek",
            "Hindi", "Indonesian", "Italian", "Japanese", "Korean", "Polish", "Portuguese", "Romanian", "Russian",
            "Spanish", "Thai", "Turkish", "Ukrainian", "Vietnamese",
        ),
        supports_voice_clone=True,
        transcript="optional",
        supports_batch=False,
        supports_seed=True,
        options=(
            ProviderOption(
                "precision", "Precision", kind="choice", default="float32", choices=_PRECISIONS,
                help="float32 is safe on a T4. bfloat16 is upstream's default but is emulated (slow) before Ampere.",
            ),
            ProviderOption(
                "optimize", "Optimised runtime (KV cache + torch.compile)", kind="bool", default=True,
                help="Upstream's fast path; without it every step recomputes the whole prompt (6-24x real time "
                     "on a T4). Adds a compile warm-up of several minutes at load; falls back if it fails.",
            ),
            ProviderOption(
                "num_steps", "Sampling steps", kind="int", default=10, minimum=4, maximum=32, step=1,
                help="Soar and base only (the mf model sets its own). More steps can help quality, and cost time.",
            ),
            ProviderOption(
                "guidance_scale", "Guidance scale", kind="float", default=1.2, minimum=1.0, maximum=3.0, step=0.1,
                help="Classifier-free guidance of soar and base (the mf model sets its own).",
            ),
            ProviderOption(
                "language_tag", "Language tag", kind="str", default="none",
                help="'none', 'auto_detect', or a language code or name (EN, ZH, Cantonese ...) forced on each chunk.",
            ),
            ProviderOption(
                "normalize_text", "Normalise text", kind="bool", default=False,
                help="Upstream's WeTextProcessing normaliser (numbers, symbols), best for Chinese and English.",
            ),
        ),
        pip_requirements=("dots.tts==0.3.1",),
        install_notes=(
            "Own environment on Python 3.12 (built with uv): python -m audiobook_factory.engine_envs install dots. "
            "Needs an NVIDIA GPU with ~12 GB free in float32; weights download on first use. A reference clip of "
            "about 10 s; its exact transcript gives the best clone, without one the voice comes from the speaker "
            "embedding alone, and a reference of about 10 s is enough (longer only slows it). Slow on a T4 "
            "(about 6-24x real time without the optimize option); needs a newer GPU."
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
        self._runtime: Any = None
        self._loaded_key: tuple[str, str] | None = None
        self._eager_only = False   # set when the optimised runtime failed once
        self._clip_only: bool | None = None   # decided once, at the first load, for the whole run
        self._lock = threading.RLock()

    @property
    def device(self) -> str:
        return self._device

    def _precision(self) -> str:
        # Not dtype_override: that is the pipeline's device-wide hint (float16 on a T4), and
        # half precision is untested here; the user's precision option decides.
        value = str(self.option("precision", "float32"))
        aliases = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}
        value = aliases.get(value.lower(), value.lower())
        # Upstream refuses half precision on CPU.
        return value if value in _PRECISIONS and self._is_cuda() else "float32"

    @classmethod
    def cache_key_extra(cls, config: "AudiobookConfig") -> str:
        # Clip-only chunks must not be reused by a run that keeps the transcript (a bigger GPU).
        probe = cls(config)
        return "clip-only" if probe._use_optimize() and probe._is_small_gpu() else ""

    def _use_optimize(self) -> bool:
        return bool(self.option("optimize", True)) and self._is_cuda() and not self._eager_only

    def _total_vram_gb(self) -> float | None:
        try:
            import torch
            return torch.cuda.get_device_properties(self._cuda_index()).total_memory / 1024 ** 3
        except Exception as exc:
            logger.debug("Could not read the GPU memory size: %s", exc)
            return None

    def _is_small_gpu(self) -> bool:
        total = self._total_vram_gb()
        return total is not None and total < _OPTIMIZED_CONTINUATION_MIN_GB

    def _select_kv_backend(self) -> None:
        """flex attention is untested below Ampere (T4); use upstream's sdpa backend there."""
        try:
            import torch
            if torch.cuda.get_device_capability(self._cuda_index())[0] >= 8:
                return
        except Exception as exc:
            logger.debug("Could not read the CUDA capability: %s", exc)
        os.environ.setdefault(_BACKEND_ENV, "sdpa")

    def _ensure_initialised(self) -> None:
        model_id, precision = self.resolve_model_id(), self._precision()
        with self._lock:
            if self._runtime is not None and self._loaded_key == (model_id, precision):
                return
            self.cleanup()
            try:
                from dots_tts.runtime import DotsTtsRuntime  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    f"dots.tts is not installed ({exc}). Run: python -m audiobook_factory.engine_envs install dots"
                ) from exc
            self.bind_device()   # upstream uses the current CUDA device
            load: dict[str, Any] = {"precision": precision, "revision": _REVISIONS.get(model_id)}
            if self._clip_only is None:
                self._clip_only = self._use_optimize() and self._is_small_gpu()
                if self._clip_only:
                    logger.warning(
                        "dots.tts: the transcript (continuation) mode does not fit the optimised runtime on this "
                        "GPU (<%g GB); using clip-only mode. Set optimize=false to keep the transcript "
                        "(about 23x slower).", _OPTIMIZED_CONTINUATION_MIN_GB)
            if self._use_optimize():
                self._select_kv_backend()
                load["optimize"] = True
                if self._clip_only:
                    load["max_generate_length"] = _SMALL_GPU_MAX_PATCHES
            logger.info("[dots] Loading %s (%s%s) on %s...", model_id, precision,
                        ", optimised" if load.get("optimize") else "", self._device)
            try:
                self._runtime = DotsTtsRuntime.from_pretrained(model_id, **load)
            except Exception as exc:
                if not load.get("optimize"):
                    raise
                logger.warning("[dots] The optimised runtime failed to load (%s); using the plain one.", exc)
                self._eager_only = True
                self.cleanup()
                self._runtime = DotsTtsRuntime.from_pretrained(
                    model_id, precision=precision, revision=_REVISIONS.get(model_id))
            self._loaded_key = (model_id, precision)
            logger.info("[dots] Ready on %s.", self._device)

    def cleanup(self) -> None:
        with self._lock:
            self._runtime, self._loaded_key = None, None
        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:
            logger.debug("Could not empty the CUDA cache: %s", exc)

    def _ensure_initialised_again(self) -> None:
        self.cleanup()
        self._ensure_initialised()

    def _warn_long_reference(self, voice_path: str) -> None:
        try:
            import soundfile as sf
            seconds = sf.info(voice_path).duration
        except Exception as exc:
            logger.debug("Could not read the reference length: %s", exc)
            return
        if seconds > _LONG_REFERENCE_SECONDS:
            self._warn_once("long-ref", "[dots] The reference clip is %.0f s; upstream says ~10 s is enough and "
                            "a longer prompt makes every chunk slower.", seconds)

    def _generate_kwargs(self, model_id: str) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "language": str(self.option("language_tag", "none") or "none"),
            "normalize_text": bool(self.option("normalize_text", False)),
        }
        if model_id not in _FIXED_SAMPLING_MODELS:   # fixed-step models reject overrides
            kwargs["num_steps"] = int(self.option("num_steps", 10))
            kwargs["guidance_scale"] = float(self.option("guidance_scale", 1.2))
        return kwargs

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
            raise RuntimeError("dots.tts clones a voice: a reference clip is required.")
        self._warn_long_reference(voice_path)
        kwargs = self._generate_kwargs(self.resolve_model_id())
        with self._lock:
            self._ensure_initialised()   # under the lock: a cleanup() cannot slip in between
            transcript = "" if self._clip_only else self.reference_transcript(voice_path)
            mode = "continuation (clip + transcript)" if transcript else "x-vector only (no transcript)"
            self._warn_once("mode:" + mode, "[dots] Cloning mode: %s.", mode)
            self.bind_device()
            self.seed_everything()
            request = dict(text=text, prompt_audio_path=voice_path, prompt_text=transcript or None, **kwargs)
            try:
                result = self._runtime.generate(**request)
            except Exception as exc:
                if not self._use_optimize() or "out of memory" in str(exc).lower():
                    raise   # OOM drives the pipeline's batch split; do not mask it
                logger.warning("[dots] The optimised runtime failed (%s); reloading the plain one.", exc)
                self._eager_only = True
                self._ensure_initialised_again()
                result = self._runtime.generate(**request)
        return self.finish(
            result["audio"], int(result.get("sample_rate") or _SAMPLE_RATE),
            out_path=out_path, return_bytes=return_bytes or not out_path,
        )
