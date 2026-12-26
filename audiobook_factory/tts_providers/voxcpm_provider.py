"""
audiobook_factory/tts_providers/voxcpm_provider.py
===================================================
VoxCPM2 (OpenBMB): 2B voice-cloning model, 30 languages, 48 kHz output.
Apache-2.0 (code and weights), not gated.

Upstream: https://github.com/OpenBMB/VoxCPM (package ``voxcpm`` 2.0.3). It needs
Python <3.13, so it runs in an environment of its own
(``engine_envs install voxcpm``).

API used (``voxcpm/core.py``): ``VoxCPM.from_pretrained(path, load_denoiser,
optimize, device)`` and ``generate(text, prompt_wav_path, prompt_text,
reference_wav_path, cfg_value, inference_timesteps, seed)``, which returns a
float32 numpy waveform at ``model.tts_model.sample_rate`` (48 kHz).

Upstream has no dtype argument: the model loads in the ``dtype`` of the
checkpoint's ``config.json`` (bfloat16). A T4 emulates bf16, and upstream notes
that bf16/fp16 drift glitches the audio on some devices, so this provider
points upstream at a copy of the snapshot whose ``config.json`` says float32
(the weights are symlinked, not copied). Measured on a T4: 11.6 GB peak VRAM in float32.

The model's own output rate is 48 kHz (AudioVAE V2 super-resolution, read from
``tts_model.sample_rate`` below, so chunks are always written at the true rate). The
finished chapter is mastered to ``config.sample_rate`` (24 kHz by default), which is why
the final file is 24 kHz.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import threading
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from audiobook_factory.tts_providers.base_tts_provider import (
    DIALOGUE_DELIVERY_OPTION,
    BaseTTSProvider,
    ProviderInfo,
    ProviderOption,
)

if TYPE_CHECKING:
    from audiobook_factory.pipeline import AudiobookConfig

logger = logging.getLogger(__name__)

_MODEL_ID: str = "openbmb/VoxCPM2"
_REVISION: str = "7936080b41163874f38610f46f438e2c0757f9fd"  # openbmb/VoxCPM2 as of 2026-12-11
_SAMPLE_RATE: int = 48000
_DTYPES: tuple[str, ...] = ("float32", "float16", "bfloat16")
_DEFAULT_DTYPE: str = "float32"
_LANGUAGES: tuple[str, ...] = (
    "Arabic", "Burmese", "Chinese", "Danish", "Dutch", "English", "Finnish", "French", "German", "Greek",
    "Hebrew", "Hindi", "Indonesian", "Italian", "Japanese", "Khmer", "Korean", "Lao", "Malay", "Norwegian",
    "Polish", "Portuguese", "Russian", "Spanish", "Swahili", "Swedish", "Tagalog", "Thai", "Turkish", "Vietnamese",
)


class VoxCPMProvider(BaseTTSProvider):
    """VoxCPM2 bound to one device."""

    INFO = ProviderInfo(
        name="voxcpm",
        display_name="VoxCPM2",
        description="Voice cloning from a clip (transcript optional) in 30 languages, 48 kHz. "
                    "Apache-2.0 (commercial use).",
        license="Apache-2.0",
        commercial_use=True,
        homepage="https://github.com/OpenBMB/VoxCPM",
        default_model=_MODEL_ID,
        models=(_MODEL_ID,),
        native_sample_rate=_SAMPLE_RATE,
        min_vram_gb=12.0,   # measured on a T4 in float32: 11.6 GB peak per GPU (upstream says ~8 GB in bf16)
        languages=_LANGUAGES,
        supports_voice_clone=True,
        transcript="optional",
        supports_batch=False,
        supports_seed=True,
        options=(
            ProviderOption("dtype", "Precision", "choice", _DEFAULT_DTYPE, choices=_DTYPES,
                           help="float32 is the safe default on T4 GPUs; bfloat16 is the checkpoint's own and is "
                                "emulated (slow) on a T4."),
            ProviderOption("cfg_value", "Guidance scale", "float", 2.0, 0.5, 5.0, 0.1,
                           help="Upstream default 2.0; higher follows the voice and text more strictly."),
            ProviderOption("inference_timesteps", "Diffusion steps", "int", 10, 4, 30, 1,
                           help="Upstream default 10; more steps are slower."),
            replace(DIALOGUE_DELIVERY_OPTION,
                help="Experimental, English only, and only while no voice transcript is set (a .txt beside the clip "
                     "does not count in a book run): angry, tense, soft or shouted dialogue gets a short style "
                     "note that is not spoken."),
        ),
        pip_requirements=("voxcpm==2.0.3",),
        install_notes=(
            "Own environment on Python 3.12 (built with uv): python -m audiobook_factory.engine_envs install voxcpm. "
            "Needs an NVIDIA GPU with ~12 GB free (11.6 GB peak measured in float32); weights (~4.6 GB) download on first use. With the reference "
            "clip's transcript the voice is matched more closely; without it the clip is used as a timbre reference."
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
        self._loaded_dtype: str = ""
        self._model_dir: str | None = None   # patched snapshot, removed in cleanup()
        self._lock = threading.RLock()

    def _dtype_name(self) -> str:
        # Not dtype_override: that is the pipeline's device-wide hint (float16 on a T4), and
        # upstream warns that half precision drifts; the user's dtype option decides.
        name = str(self.option("dtype", _DEFAULT_DTYPE)).strip().lower()
        if name not in _DTYPES:
            self._warn_once(f"dtype:{name}", "[VoxCPM] Unknown dtype '%s'; using %s.", name, _DEFAULT_DTYPE)
            return _DEFAULT_DTYPE
        return name

    def _patched_snapshot(self, snapshot: str, dtype_name: str) -> str:
        """A folder of symlinks to *snapshot* whose config.json carries *dtype_name*."""
        folder = tempfile.mkdtemp(prefix="abm-voxcpm-")
        try:
            for entry in os.listdir(snapshot):
                if entry != "config.json":
                    os.symlink(os.path.join(snapshot, entry), os.path.join(folder, entry))
            with open(os.path.join(snapshot, "config.json"), encoding="utf-8") as fh:
                config = json.load(fh)
            config["dtype"] = dtype_name
            with open(os.path.join(folder, "config.json"), "w", encoding="utf-8") as fh:
                json.dump(config, fh)
        except Exception:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        return folder

    def _ensure_initialised(self) -> None:
        with self._lock:
            dtype_name = self._dtype_name()
            if self._model is not None and self._loaded_dtype == dtype_name:
                return
            self.cleanup()   # a changed dtype option needs a reload
            try:
                from voxcpm import VoxCPM  # type: ignore
                from huggingface_hub import snapshot_download
            except ImportError as exc:
                raise RuntimeError(
                    f"VoxCPM2 is not installed ({exc}). Run: python -m audiobook_factory.engine_envs install voxcpm"
                ) from exc
            self.bind_device()
            model_id = self.resolve_model_id()
            logger.info("[VoxCPM] Loading %s on %s (%s)...", model_id, self._device, dtype_name)
            folder = self._patched_snapshot(snapshot_download(
                repo_id=model_id, revision=_REVISION if model_id == _MODEL_ID else None), dtype_name)
            try:
                # optimize=False: no torch.compile (untested on T4); no denoiser (a ModelScope download).
                self._model = VoxCPM.from_pretrained(folder, load_denoiser=False, optimize=False, device=self._device)
            except Exception:
                shutil.rmtree(folder, ignore_errors=True)
                raise
            self._model_dir, self._loaded_dtype = folder, dtype_name
            logger.info("[VoxCPM] Ready on %s.", self._device)

    def cleanup(self) -> None:
        with self._lock:   # not while a chunk is being generated
            self._model = None
            folder, self._model_dir = self._model_dir, None
            if folder:
                shutil.rmtree(folder, ignore_errors=True)
        self._release_cuda_memory()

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
            raise RuntimeError("VoxCPM2 clones a voice: a reference clip is required.")
        kwargs: dict[str, Any] = {
            "reference_wav_path": voice_path,
            "cfg_value": self.option("cfg_value", 2.0),
            "inference_timesteps": self.option("inference_timesteps", 10),
        }
        transcript = self.reference_transcript(voice_path)
        if transcript:   # continuation mode: the clip and its words, on top of the timbre reference
            kwargs.update(prompt_wav_path=voice_path, prompt_text=transcript)
        else:   # upstream has no style control beside a transcript: the parenthesis would be read
            text = (self.delivery_control(text) or "") + text
        seed = getattr(self.config, "seed", -1)
        if seed is not None and int(seed) >= 0:
            kwargs["seed"] = int(seed)
        with self._lock:
            self._ensure_initialised()   # under the lock: a cleanup() cannot slip in between
            self.bind_device()
            waveform = self._model.generate(text=text, **kwargs)
            rate = int(getattr(self._model.tts_model, "sample_rate", _SAMPLE_RATE))
        return self.finish(waveform, rate, out_path=out_path, return_bytes=return_bytes or not out_path)
