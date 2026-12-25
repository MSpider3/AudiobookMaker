"""What a loaded engine depends on, so a job knows whether it can use the one in memory."""
from __future__ import annotations

import asyncio
import json
from concurrent.futures import CancelledError
from typing import Any

from audiobook_factory.config import AudiobookConfig


# chapter_pipeline / gpu_pool raise asyncio.CancelledError (a BaseException),
# ThreadPoolExecutor raises concurrent.futures.CancelledError. Both mean "stop".
_CANCELLED_ERRORS: tuple[type[BaseException], ...] = (CancelledError, asyncio.CancelledError)


def _pool_load_key(config: AudiobookConfig, dtype: str) -> tuple:
    """What a loaded job pool depends on besides the engine name (``get_pool(load_key=...)``).

    Engine options are in it whole: some only act when the model loads (higgs
    ``dtype``, indextts ``use_deepspeed``, fish ``low_ram_load``...) and the
    options carry no such marker. A book that differs only in a sampling
    option therefore reloads too: slower, never the wrong model.
    """
    from audiobook_factory.tts_providers.registry import canonical_name

    options = json.dumps(config.tts_options or {}, sort_keys=True, default=str)
    return (canonical_name(config.tts_provider_name), config.tts_model_name, config.quantization,
            dtype, config.gpu_count, options, _wants_cpu(config))


def _wants_cpu(config: AudiobookConfig) -> bool:
    """``device="cpu"`` (``--device cpu``): run on the CPU even when GPUs are visible."""
    return str(getattr(config, "device", "") or "").strip().lower() == "cpu"


def _load_key_matches(held: Any, config: AudiobookConfig) -> bool:
    """True when a pool's load key fits *config*, ignoring the dtype slot.

    Callers outside ``run_pipeline`` (the API worker, the voice preview) do not
    know the preflight's dtype choice, which is the same for every book on a
    machine. A pool with no key (hand-built) fits anything.
    """
    if not (isinstance(held, tuple) and len(held) == 7):
        return True
    wanted = _pool_load_key(config, "")
    return held[:3] + held[4:] == wanted[:3] + wanted[4:]
