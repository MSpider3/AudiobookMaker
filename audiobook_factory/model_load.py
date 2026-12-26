"""What a loaded engine depends on, so a job knows whether it can use the one in memory."""
from __future__ import annotations

import asyncio
import json
import os
import sys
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


def hub_folder(repo: str) -> str:
    """Where the Hugging Face cache on this machine keeps *repo*. Reads nothing."""
    home = os.environ.get("HF_HOME") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.join("~", ".cache"), "huggingface")
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(home, "hub")
    return os.path.join(os.path.expanduser(hub), "models--" + repo.replace("/", "--"))


def _pinned_revision(provider: str, model: str) -> str:
    """The commit the engine's own code asks for, or ``""`` when it takes the newest."""
    from audiobook_factory.tts_providers import provider_class

    module = sys.modules[provider_class(provider).__module__]
    if model == getattr(module, "_MODEL_ID", None) and hasattr(module, "_REVISION"):
        return module._REVISION
    return getattr(module, "_REVISIONS", {}).get(model, "")


def revision_tag(config: AudiobookConfig) -> str:
    """``model@commit`` of the TTS model on this machine, or ``""`` when that cannot be told.

    Offline and without loading anything. Unknown for local model folders and models not downloaded yet.
    """
    try:
        from audiobook_factory.tts_providers.registry import provider_info

        model = config.tts_model_name or provider_info(config.tts_provider_name).default_model
        if not model or os.path.exists(model):
            return ""
        commit = _pinned_revision(config.tts_provider_name, model)
        if not commit:
            folder = hub_folder(model)
            main = os.path.join(folder, "refs", "main")
            if os.path.isfile(main):
                with open(main, encoding="utf-8") as fh:
                    commit = fh.read().strip()
            else:
                snapshots = os.listdir(os.path.join(folder, "snapshots"))
                commit = snapshots[0] if len(snapshots) == 1 else ""
        return f"{model}@{commit}" if commit else ""
    except Exception:  # informational only
        return ""


def other_revision(entry: Any, tag: str) -> bool:
    """True when the chapter of progress *entry* was spoken by another revision of the model in *tag*."""
    saved = str(entry.get("model_revision") or "") if isinstance(entry, dict) else ""
    return bool(tag and saved) and saved != tag and saved.rpartition("@")[0] == tag.rpartition("@")[0]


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
