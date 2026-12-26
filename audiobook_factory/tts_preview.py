"""Speaks one short text for the preview button, on a warm engine when possible."""
from __future__ import annotations

import logging
import os
import tempfile
import time
from pathlib import Path
import threading
from typing import Any

import soundfile as sf

from audiobook_factory import voice_palette
from audiobook_factory.config import AudiobookConfig
from audiobook_factory.model_load import _CANCELLED_ERRORS, _load_key_matches

logger = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parent.parent
_TEMP_DIR = Path(os.environ.get("ABM_TEMP_DIR") or _ROOT / "temp")

# preview_tts() is called on every "Preview voice" click in the Voice Studio
# tab and is separate from the GPUPoolManager pool used by run_pipeline().
# Previously it called get_tts_provider() fresh on every single call and
# never released the result, so each preview click (and every provider
# switch in the dropdown) permanently loaded another full model onto the
# GPU. Repeated previews, or previewing more than one TTS engine in the
# same session, eventually exhausted VRAM. Cache one instance and clean up
# the old one whenever the requested provider changes.
_preview_provider_cache: dict[str, Any] = {"name": None, "provider": None, "key": None}

# Held for a whole preview, not just the cache lookup: one model must not be
# called from two threads, and a job's cleanup must wait for a running preview.
_preview_cache_lock = threading.RLock()
_PREVIEW_POOL_WAIT_SEC: float = 10.0


def _cleanup_preview_provider() -> None:
    """Releases the cached Voice Studio preview provider, if any."""
    with _preview_cache_lock:
        provider = _preview_provider_cache.get("provider")
        if provider is not None:
            try:
                provider.cleanup()
            except Exception as exc:
                logger.warning("[preview_tts] Error cleaning up cached preview provider: %s", exc)
        _preview_provider_cache["provider"] = None
        _preview_provider_cache["name"] = None
        _preview_provider_cache["key"] = None


def _preview_chunks(text: str, config: AudiobookConfig) -> list:
    """The chunks a test text is spoken in, planned like a chapter's."""
    from audiobook_factory.chunk_planner import plan_chunks

    try:
        return plan_chunks(
            text, None, config.max_len, config.pause, getattr(config, "para_pause", config.pause),
            pack_sentences=getattr(config, "pack_sentences", True),
            narration_pacing=getattr(config, "narration_pacing", False),
            language=config.language,
        )
    except Exception as exc:
        logger.debug("[preview_tts] Could not plan chunks (%s); speaking the text in one piece.", exc)
        return []


def _join_preview_audio(
    parts: list[bytes | str], pauses: list[float], out_path: str, *, paced: bool = False,
) -> None:
    """Writes the chunk audio of a preview, with its pauses, as one WAV file."""
    import io

    import numpy as np

    pieces: list[Any] = []
    rate = 0
    previous_tail = 0.0
    for index, part in enumerate(parts):
        data, part_rate = sf.read(io.BytesIO(part) if isinstance(part, (bytes, bytearray)) else part, dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        rate = rate or part_rate
        if paced:
            from audiobook_factory.narration_edges import edge_padding, remaining_gap

            leading, trailing = edge_padding(data, part_rate)
        if index:
            gap = float(pauses[index - 1])
            if paced:
                gap = remaining_gap(gap, previous_tail, leading / part_rate)
            pieces.append(np.zeros(int(rate * max(0.0, gap)), dtype=np.float32))
        if paced:
            previous_tail = trailing / part_rate
        pieces.append(data)
    sf.write(out_path, np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32), rate or 24000)


class _Deadline:
    """Cancel token that fires after *seconds* (for ``ProviderPool.acquire``)."""

    def __init__(self, seconds: float) -> None:
        self._end = time.monotonic() + seconds

    @property
    def is_cancelled(self) -> bool:
        return time.monotonic() >= self._end


def _pool_for_preview(provider_name: str, config: AudiobookConfig | None = None) -> Any:
    """The idle job pool of *provider_name* to borrow a model from, or None.

    With *config*, a pool loaded with another model size or engine options is
    not borrowed (the preview would speak with the wrong model): it is freed
    like another engine's pool and the caller loads its own.

    Refuses while any pool is synthesizing: a preview would then load a
    second copy of a model, or share a GPU with the job, and run out of
    memory. Idle pools of other engines are freed so their weights do not
    sit next to the preview model.
    """
    from audiobook_factory.gpu_pool import GPUPoolManager

    manager = GPUPoolManager.instance()
    pools = manager.all_pools()
    # Includes a pool still loading, which all_pools() leaves out.
    busy = manager.busy_providers()
    if busy:
        raise RuntimeError(
            f"A book is being generated with {', '.join(busy)}. Test the voice after it finishes "
            "(a preview now would load a second copy of the model)."
        )
    for name in pools:
        if name != provider_name:
            try:
                manager.evict(name)
            except RuntimeError as exc:
                raise RuntimeError(f"A book is being generated with {name}. Test the voice after it finishes.") from exc
    pool = pools.get(provider_name)
    if pool is not None and config is not None and not _load_key_matches(getattr(pool, "load_key", None), config):
        try:
            manager.evict(provider_name)
        except RuntimeError as exc:
            raise RuntimeError(f"A book is being generated with {provider_name}. Test the voice after it finishes.") from exc
        return None
    return pool


def _cached_preview_provider(config: AudiobookConfig) -> Any:
    """The one cached preview model, (re)created for *config* if needed.

    The caller holds ``_preview_cache_lock``.
    """
    from audiobook_factory.tts_providers import get_tts_provider

    provider = _preview_provider_cache.get("provider")
    cached_name = _preview_provider_cache.get("name")
    current_key = (
        config.tts_provider_name,
        getattr(config, "tts_model_name", getattr(config, "tts_model_variant", "")),
        getattr(config, "quantization", ""),
    )
    if provider is None or _preview_provider_cache.get("key") != current_key or cached_name != config.tts_provider_name:
        if provider is not None:
            logger.info(
                "[preview_tts] Switching preview provider %s -> %s: freeing previous model.",
                cached_name, config.tts_provider_name,
            )
            try:
                provider.cleanup()
            except Exception as exc:
                logger.warning("[preview_tts] Error cleaning up previous preview provider: %s", exc)
        provider = get_tts_provider(config.tts_provider_name, config)
        _preview_provider_cache.update(provider=provider, name=config.tts_provider_name, key=current_key)
    else:
        # The cached instance still holds the config it was built with;
        # without this, edited sampling settings, language, instruct text or
        # transcript are ignored until the model itself changes.
        provider.config = config
    return provider


def _speak_preview(provider: Any, text: str, config: AudiobookConfig, out_path: str) -> None:
    """Synthesizes *text* with *provider* into *out_path*."""
    chunks = _preview_chunks(text, config)
    if len(chunks) <= 1:
        provider.synthesize(text, config.voice_file, out_path)
        return
    # Long test text is cut like a chapter: one call for several paragraphs
    # runs past the engine's length budget.
    voice_bytes = b""
    if config.voice_file and os.path.isfile(config.voice_file):
        with open(config.voice_file, "rb") as vf:
            voice_bytes = vf.read()
    results = provider.synthesize_batch(
        texts=[chunk.text for chunk in chunks], voice_ref=voice_bytes, return_bytes=True,
    )
    _join_preview_audio([audio for audio, _ in results], [c.pause_after for c in chunks], out_path,
                        paced=getattr(config, "narration_pacing", False))


def preview_tts(text: str, config: AudiobookConfig) -> bytes | None:
    """
    Generate a short TTS preview and return raw WAV bytes.
    Used by the Voice Studio tab.

    Borrows the model of an idle job pool of the same engine when there is
    one; otherwise reuses a single cached provider, freeing the previous
    one's GPU memory when the requested provider name or variant changes.
    Refuses while a book is being generated. Previews run one at a time.
    """
    if not text.strip():
        return None
    if config.voice_palette:
        voice_palette.check(config)
        config = voice_palette.reference(config)

    with tempfile.TemporaryDirectory(dir=str(_TEMP_DIR)) as tmp:
        out_path = os.path.join(tmp, "preview.wav")
        with _preview_cache_lock:
            pool = _pool_for_preview(config.tts_provider_name, config)
            if pool is not None:
                try:
                    provider = pool.acquire(cancel_token=_Deadline(_PREVIEW_POOL_WAIT_SEC))
                except _CANCELLED_ERRORS as exc:
                    raise RuntimeError("A book is being generated. Test the voice after it finishes.") from exc
                try:
                    provider.config = config
                    _speak_preview(provider, text.strip(), config, out_path)
                finally:
                    pool.release(provider)
            else:
                try:
                    _speak_preview(_cached_preview_provider(config), text.strip(), config, out_path)
                except Exception as e:
                    logger.warning("[preview_tts] Error: %s", e)
                    # The cached provider may be in a bad state (e.g. OOM
                    # mid-load): drop it so the next preview starts clean.
                    _cleanup_preview_provider()
                    raise
        if os.path.exists(out_path):
            with open(out_path, "rb") as f:
                return f.read()
    return None
