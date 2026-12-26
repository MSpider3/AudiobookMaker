"""
audiobook_factory/chapter_pipeline.py
======================================
Per-chapter synthesis pipeline.

Stage A: plans the chapter's chunks and fills one shared work queue, longest
         chunk first.
Stage B: one worker thread per GPU pulls batches off that queue, synthesizes
         them, verifies each chunk and writes it to the chunk cache.
Stage C: reassembles chunks in reading order, inserts pauses and masters the
         chapter to a loudness-normalised WAV.

The queue is shared rather than split per device, so the GPUs balance
themselves: a faster card simply takes more batches, and if one card fails
its batch goes back on the queue for the others.
"""
from __future__ import annotations

from asyncio import CancelledError
import atexit
import concurrent.futures
import dataclasses
from dataclasses import dataclass, field
import logging
import os
from pathlib import Path
import queue
import tempfile
import threading
import time
from typing import Callable, TYPE_CHECKING

import gc
import torch
from audiobook_factory.gpu_pool import GPUDetector, ProviderPool
from audiobook_factory.chunk_planner import _chunk
from audiobook_factory.config import AudiobookConfig, CancelToken, retake_config
from audiobook_factory.narration_delivery import Direction, delivery_scope
from audiobook_factory.narration_quality import inspect_clip
from audiobook_factory import chunk_store, voice_palette
from audiobook_factory.chunk_verifier import VOICE_DIFFERS
from audiobook_factory.utils import _check_rust, _cleanup_chunk_files

if TYPE_CHECKING:
    from audiobook_factory.chunk_verifier import ChunkVerifier
    from audiobook_factory.tts_providers.base_tts_provider import BaseTTSProvider

logger = logging.getLogger(__name__)

__all__ = ["run_chapter_pipeline", "_validate_chunk_file"]

_PARTIAL_FLUSH_CHUNK_COUNT: int = 20
_MINIMUM_CHUNK_WAV_BYTES: int = 1000
# Minimum valid WAV file size. Files smaller than this are corrupted.
_SEQUENTIAL_BATCH_SIZE: int = 1
# Batch size for providers that synthesize one text at a time anyway. One
# chunk per take keeps the GPUs finishing together: with 4, a Ming chapter on
# 2 x T4 left one GPU idle for a third of the chapter (5 vs 8 chunks).
_IDLE_WORKER_POLL_SECONDS: float = 0.1
# How often a device with nothing to do re-checks the queue while another works.
_FATAL_VERDICT_SCORE: float = 10.0
# ChunkVerdict.score at or above this means the chunk has no usable audio.
# The verifier caps every other score at chunk_verifier._MAX_SCORE, below this,
# so a chunk that only fails on length or transcript is kept and flagged.


def _expand_chunks(
    sentences: list[str],
    max_len: int,
    pause: float,
    chunk_pauses: list[float] | None = None,
    *,
    owners: list[int] | None = None,
) -> tuple[list[str], list[float]]:
    """Splits each entry further where its script needs a lower limit.

    The result is the chapter's chunk list as numbered in the chunk cache and
    in ``flagged_chunks``; it can be longer than *sentences* (mixed-script text).

    Returns:
        ``(chunks, pauses)``: chunk texts in reading order and the seconds of
        silence after each. An entry's own pause (``chunk_pauses``) follows its
        last piece; the pieces before it get *pause*.
    """
    chunks: list[str] = []
    pauses: list[float] = []
    for position, sent in enumerate(sentences):
        pieces = [piece for piece in _chunk(sent, max_len) if piece and piece.strip()]
        trailing = float(pause)
        if chunk_pauses is not None and position < len(chunk_pauses):
            trailing = float(chunk_pauses[position])
        for piece_index, piece in enumerate(pieces):
            chunks.append(piece)
            if owners is not None:
                owners.append(position)
            pauses.append(trailing if piece_index == len(pieces) - 1 else float(pause))
    return chunks, pauses


def _validate_chunk_file(path: str) -> bool:
    """Returns True if the chunk WAV file exists and is not corrupted.

    Args:
        path: File path to validate.

    Returns:
        True if file exists and is >= _MINIMUM_CHUNK_WAV_BYTES bytes.
    """
    if not os.path.exists(path):
        return False
    if path.lower().endswith(".flac"):
        # FLAC compresses silence to a few dozen bytes, so judge it by its frame count.
        try:
            import soundfile as sf
            return sf.info(path).frames > 0
        except Exception as exc:
            logger.warning("Unreadable FLAC chunk %s (%s); treating as corrupted.", path, exc)
            return False
    size = os.path.getsize(path)
    if size < _MINIMUM_CHUNK_WAV_BYTES:
        logger.warning(
            "Chunk file too small (%d bytes, minimum %d): %s. "
            "Treating as corrupted and re-synthesizing.",
            size, _MINIMUM_CHUNK_WAV_BYTES, path,
        )
        return False
    return True


_disk_io_executor = concurrent.futures.ThreadPoolExecutor(
    max_workers=2,
    thread_name_prefix="audiobookmaker_disk_io",
)
atexit.register(_disk_io_executor.shutdown, wait=True)


@dataclass
class _SynthResult:
    chunk_index: int
    audio: bytes | str
    duration: float


@dataclass
class _WorkShare:
    """Splits the chunk queue between Stage B workers.

    Without it the first device to start takes a whole batch, which on a
    short chapter is every chunk, and the other GPUs sit idle. Each grab is
    capped at an even share of what is queued among the devices that are
    free to take it, and a worker that finds the queue empty waits while
    another one is mid-batch, because that batch comes back to the queue if
    its device fails.

    Attributes:
        workers: Stage B workers still running.
        styles: Directions keyed by physical chunk index.
        takes: Alternate take plans keyed by physical chunk index.
        reuse_takes: Whether to read previously cached candidates.
        voices: ``(recording, transcript, WAV bytes)`` keyed by physical chunk
            index, when lines are spoken from a voice palette.
        batches: Batches each device has finished.
        busy_seconds: Time each device spent synthesizing.
        _busy: Workers currently synthesizing a batch.
        _lock: Mutex for the counters and for taking a batch.
    """

    workers: int = 1
    styles: dict[int, Direction] = field(default_factory=dict)
    takes: dict[int, tuple[int, int | None]] = field(default_factory=dict)
    reuse_takes: bool = True
    current: dict[int, tuple[str, int | None]] = field(default_factory=dict)
    voices: dict[int, tuple[str, str, bytes]] = field(default_factory=dict)
    batches: dict[str, int] = field(default_factory=dict, init=False)
    busy_seconds: dict[str, float] = field(default_factory=dict, init=False)
    _busy: int = field(default=0, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    def take(self, work_queue: queue.Queue, batch_size: int) -> list[tuple[int, str]]:
        """Takes up to *batch_size* items, but no more than an even share.

        The share is counted among the workers that are not busy: a device
        that is free while the others are mid-batch takes full batches.
        While several are free, chunks are dealt in turn: the queue is
        longest first, so each device gets every n-th chunk, the same count
        and nearly the same length of text. Taking the first half instead
        gave one T4 2,500 characters and the other 684.
        """
        with self._lock:
            free_workers = max(1, self.workers - self._busy)
            with work_queue.mutex:
                queued = list(work_queue.queue)
                # One engine call has one reference recording.
                alike = [item for item in queued if self.voices.get(item[0]) == self.voices.get(queued[0][0])]
                wanted = max(1, min(int(batch_size), -(-len(alike) // free_workers)))
                batch = alike[::free_workers][:wanted]
                # A batch is directed by text, so the same words said two ways cannot share one.
                spoken: dict[str, Direction | None] = {}
                batch = [item for item in batch if spoken.setdefault(item[1], self.styles.get(item[0]))
                         == self.styles.get(item[0])]
                taken = {id(item) for item in batch}
                work_queue.queue.clear()
                work_queue.queue.extend(item for item in queued if id(item) not in taken)
            if batch:
                self._busy += 1
            return batch

    def finish(self) -> None:
        """Marks this worker's current batch as done (or handed back)."""
        with self._lock:
            self._busy = max(0, self._busy - 1)

    def record(self, device: str, seconds: float) -> None:
        """Notes one finished batch of *device* and how long it took."""
        with self._lock:
            self.batches[device] = self.batches.get(device, 0) + 1
            self.busy_seconds[device] = self.busy_seconds.get(device, 0.0) + max(0.0, seconds)

    def retire(self) -> None:
        """Removes a stopping worker from the share calculation."""
        with self._lock:
            self.workers = max(0, self.workers - 1)

    @property
    def others_busy(self) -> bool:
        """True while any worker holds a batch that could still be returned."""
        with self._lock:
            return self._busy > 0


@dataclass
class _ProgressState:
    """Thread-safe shared progress counter for Stage B workers.

    Attributes:
        total: Total chunk count, set once before threads start.
        callback: Optional callback invoked after each increment.
        _done: Internal counter protected by _lock.
        _lock: Mutex for thread-safe increment.
    """

    total: int
    callback: Callable[[int, int], None] | None
    _done: int = field(default=0, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    def increment(self) -> None:
        """Increments done count and calls callback if registered.

        Thread-safe.
        """
        with self._lock:
            self._done += 1
            done = self._done
        if self.callback is not None:
            try:
                self.callback(done, self.total)
            except TypeError:
                try:
                    self.callback(done / self.total if self.total > 0 else 0.0)
                except Exception as exc:
                    logger.warning("Progress callback failed: %s", exc)


def _concat_partial(
    chunk_paths: list[str],
    out_path: str,
    config: AudiobookConfig,
    pauses: list[float] | None = None,
    neutral: list[bool] | None = None,
) -> list[float] | None:
    """Concatenates chunk WAV files with pause padding into an intermediate partial WAV file without loudnorm.

    Args:
        chunk_paths: Chunk WAV files in reading order.
        out_path: Destination WAV.
        config: AudiobookConfig; ``config.pause`` is the default silence.
        pauses: Seconds of silence after each chunk, aligned with
            ``chunk_paths``. Defaults to ``config.pause`` for every chunk.
        neutral: Which chunks are spoken plainly; only those are level matched.

    Returns:
        With a studio step on (``studio_sound``), each chunk's seconds in the
        written audio; otherwise None.

    Raises:
        RuntimeError: If a chunk file is missing or unreadable. Skipping it
            would drop its audio from the chapter without a trace.
    """
    if pauses is None or len(pauses) != len(chunk_paths):
        pauses = [float(config.pause)] * len(chunk_paths)
    missing = [p for p in chunk_paths if not p or not os.path.exists(p)]
    if missing:
        raise RuntimeError(f"{len(missing)} chunk file(s) missing before concatenation: {missing[:3]}")
    valid_paths, valid_pauses = list(chunk_paths), list(pauses)
    import numpy as np
    import soundfile as sf
    from audiobook_factory import studio_sound

    if studio_sound.enabled(config):
        try:
            return studio_sound.join(valid_paths, out_path, config, valid_pauses, neutral)
        except (OSError, RuntimeError, ValueError) as exc:
            raise RuntimeError(f"Failed to join the chunks: {exc}") from exc

    # The provider decides the rate of its chunks; config.sample_rate is the
    # *output* rate and is applied when the chapter is encoded. Stamping the
    # partial with config.sample_rate would change pitch and speed whenever
    # the two differ.
    sr = 0

    segments = []
    for i, p in enumerate(valid_paths):
        try:
            data, chunk_sr = sf.read(p, dtype="float32")
            if data.ndim > 1:
                data = data.mean(axis=1)
            if len(data) > 0:
                if sr == 0:
                    sr = int(chunk_sr)
                segments.append(studio_sound.micro_fade(data, sr))
                segments.append(np.zeros(int(max(0.0, valid_pauses[i]) * sr), dtype=np.float32))
        except Exception as exc:
            raise RuntimeError(f"Failed to read chunk {p} during partial concat: {exc}") from exc
    if segments:
        raw = np.concatenate(segments)
        sf.write(out_path, raw, sr)
    return None


def _spoken_plainly(style: Direction | None, voice: tuple[str, str, bytes] | None) -> bool:
    """False for a line directed or recorded as soft, tense, angry or projected."""
    from audiobook_factory.review_report import _neutral

    return _neutral(style) and (voice is None or Path(voice[0]).stem == "neutral")


def _master_final(partial_paths: list[str], out_path: str, config: AudiobookConfig) -> bool:
    """Final mastering pass applying loudness normalization (LUFS/true_peak).

    Returns:
        True when the written WAV is loudness-normalised. False when
        normalisation was unavailable and the audio was written as-is, so the
        caller can normalise while encoding instead.
    """
    missing = [p for p in partial_paths if not p or not os.path.exists(p)]
    if missing:
        raise RuntimeError(f"{len(missing)} partial file(s) missing before mastering: {missing[:3]}")
    valid_paths = [p for p in partial_paths if os.path.getsize(p) >= 100]
    if not valid_paths:
        return False
    normalized = True
    if _check_rust():
        import audiobook_rust

        bitrate_kbps = getattr(config, "bitrate_kbps", 64)
        audiobook_rust.master_audio(
            valid_paths,
            out_path,
            0.0,  # pause already inserted between chunks during partial concat
            int(config.sample_rate),
            float(config.lufs),
            float(config.true_peak),
            int(bitrate_kbps),
        )
    else:
        import numpy as np
        import soundfile as sf

        segments = []
        sr = int(config.sample_rate)
        for p in valid_paths:
            try:
                data, sr = sf.read(p, dtype="float32")
                if len(data) > 0:
                    segments.append(data)
            except Exception as exc:
                raise RuntimeError(f"Failed to read partial {p} during final mastering: {exc}") from exc
        if segments:
            raw = np.concatenate(segments)
            # EBU R128 loudness normalisation with a peak limiter, in pure Python.
            try:
                from audiobook_factory.loudness import normalize_loudness

                if raw.ndim > 1:
                    raw = raw.mean(axis=1)
                raw, _result = normalize_loudness(
                    raw, int(sr), float(config.lufs), float(config.true_peak)
                )
            except Exception as norm_err:
                normalized = False
                logger.warning("pyloudnorm mastering normalization fallback error: %s", norm_err)

            sf.write(out_path, raw, int(sr))
    return normalized


def _can_batch(provider: BaseTTSProvider) -> bool:
    """Whether the engine speaks several texts in one pass."""
    info = provider.info() if hasattr(provider, "info") else None
    return info is None or info.supports_batch


def _batch_size_for(device: str, provider: BaseTTSProvider, config: AudiobookConfig) -> int:
    """Chooses how many chunks a device synthesizes per provider call.

    Measured once per chapter, right after the previous chapter released its
    memory, so PyTorch's own allocator cache cannot shrink later batches.
    """
    explicit = int(getattr(config, "batch_size", 0) or 0)
    if explicit > 0:
        return explicit
    if not _can_batch(provider):
        return _SEQUENTIAL_BATCH_SIZE
    return GPUDetector.suggest_batch_size(
        device, config.max_len, getattr(config, "vram_headroom_gb", 2.0)
    )


def _as_wav_bytes(audio: bytes | str, chunk_index: int) -> bytes:
    """Returns a provider result as WAV bytes, whether it handed back bytes or a path."""
    if isinstance(audio, (bytes, bytearray)):
        data = bytes(audio)
    elif isinstance(audio, str):
        with open(audio, "rb") as fh:
            data = fh.read()
    else:
        raise RuntimeError(f"Unexpected audio type for chunk {chunk_index}: {type(audio).__name__}")
    if len(data) < 100:
        raise RuntimeError(
            f"Chunk {chunk_index} audio synthesis returned empty data ({len(data)} bytes)"
        )
    return data


def _check_hints(config: AudiobookConfig, text: str) -> dict[str, bool]:
    """``{"expressive": True}`` for a line directed or recorded as soft, tense, angry or projected."""
    from audiobook_factory.narration_delivery import current_directions, line_style

    scoped = current_directions()
    style = scoped.get(text) if isinstance(scoped, dict) else scoped
    if "directed" in (getattr(config, "tts_options", None) or {}).values():
        style = line_style(style if style is None or isinstance(style, str) else style[0], text)
    voice = (config.voice_file, "", b"") if getattr(config, "voice_palette", "") else None
    return {} if _spoken_plainly(style, voice) else {"expressive": True}


def _verify_and_repair(
    provider: BaseTTSProvider,
    verifier: "ChunkVerifier",
    chunk_index: int,
    text: str,
    audio: bytes,
    duration: float,
    voice_ref: bytes,
    config: AudiobookConfig,
    cancel_token: CancelToken,
    device: str | None = None,
) -> tuple[bytes, float, str | None]:
    """Checks one chunk and re-synthesizes it while it fails.

    Returns:
        ``(audio, duration, flag)``. ``flag`` is None when the chunk passed
        (possibly after a retry), otherwise the reason the best attempt was
        still rejected.

    Raises:
        RuntimeError: If every attempt produced no usable audio at all.
    """
    hints = _check_hints(config, text)
    verdict = verifier.check(text, audio, duration, device=device, **hints)
    if verdict.ok:
        return audio, duration, None

    best = (verdict.score, audio, duration, verdict.reason)
    retries = max(0, int(getattr(config, "verify_max_retries", 2)))
    for attempt in range(1, retries + 1):
        if cancel_token.is_cancelled:
            break
        logger.info(
            "[verify] Chunk %d rejected (%s); re-synthesizing (%d/%d).",
            chunk_index, best[3], attempt, retries,
        )
        try:
            speaking, reference = config, voice_ref
            if best[3].startswith(VOICE_DIFFERS) and getattr(config, "voice_palette", ""):
                # This style's recording pulls the voice away: say the line from neutral.wav instead.
                speaking = voice_palette.reference(config)
                reference = Path(speaking.voice_file).read_bytes()
                provider.config = speaking
            seed = int(getattr(config, "seed", -1) if getattr(config, "seed", -1) is not None else -1)
            if seed >= 0:
                # A fixed seed would reproduce the same bad take.
                provider.config = retake_config(speaking, attempt=attempt)
            new_audio, new_duration = provider.synthesize(text, reference, return_bytes=True)
            new_audio = _as_wav_bytes(new_audio, chunk_index)
        except CancelledError:
            raise
        except Exception as exc:
            logger.warning("[verify] Re-synthesis of chunk %d failed: %s", chunk_index, exc)
            continue
        finally:
            provider.config = config
        new_verdict = verifier.check(text, new_audio, new_duration, device=device, **hints)
        if new_verdict.ok:
            return new_audio, new_duration, None
        if new_verdict.score < best[0]:
            best = (new_verdict.score, new_audio, new_duration, new_verdict.reason)

    if best[0] >= _FATAL_VERDICT_SCORE:
        raise RuntimeError(
            f"Chunk {chunk_index} has no usable audio after {retries + 1} attempt(s): {best[3]}"
        )
    return best[1], best[2], best[3]


def _synthesize_takes(
    provider: BaseTTSProvider,
    chunk_index: int,
    text: str,
    voice_ref: bytes,
    config: AudiobookConfig,
    out_dir: str,
    cancel_token: CancelToken,
    take_plan: tuple[int, int | None],
    reuse_takes: bool,
    verifier: ChunkVerifier | None,
    device: str | None,
    current: tuple[str, int | None] | None = None,
) -> tuple[bytes, float, str | None]:
    """Screen a bounded set of candidates under the worker's delivery scope.

    With *current* (``(chunk file in the book, its take number)``) the other
    takes are only added beside it: the book's audio is returned unchanged.
    """
    count, selected = take_plan
    folder = Path(out_dir) / chunk_store.TAKES_DIR_NAME / str(chunk_index)
    folder.mkdir(parents=True, exist_ok=True)
    candidates: dict[int, tuple[list[str], float, bytes, float]] = {}
    failures: dict[int, str] = {}
    seed = int(config.seed) if config.seed is not None else -1
    order = list(range(1, count + 1))
    if selected is not None and reuse_takes and (folder / f"{selected}.wav").is_file():
        order.remove(selected)
        order.insert(0, selected)
    if current is not None and current[1] in order:
        order.remove(current[1])
    for take in order:
        if cancel_token.is_cancelled:
            raise CancelledError("Chapter pipeline cancelled during take generation.")
        path = folder / f"{take}.wav"
        report = inspect_clip(path) if reuse_takes else None
        cached = report is not None and not (set(report["flags"]) - {"clipping"})
        if not cached:
            original_config = provider.config
            try:
                if seed >= 0 and take > 1:
                    provider.config = retake_config(config, take=take)
                audio, _ = provider.synthesize(text, voice_ref, return_bytes=True)
                data = _as_wav_bytes(audio, chunk_index)
            except CancelledError:
                raise
            except Exception as exc:
                failures[take] = str(exc)
                continue
            finally:
                provider.config = original_config
            with tempfile.TemporaryDirectory(dir=folder) as temp:
                staged = Path(temp) / "take.wav"
                staged.write_bytes(data)
                report = inspect_clip(staged)
                if set(report["flags"]) - {"clipping"}:
                    failures[take] = ", ".join(report["flags"])
                    continue
                staged.replace(path)
        else:
            data = path.read_bytes()
        assert report is not None and report["duration"] is not None
        duration = report["duration"]
        flags = report["flags"]
        score = 0.0
        if verifier is not None and verifier.enabled:
            hints = _check_hints(config, text)
            if getattr(verifier, "mode", "") == "difficult":
                hints["transcribe"] = True  # several takes: the line was worth a closer look
            verdict = verifier.check(text, data, duration, device=device, **hints)
            if verdict.score >= _FATAL_VERDICT_SCORE:
                failures[take] = verdict.reason
                path.unlink(missing_ok=True)
                continue
            score = verdict.score
            if not verdict.ok:
                flags.append(verdict.reason)
        if cached and take == selected:
            # Selecting a cached take must not retry previously rejected alternatives.
            return data, duration, ", ".join(flags) or None
        candidates[take] = flags, score, data, duration

    for take, reason in failures.items():
        logger.warning("[takes] Chunk %d rejected take %d: %s", chunk_index, take, reason)
    if current is not None:
        import soundfile

        return Path(current[0]).read_bytes(), soundfile.info(current[0]).duration, None
    if selected is not None and selected not in candidates:
        raise RuntimeError(f"Chunk {chunk_index} selected take {selected} is unusable: {failures[selected]}")
    if not candidates:
        detail = "; ".join(f"take {take}: {reason}" for take, reason in failures.items())
        raise RuntimeError(f"Chunk {chunk_index} has no usable narration takes: {detail}")
    if selected is None:
        selected = min(candidates, key=lambda take: (len(candidates[take][0]), candidates[take][1]))
    flags, _, data, duration = candidates[selected]
    return data, duration, ", ".join(flags) or None


def _synthesize_batch(
    batch: list[tuple[int, str]],
    provider: BaseTTSProvider,
    voice_ref: bytes,
    config: AudiobookConfig,
    out_dir: str,
    master_queue: queue.Queue,
    cancel_token: CancelToken,
    progress_state: _ProgressState,
    chapter_index: int,
    verifier: "ChunkVerifier | None" = None,
    chunk_completed_cb: Callable[[int], None] | None = None,
    chunks_completed_cb: Callable[[list[int]], None] | None = None,
    chunk_flagged_cb: Callable[[int, str], None] | None = None,
    device: str | None = None,
    *,
    takes: dict[int, tuple[int, int | None]] | None = None,
    reuse_takes: bool = True,
    current: dict[int, tuple[str, int | None]] | None = None,
) -> None:
    """Synthesizes one batch, verifies it and hands each chunk to Stage C.

    Not thread-safe for the provider — the caller owns it exclusively.

    Args:
        batch: ``(chunk_index, text)`` pairs to synthesize together.
        provider: Provider instance exclusively owned by the calling thread.
        voice_ref: Voice reference WAV bytes.
        config: AudiobookConfig.
        out_dir: Chapter temp directory holding the chunk cache.
        master_queue: Output queue to Stage C.
        cancel_token: Cancellation token.
        progress_state: Shared progress counter.
        chapter_index: Chapter number used in chunk filenames.
        verifier: Optional chunk verifier.
        chunk_completed_cb: Optional per-chunk callback (legacy).
        chunks_completed_cb: Optional callback receiving every chunk index
            finished by this batch, called once.
        chunk_flagged_cb: Optional callback for chunks kept despite failing
            verification.
        device: The GPU running *provider*; its own Whisper checks the chunks.
        takes: Multiple-take plans keyed by physical chunk index.
        reuse_takes: Reuse candidate WAVs from a previous attempt.
        current: Chunks whose book audio stays while takes are added (see ``_synthesize_takes``).

    Raises:
        Exception: Anything the provider raises; the caller decides what to
            do with the unfinished chunks.
    """
    takes = takes or {}
    texts = [text for index, text in batch if index not in takes]
    results = provider.synthesize_batch(texts=texts, voice_ref=voice_ref, return_bytes=True) if texts else []
    if len(results) != len(texts):
        raise RuntimeError(
            f"{provider.get_name()} returned {len(results)} results for a batch of {len(texts)}."
        )

    ordinary = iter(results)
    finished: list[int] = []
    try:
        for chunk_index, text in batch:
            if chunk_index in takes:
                data, duration, flag = _synthesize_takes(
                    provider, chunk_index, text, voice_ref, config, out_dir, cancel_token,
                    takes[chunk_index], reuse_takes, verifier, device,
                    current=(current or {}).get(chunk_index),
                )
            else:
                audio, duration = next(ordinary)
                data = _as_wav_bytes(audio, chunk_index)
                flag = None
                if verifier is not None and verifier.enabled:
                    data, duration, flag = _verify_and_repair(
                        provider, verifier, chunk_index, text, data, duration,
                        voice_ref, config, cancel_token, device=device,
                    )
            if flag:
                logger.warning(
                    "[verify] Chapter %d chunk %d kept (best take) despite failing verification: %s",
                    chapter_index, chunk_index, flag,
                )
                if chunk_flagged_cb is not None:
                    chunk_flagged_cb(chunk_index, flag)
            path = chunk_store.write_chunk(out_dir, chapter_index, chunk_index, data)
            master_queue.put(_SynthResult(chunk_index, audio=path, duration=duration))
            finished.append(chunk_index)
            progress_state.increment()
            if chunk_completed_cb is not None:
                try:
                    chunk_completed_cb(chunk_index)
                except Exception as cb_exc:
                    logger.warning("chunk_completed_cb failed for chunk %d: %s", chunk_index, cb_exc)
    finally:
        if finished and chunks_completed_cb is not None:
            try:
                chunks_completed_cb(finished)
            except Exception as cb_exc:
                logger.warning("chunks_completed_cb failed: %s", cb_exc)


def _stage_b_device_worker(
    device: str,
    provider: BaseTTSProvider,
    work_queue: queue.Queue,
    master_queue: queue.Queue,
    voice_ref: bytes,
    config: AudiobookConfig,
    out_dir: str,
    cancel_token: CancelToken,
    progress_state: _ProgressState,
    chapter_index: int,
    worker_errors: list[BaseException],
    verifier: "ChunkVerifier | None" = None,
    chunk_completed_cb: Callable[[int], None] | None = None,
    chunks_completed_cb: Callable[[list[int]], None] | None = None,
    chunk_flagged_cb: Callable[[int, str], None] | None = None,
    device_stats: dict[str, int] | None = None,
    share: _WorkShare | None = None,
) -> None:
    """Dedicated synthesis thread for one GPU device.

    Pulls batches from the shared ``work_queue`` until it is empty and no
    other device is still working. If a batch fails, its unfinished chunks go
    back on the queue for the other devices and this worker stops; the
    chapter only fails if chunks are still missing once every worker has
    stopped. Always puts exactly one ``None`` sentinel on ``master_queue``
    when it exits.

    Args:
        device: The device string this thread owns ("cuda:0", "cuda:1").
        provider: The BaseTTSProvider instance bound to this device.
        work_queue: Shared queue of ``(chunk_index, text)`` items.
        master_queue: Shared output queue to Stage C.
        voice_ref: Voice reference WAV bytes.
        config: AudiobookConfig for batch size and model settings.
        out_dir: Chapter temp directory for chunk file storage.
        cancel_token: Cooperative cancellation token.
        progress_state: Shared mutable counter for progress_callback tracking.
        chapter_index: Chapter number.
        worker_errors: Shared list collecting the error of each failed worker.
        verifier: Optional chunk verifier.
        chunk_completed_cb: Optional per-chunk callback.
        chunks_completed_cb: Optional per-batch callback.
        chunk_flagged_cb: Optional callback for chunks that failed verification.
        device_stats: Optional dict receiving the number of chunks this
            device synthesized, keyed by device.
        share: Work-splitting state shared by every worker of the chapter.
    """
    share = share if share is not None else _WorkShare()
    retired = False
    holding = False  # True while this worker has a batch the others may need back
    try:
        if verifier is not None and verifier.enabled:
            # Load this GPU's Whisper first, so the batch size leaves room for it.
            verifier.prepare(device)
        batch_size = max(1, _batch_size_for(device, provider, config))
        while not cancel_token.is_cancelled:
            limit = getattr(provider, "batch_size_limit", None)
            if limit and limit < batch_size:
                logger.info(
                    "Stage B worker on %s: batch size %d -> %d after an out-of-memory retry.",
                    device, batch_size, limit,
                )
                batch_size = max(1, int(limit))
            batch = share.take(work_queue, 1 if share.styles and not _can_batch(provider) else batch_size)
            if not batch:
                if share.others_busy:
                    # A device that fails hands its batch back; stay for it.
                    time.sleep(_IDLE_WORKER_POLL_SECONDS)
                    continue
                break
            holding = True

            written: set[int] = set()

            def _note_written(indices: list[int]) -> None:
                written.update(indices)
                if device_stats is not None:
                    device_stats[device] = device_stats.get(device, 0) + len(indices)
                if chunks_completed_cb is not None:
                    chunks_completed_cb(indices)

            batch_started = time.monotonic()
            try:
                batch_config, batch_ref = config, voice_ref
                if share.voices:
                    recording, words, batch_ref = share.voices[batch[0][0]]
                    batch_config = dataclasses.replace(config, voice_file=recording, voice_transcript=words)
                    provider.config = batch_config
                # One line is directed whatever the engine does to its text; a batch by text.
                directions = {text: share.styles[index] for index, text in batch if index in share.styles}
                if len(batch) == 1:
                    directions = share.styles.get(batch[0][0])
                with delivery_scope(directions or None):
                    _synthesize_batch(
                        batch, provider, batch_ref, batch_config, out_dir, master_queue,
                        cancel_token, progress_state, chapter_index, verifier,
                        chunk_completed_cb, _note_written, chunk_flagged_cb, device=device,
                        **({"takes": share.takes, "reuse_takes": share.reuse_takes} if share.takes else {}),
                        **({"current": share.current} if share.current else {}),
                    )
                share.record(device, time.monotonic() - batch_started)
            except CancelledError:
                logger.debug("Stage B worker on %s cancelled cleanly.", device)
                break
            except Exception as exc:
                unfinished = [item for item in batch if item[0] not in written]
                logger.error(
                    "Stage B worker on %s failed (%s: %s); returning %d chunk(s) to the queue.",
                    device, type(exc).__name__, exc, len(unfinished),
                    exc_info=True,
                )
                worker_errors.append(exc)
                # Leave the share before handing the work back, so the other
                # devices divide it among themselves.
                share.retire()
                retired = True
                for item in unfinished:
                    work_queue.put(item)
                break
            share.finish()
            holding = False
    except Exception as exc:
        logger.exception("Stage B worker on %s crashed", device)
        worker_errors.append(exc)
    finally:
        # Whatever ended this worker, the others must not wait on it.
        if not retired:
            share.retire()
        if holding:
            share.finish()
        # Stage C waits for one sentinel per worker.
        master_queue.put(None)


def run_chapter_pipeline(
    sentences: list[str],
    voice_ref: bytes,
    out_wav_path: str,
    out_dir: str,
    chapter_index: int,
    config: AudiobookConfig,
    pool: ProviderPool,
    cancel_token: CancelToken,
    log_callback: Callable[[str], None],
    progress_callback: Callable[[int, int], None] | None = None,
    pinned_device: str | tuple[str, ...] | None = None,
    completed_chunks: list[int] | None = None,
    chunk_completed_cb: Callable[[int], None] | None = None,
    *,
    chunk_pauses: list[float] | None = None,
    chunk_styles: list[Direction | None] | None = None,
    keep_edited_styles: bool = False,
    chunk_takes: list[tuple[int, int | None]] | None = None,
    chunk_voices: list[tuple[str, str, bytes]] | None = None,
    verifier: "ChunkVerifier | None" = None,
    chunks_completed_cb: Callable[[list[int]], None] | None = None,
    chunk_flagged_cb: Callable[[int, str], None] | None = None,
    master_info: dict | None = None,
    chunk_text_overrides: dict[int, str] | None = None,
    more_takes: dict[int, int] | None = None,
) -> list[float]:
    """Synthesizes, masters, and writes one chapter.

    Args:
        sentences: The chapter's chunk texts in reading order. An entry
            longer than ``config.max_len`` is split further.
        voice_ref: Preprocessed voice reference audio bytes.
        out_wav_path: Full path where the final mastered WAV must be written.
        out_dir: Directory for temporary chunk files.
        chapter_index: Chapter number used for chunk filenames and logging.
        config: AudiobookConfig for this generation job.
        pool: The ProviderPool to acquire GPU providers from.
        cancel_token: CancelToken for cooperative cancellation.
        log_callback: Log callback for logging output.
        progress_callback: Optional progress callback receiving (chunks_done, total_chunks).
        pinned_device: Device string to lock all synthesis to a single GPU, or a
            tuple of device strings to share the chapter among those GPUs only.
            None uses every GPU of the pool.
        completed_chunks: Chunk indices that may be reused from the cache
            (each must still be a valid file). ``None`` reuses every valid
            chunk file found in ``out_dir``; ``[]`` reuses nothing.
        chunk_completed_cb: Optional callback invoked after each chunk succeeds.
        chunk_pauses: Seconds of silence after each entry of ``sentences``.
            Defaults to ``config.pause`` for all.
        chunk_styles: Optional delivery direction for each entry of ``sentences``.
        keep_edited_styles: The styles were chosen by a reviewer, not derived from
            the text, so a hand-edited chunk keeps its own.
        chunk_takes: Candidate count (1–3) and optional 1-based manual selection
            for each entry of ``sentences``. The plan follows all secondary splits.
            The caller must invalidate cached chunks when the selection changes,
            and cached candidates when their audio inputs change.
        verifier: Optional ChunkVerifier applied to every synthesized chunk.
        chunks_completed_cb: Optional callback invoked once per batch with
            the chunk indices it finished.
        chunk_flagged_cb: Optional callback for chunks kept despite failing
            verification, receiving (chunk_index, reason).
        master_info: Optional dict; ``master_info["normalized"]`` is set to
            whether the written WAV is loudness-normalised.
        chunk_voices: ``(recording, transcript, WAV bytes)`` per entry of
            *sentences*; it replaces *voice_ref* for that entry's chunks.
        chunk_text_overrides: ``{chunk index: text}`` spoken instead of the
            planned text (the chunk editor). Applied after the plan, so the
            cache key is unaffected.
        more_takes: ``{chunk index: total takes}`` to make for chunks that are
            already in the book. Their audio stays; only the missing takes are spoken.

    Chunk files stay in ``out_dir`` (FLAC) after the chapter is mastered, so a
    chunk can later be edited and remade on its own; the caller decides when
    they are deleted.

    Returns:
        List of float durations in seconds, one per chunk.

    Raises:
        CancelledError: If cancel_token.is_cancelled becomes True.
        RuntimeError: If any stage fails in a non-recoverable way.
    """
    if cancel_token.is_cancelled:
        raise CancelledError("Chapter pipeline cancelled before start.")

    if chunk_takes is not None:
        if len(chunk_takes) != len(sentences) or any(
            type(count) is not int or not 1 <= count <= 3
            or (selected is not None and (type(selected) is not int or not 1 <= selected <= count))
            for count, selected in chunk_takes
        ):
            raise ValueError("Expected one plan per sentence with 1–3 takes and an optional 1-based selection.")
        if "voicedesign" in (config.tts_model_name or "").lower() and any(count > 1 for count, _ in chunk_takes):
            raise ValueError("Use a fixed voice or clone for multiple takes.")
    more_takes = more_takes or {}
    if more_takes and "voicedesign" in (config.tts_model_name or "").lower():
        raise ValueError("Use a fixed voice or clone for multiple takes.")

    os.makedirs(out_dir, exist_ok=True)

    # ── Stage A: plan chunks ──────────────────────────────────────────────────
    paced = bool(getattr(config, "narration_pacing", False))
    owners = [] if chunk_styles or chunk_takes or chunk_voices or paced else None
    all_chunks, pauses = _expand_chunks(sentences, config.max_len, float(config.pause), chunk_pauses, owners=owners)
    overrides = chunk_text_overrides or {}
    all_chunks = [overrides.get(i, text) for i, text in enumerate(all_chunks)]

    total_chunks = len(all_chunks)
    if total_chunks == 0:
        log_callback(f"  [Ch{chapter_index}] No text chunks to synthesize.")
        return []

    master_queue: queue.Queue[_SynthResult | None] = queue.Queue()
    progress_state = _ProgressState(total=total_chunks, callback=progress_callback)

    # ── Reuse chunks already in the cache ─────────────────────────────────────
    cached_results: dict[int, _SynthResult] = {}
    pending_items: list[tuple[int, str]] = []
    reusable = None if completed_chunks is None else set(completed_chunks)
    resume = getattr(config, "resume_incomplete_chunks", True) and reusable != set()

    for idx, chunk_text in enumerate(all_chunks):
        if resume and idx not in more_takes and (reusable is None or idx in reusable):
            chunk_path = chunk_store.existing_chunk(out_dir, chapter_index, idx)
            if chunk_path and _validate_chunk_file(chunk_path):
                try:
                    import soundfile
                    info = soundfile.info(chunk_path)
                    cached_results[idx] = _SynthResult(idx, audio=chunk_path, duration=info.duration)
                    progress_state.increment()
                    continue
                except Exception as exc:
                    logger.warning("Failed to read cached chunk %s: %s — re-synthesizing.", chunk_path, exc)
        pending_items.append((idx, chunk_text))

    cached_count = len(cached_results)
    pending_count = len(pending_items)

    # Longest first: batches are then made of similar-length chunks (little
    # padding, no short chunk waiting on a long one), and the heaviest batch
    # runs first so an out-of-memory condition shows up immediately.
    work_queue: queue.Queue[tuple[int, str]] = queue.Queue()
    voices = {i: chunk_voices[owner] for i, owner in enumerate(owners)} if chunk_voices else {}
    ordered = sorted(pending_items, key=lambda entry: len(entry[1]), reverse=True)
    if voices:  # lines of one recording stay together, so batches stay full
        ordered.sort(key=lambda entry: voices[entry[0]][0])
    for item in ordered:
        work_queue.put(item)

    # ── Take the GPUs ─────────────────────────────────────────────────────────
    # All of a chapter's GPUs are taken in one step: one at a time, two jobs
    # sharing the pool could each hold one and wait forever for the other.
    device_providers: dict[str, BaseTTSProvider] = {}
    if pending_count == 0:
        pass  # rebuilding from cached chunks: no synthesis, so no GPU is needed
    elif pool is None:
        raise RuntimeError(f"{pending_count} chunk(s) need synthesis but no TTS engine was loaded (rebuild-only run).")
    elif isinstance(pinned_device, str):
        # One GPU: the pinned one if it frees up quickly, else any free one.
        provider = pool.acquire(cancel_token=cancel_token, preferred_device=pinned_device)
        device_providers[pool.device_of_provider(provider)] = provider
    else:
        # None: every GPU of the pool; a tuple (parallel_mode="auto"): just those.
        device_providers = pool.acquire_devices(
            pool.devices if pinned_device is None else list(pinned_device), cancel_token=cancel_token,
        )
    active_devices = list(device_providers)
    stage_b_thread_count = len(active_devices)

    stage_b_threads: list[threading.Thread] = []
    worker_errors: list[BaseException] = []
    device_stats: dict[str, int] = {device: 0 for device in active_devices}
    work_share = _WorkShare(workers=max(1, stage_b_thread_count), reuse_takes=resume, voices=voices)
    if owners and chunk_styles:
        work_share.styles = {i: style for i, owner in enumerate(owners)
                             if (keep_edited_styles or i not in overrides) and (style := chunk_styles[owner])}
    if owners and chunk_takes:
        work_share.takes = {i: chunk_takes[owner] for i, owner in enumerate(owners)
                            if chunk_takes[owner][0] > 1}
    for i, count in more_takes.items():
        work_share.takes[i] = (count, None)
        if chunk := chunk_store.existing_chunk(out_dir, chapter_index, i):
            work_share.current[i] = (chunk, chunk_store.keep_take(out_dir, chapter_index, i))

    from audiobook_factory import studio_sound

    durations_res: list[float] = [0.0] * total_chunks
    # Studio steps look at the whole chapter, so it is joined in one piece at the end.
    studio = studio_sound.enabled(config)
    stage_c_exception: BaseException | None = None

    try:
        log_callback(
            f"  [Ch{chapter_index}] Synthesizing {total_chunks} chunk(s) "
            f"({cached_count} cached, {pending_count} pending) "
            + (f"on {stage_b_thread_count} device(s): {', '.join(active_devices)}..."
               if pending_count else "(re-mastering from the cache)...")
        )
        for provider in device_providers.values():
            # Pools outlive a single run, so a pooled provider still carries
            # the config of whichever job created it. It is exclusively ours
            # until release(), so point it at this job's settings.
            provider.config = config

        for device in active_devices:
            t = threading.Thread(
                target=_stage_b_device_worker,
                args=(
                    device,
                    device_providers[device],
                    work_queue,
                    master_queue,
                    voice_ref,
                    config,
                    out_dir,
                    cancel_token,
                    progress_state,
                    chapter_index,
                    worker_errors,
                    verifier,
                    chunk_completed_cb,
                    chunks_completed_cb,
                    chunk_flagged_cb,
                    device_stats,
                    work_share,
                ),
                name=f"StageB-{device}-Ch{chapter_index}",
                daemon=False,
            )
            stage_b_threads.append(t)

        # ── Stage C: Mastering Thread ─────────────────────────────────────────
        def _stage_c_worker():
            nonlocal stage_c_exception
            received_chunks: dict[int, _SynthResult] = dict(cached_results)
            stage_b_active_count = stage_b_thread_count
            next_expected_index = 0
            accumulated_audio_paths: list[str] = []
            accumulated_pauses: list[float] = []
            partial_files: list[str] = []
            pending_flushes: list[concurrent.futures.Future] = []

            def _flush_partial() -> None:
                p_path = os.path.join(out_dir, f"partial_{chapter_index}_{len(partial_files)}.wav")
                neutral = [_spoken_plainly(work_share.styles.get(i), voices.get(i))
                           for i in range(total_chunks)] if studio else None
                future = _disk_io_executor.submit(
                    _concat_partial, list(accumulated_audio_paths), p_path, config,
                    list(accumulated_pauses), neutral,
                )
                pending_flushes.append(future)
                partial_files.append(p_path)
                accumulated_audio_paths.clear()
                accumulated_pauses.clear()

            previous_tail = 0.0

            def _drain_in_order() -> None:
                nonlocal next_expected_index, previous_tail
                while next_expected_index in received_chunks:
                    res = received_chunks.pop(next_expected_index)
                    durations_res[res.chunk_index] = res.duration
                    if paced:
                        from audiobook_factory.narration_edges import file_padding, remaining_gap

                        leading, trailing = file_padding(res.audio)
                        if accumulated_pauses:
                            # Finalize the preceding gap only once both edges are known.
                            gap = remaining_gap(accumulated_pauses[-1], previous_tail, leading)
                            accumulated_pauses[-1] = pauses[res.chunk_index - 1] = gap
                        previous_tail = trailing
                        if not studio and len(accumulated_audio_paths) >= _PARTIAL_FLUSH_CHUNK_COUNT:
                            _flush_partial()
                    accumulated_audio_paths.append(res.audio)
                    accumulated_pauses.append(pauses[res.chunk_index])
                    if not paced and not studio and len(accumulated_audio_paths) >= _PARTIAL_FLUSH_CHUNK_COUNT:
                        _flush_partial()
                    next_expected_index += 1

            try:
                _drain_in_order()

                while stage_b_active_count > 0:
                    if cancel_token.is_cancelled:
                        break
                    try:
                        item = master_queue.get(timeout=0.5)
                    except queue.Empty:
                        continue

                    if item is None:
                        stage_b_active_count -= 1
                        continue
                    received_chunks[item.chunk_index] = item
                    _drain_in_order()

                if not cancel_token.is_cancelled:
                    # Workers may have exited between our last get() and their sentinel.
                    while True:
                        try:
                            item = master_queue.get_nowait()
                        except queue.Empty:
                            break
                        if item is not None:
                            received_chunks[item.chunk_index] = item
                    _drain_in_order()

                    if next_expected_index < total_chunks:
                        cause = f": {worker_errors[-1]}" if worker_errors else ""
                        raise RuntimeError(
                            f"Stage B failure — only {next_expected_index} of {total_chunks} "
                            f"chunks were synthesized for chapter {chapter_index}{cause}"
                        )

                    if accumulated_audio_paths:
                        _flush_partial()

                # Await all async partial WAV writes before final mastering pass
                for f in pending_flushes:
                    try:
                        joined = f.result(timeout=None if studio else 60.0)
                        if studio:
                            durations_res[:] = joined  # shortened silences change chunk lengths
                    except Exception as exc:
                        raise RuntimeError(f"Async partial WAV write failed: {exc}") from exc

                if partial_files and not cancel_token.is_cancelled:
                    normalized = _master_final(partial_files, out_wav_path, config)
                    if master_info is not None:
                        master_info["normalized"] = normalized
                        if paced:
                            master_info["timeline"] = list(zip(owners, all_chunks, pauses))

                    if not os.path.exists(out_wav_path) or os.path.getsize(out_wav_path) < 100:
                        raise RuntimeError(f"Mastered chapter audio file was not created or empty at {out_wav_path}")

            except Exception as exc:
                stage_c_exception = exc
            finally:
                _cleanup_chunk_files(partial_files)

        thread_c = threading.Thread(target=_stage_c_worker, name=f"StageC-Ch{chapter_index}", daemon=False)

        # ── Start Threads ─────────────────────────────────────────────────────
        for t in stage_b_threads:
            t.start()
        thread_c.start()

        # ── Join Threads in Strict Order ─────────────────────────
        for t in stage_b_threads:
            t.join()
        thread_c.join()

        if stage_c_exception is None and not cancel_token.is_cancelled and os.path.exists(out_wav_path) and os.path.getsize(out_wav_path) > 0:
            if pending_count and len(active_devices) > 1:
                # Chunks, batches and busy time per device: equal busy times
                # mean the devices really worked side by side.
                log_callback(
                    f"  [Ch{chapter_index}] Device share: "
                    + ", ".join(
                        f"{dev} {count} chunk(s) in {work_share.batches.get(dev, 0)} batch(es) "
                        f"over {work_share.busy_seconds.get(dev, 0.0):.0f}s"
                        for dev, count in device_stats.items()
                    )
                )
            if worker_errors:
                log_callback(
                    f"  [Ch{chapter_index}] ⚠ {len(worker_errors)} device worker(s) failed "
                    f"({worker_errors[-1]}); the remaining device(s) finished the chapter."
                )

    finally:
        # Always release providers after all threads are joined
        for device, provider in device_providers.items():
            pool.release(provider)

        if torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()

    if cancel_token.is_cancelled:
        raise CancelledError("Chapter pipeline cancelled.")

    if stage_c_exception is not None:
        raise stage_c_exception

    return durations_res
