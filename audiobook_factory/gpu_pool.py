"""
audiobook_factory/gpu_pool.py
==============================
Generic, provider-agnostic GPU device pool and manager.

This module is the single source of truth for GPU detection, VRAM filtering,
and multi-device worker dispatch. It contains ZERO dependencies on any specific
TTS provider.
"""
from __future__ import annotations

from concurrent.futures import Future
from contextlib import contextmanager
import logging
import queue
import threading
import time
from collections.abc import Hashable
from typing import Any, Callable, Generator, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from audiobook_factory.tts_providers.base_tts_provider import BaseTTSProvider

logger = logging.getLogger(__name__)

__all__ = ["GPUDetector", "ProviderPool", "GPUPoolManager"]

_DEFAULT_MIN_VRAM_GB: float = 5.0
_ACQUIRE_POLL_TIMEOUT_SEC: float = 0.5
_AFFINITY_PREFER_TIMEOUT_SEC: float = 0.1
_WAIT_LOG_INTERVAL_SEC: float = 60.0
_BYTES_PER_GB: float = 1024.0 * 1024.0 * 1024.0
_DEFAULT_CHUNK_CHARS: int = 399
_VRAM_PER_CHUNK_GB: float = 0.5
_MIN_BATCH_SIZE: int = 4
_MAX_BATCH_SIZE: int = 32


class GPUDetector:
    """Utility class for querying CUDA devices and memory availability.

    Thread-safe static helper with no instance state.
    """

    @staticmethod
    def detect_devices() -> list[str]:
        """Detect available CUDA devices or fall back to CPU.

        Returns:
            List of device strings, e.g. ["cuda:0", "cuda:1"] or ["cpu"].
        """
        try:
            if not torch.cuda.is_available():
                return ["cpu"]
            count = torch.cuda.device_count()
            if count <= 0:
                return ["cpu"]
            return [f"cuda:{i}" for i in range(count)]
        except Exception as exc:
            logger.warning("CUDA device detection failed: %s. Falling back to CPU.", exc)
            return ["cpu"]

    @staticmethod
    def get_device_info(device: str) -> dict[str, Any]:
        """Retrieve details (name, free VRAM, total VRAM) for a device.

        Args:
            device: Device string such as "cuda:0" or "cpu".

        Returns:
            Dictionary containing device details.
        """
        if not device.startswith("cuda"):
            return {
                "device": device,
                "name": "cpu",
                "free_vram_gb": 0.0,
                "total_vram_gb": 0.0,
            }

        try:
            idx = int(device.split(":")[1]) if ":" in device else 0
            name = torch.cuda.get_device_name(idx)
            free_b, total_b = torch.cuda.mem_get_info(idx)
            return {
                "device": device,
                "name": name,
                "free_vram_gb": round(free_b / _BYTES_PER_GB, 2),
                "total_vram_gb": round(total_b / _BYTES_PER_GB, 2),
            }
        except Exception as exc:
            logger.warning("Failed to query device info for %s: %s", device, exc)
            return {
                "device": device,
                "name": "unknown",
                "free_vram_gb": 0.0,
                "total_vram_gb": 0.0,
            }

    @staticmethod
    def filter_by_min_vram(devices: list[str], min_gb: float) -> list[str]:
        """Filter a list of CUDA devices to those with sufficient free VRAM.

        Args:
            devices: List of device strings.
            min_gb: Minimum required free VRAM in gigabytes.

        Returns:
            Filtered list of device strings. Guarantees at least one device is returned.
        """
        valid_devices: list[str] = []
        for dev in devices:
            if not dev.startswith("cuda"):
                valid_devices.append(dev)
                continue

            info = GPUDetector.get_device_info(dev)
            if info["free_vram_gb"] >= min_gb:
                valid_devices.append(dev)
            else:
                logger.warning(
                    "Device %s has %.2f GB free VRAM (< required %.2f GB); skipping.",
                    dev,
                    info["free_vram_gb"],
                    min_gb,
                )

        if not valid_devices:
            logger.warning(
                "No devices met the %.2f GB free VRAM threshold. Falling back to initial device list.",
                min_gb,
            )
            return list(devices)

        return valid_devices

    @staticmethod
    def suggest_batch_size(
        device: str,
        base_chunk_chars: int = _DEFAULT_CHUNK_CHARS,
        vram_headroom_gb: float = 2.0,
    ) -> int:
        """Suggests a TTS batch size based on available VRAM for the device.

        Uses an empirical estimate of activation memory per chunk. Clamped
        between _MIN_BATCH_SIZE and _MAX_BATCH_SIZE.

        Args:
            device: CUDA device string (e.g. "cuda:0") or "cpu".
            base_chunk_chars: Character count per TTS chunk (default: 399).
            vram_headroom_gb: Headroom in GB to keep free (default: 2.0).

        Returns:
            Integer batch size suggestion for this device.
        """
        if device == "cpu":
            return _MIN_BATCH_SIZE
        info = GPUDetector.get_device_info(device)
        # mem_get_info() reports memory PyTorch has reserved but is not using
        # as "used". It is reusable by the next batch, so count it as free;
        # otherwise every batch after the first is sized as if VRAM were full.
        reclaimable_gb = 0.0
        try:
            idx = int(device.split(":")[1]) if ":" in device else 0
            reclaimable_gb = max(
                0, torch.cuda.memory_reserved(idx) - torch.cuda.memory_allocated(idx)
            ) / _BYTES_PER_GB
        except Exception as exc:
            logger.debug("Could not read allocator stats for %s: %s", device, exc)
        free_gb = max(0.0, info["free_vram_gb"] + reclaimable_gb - vram_headroom_gb)
        chars_scaling = base_chunk_chars / _DEFAULT_CHUNK_CHARS if _DEFAULT_CHUNK_CHARS > 0 else 1.0
        denom = _VRAM_PER_CHUNK_GB * chars_scaling
        estimated_batches = int(free_gb / denom) if denom > 0 else _MIN_BATCH_SIZE
        return max(_MIN_BATCH_SIZE, min(_MAX_BATCH_SIZE, estimated_batches))

    @staticmethod
    def log_summary() -> None:
        """Log a formatted summary of all detected compute devices."""
        devices = GPUDetector.detect_devices()
        if devices == ["cpu"]:
            logger.info("[GPU] No CUDA device found — running on CPU")
            return

        for dev in devices:
            info = GPUDetector.get_device_info(dev)
            logger.info(
                "[GPU] %s — %s — %.1f GB free / %.1f GB total",
                info["device"],
                info["name"],
                info["free_vram_gb"],
                info["total_vram_gb"],
            )


from asyncio import CancelledError

def _check_cancellation(cancel_token: Any | None) -> None:
    """Helper to evaluate cancellation and raise CancelledError if set.

    Args:
        cancel_token: Optional cancellation token object.

    Raises:
        CancelledError: If cancellation is requested.
    """
    if cancel_token is None:
        return
    is_canc = False
    if hasattr(cancel_token, "is_cancelled"):
        val = getattr(cancel_token, "is_cancelled")
        is_canc = val() if callable(val) else bool(val)
    elif hasattr(cancel_token, "cancelled"):
        val = getattr(cancel_token, "cancelled")
        is_canc = val() if callable(val) else bool(val)
    if is_canc:
        raise CancelledError("Acquisition cancelled by CancelToken")



class ProviderPool:
    """Generic thread-safe pool for managing TTS provider instances across devices.

    Thread-safe. Uses queue.Queue for provider dispatch.
    """

    def __init__(
        self,
        provider_factory: Callable[[str], BaseTTSProvider],
        devices: list[str],
        provider_name: str,
    ) -> None:
        """Initialize the pool by instantiating one provider per device.

        Args:
            provider_factory: Callable creating a BaseTTSProvider for a device string.
            devices: List of device target strings (e.g. ["cuda:0", "cuda:1"]).
            provider_name: Display/logging name for the provider type (e.g. "qwen").
        """
        self._provider_factory = provider_factory
        self._devices = list(devices)
        self._provider_name = provider_name
        self._device_queues: dict[str, queue.Queue[BaseTTSProvider]] = {
            dev: queue.Queue(maxsize=1) for dev in self._devices
        }
        self._device_map: dict[str, BaseTTSProvider] = {}
        # Every take and release happens under this, so a multi-GPU take is atomic.
        self._available = threading.Condition()
        # Runs using this pool (begin_job/end_job): it must not be evicted
        # between their chapters, when no provider happens to be checked out.
        self._jobs: int = 0
        # Set by GPUPoolManager.get_pool: what the loaded model was built from.
        self.load_key: Hashable | None = None
        self._closed: bool = False

        logger.info(
            "Initializing ProviderPool[%s] with %d device(s): %s",
            self._provider_name,
            len(self._devices),
            ", ".join(self._devices),
        )

        for dev in self._devices:
            provider_instance = self._provider_factory(dev)
            self._device_queues[dev].put(provider_instance)
            self._device_map[dev] = provider_instance

    @property
    def device_count(self) -> int:
        """Number of active device provider instances in this pool."""
        return len(self._devices)

    @property
    def devices(self) -> list[str]:
        """List of device strings managed by this pool."""
        return list(self._devices)

    @property
    def provider_name(self) -> str:
        """Provider identifier string."""
        return self._provider_name

    def is_healthy(self) -> bool:
        """Check if the pool contains ready provider instances.

        Returns:
            True if the pool has initialized device instances, False otherwise.
        """
        return self.device_count > 0

    @property
    def is_idle(self) -> bool:
        """Whether every provider in this pool is currently checked back in.

        A pool is only safe to evict/cleanup when no caller currently holds
        a provider out via acquire()/acquire_context() — otherwise cleaning
        up the underlying model out from under an in-flight synthesize()
        call would crash that call mid-chapter.

        Returns:
            True if no device's provider is currently acquired.
        """
        if self._jobs:
            return False
        if not self._devices:
            return True
        return all(
            dev_queue.full() for dev_queue in self._device_queues.values()
        )

    def begin_job(self) -> None:
        """Marks a run as using this pool until :meth:`end_job`."""
        with self._available:
            self._jobs += 1

    def end_job(self) -> None:
        """Ends a run started with :meth:`begin_job`."""
        with self._available:
            self._jobs = max(0, self._jobs - 1)
            self._available.notify_all()

    def _check_open(self) -> None:
        """Raises if the pool was cleaned up (the caller holds ``_available``)."""
        if self._closed or not self._device_queues:
            raise RuntimeError(
                f"The {self._provider_name} GPU pool was released (another TTS engine was loaded); run again."
            )

    def cleanup(self) -> None:
        """Releases every provider's GPU/model resources and empties the pool.

        Calls `.cleanup()` on each device's provider instance (freeing model
        weights and CUDA memory), then clears the internal queues and device
        map. Safe to call even if some providers are still checked out,
        though callers should prefer waiting for `is_idle` first so an
        in-flight synthesis isn't disrupted.
        """
        with self._available:
            # Waiters stop instead of polling queues that will never refill.
            self._closed = True
            self._available.notify_all()
        for device, provider_instance in list(self._device_map.items()):
            try:
                provider_instance.cleanup()
                logger.info("[gpu_pool] Cleaned up provider on %s (pool=%s)", device, self._provider_name)
            except Exception as exc:
                logger.warning(
                    "[gpu_pool] Error cleaning up provider on %s (pool=%s): %s",
                    device, self._provider_name, exc,
                )
        # Drain any queued instances (mirrors device_map, but empty the
        # queues too so a stale acquire() can't hand out a torn-down provider).
        for dev_queue in self._device_queues.values():
            while True:
                try:
                    dev_queue.get_nowait()
                except queue.Empty:
                    break
        self._device_map.clear()
        self._device_queues.clear()
        self._devices = []
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def get_provider_for_device(self, device: str) -> BaseTTSProvider | None:
        """Returns the provider instance bound to a specific device, without acquiring.

        Deprecated: As of Phase 3, direct device_map access is used. This method is
        retained for backward compatibility.

        Args:
            device: CUDA device string e.g. "cuda:0".

        Returns:
            The provider instance for that device, or None if not found.
        """
        return self._device_map.get(device)

    def preferred_device_for_index(self, chapter_index: int) -> str:
        """Returns the preferred device for a chapter index.

        Deprecated: As of Phase 3, chunk dispatch uses static pre-assignment
        in chapter_pipeline.py. This method is retained for backward compatibility.
        Use pool.devices[chapter_index % pool.device_count] directly.
        """
        if not self._devices:
            return "cpu"
        return self._devices[chapter_index % len(self._devices)]

    def _device_of(self, provider: BaseTTSProvider) -> str | None:
        """The pool device *provider* was created for."""
        for device, instance in self._device_map.items():
            if instance is provider:
                return device
        return None

    def _wait_turn(self, started: float, next_log: float, what: str) -> float:
        """Waits for a release (caller holds ``_available``); logs long waits.

        Returns the time of the next log line.
        """
        self._available.wait(timeout=_ACQUIRE_POLL_TIMEOUT_SEC)
        now = time.monotonic()
        if now < next_log:
            return next_log
        logger.info("[gpu_pool] Waiting %.0fs for %s (pool=%s), in use by another job.",
                    now - started, what, self._provider_name)
        return now + _WAIT_LOG_INTERVAL_SEC

    def acquire(
        self,
        cancel_token: Any | None = None,
        preferred_device: str | None = None,
    ) -> BaseTTSProvider:
        """Acquire one available TTS provider, preferring *preferred_device*.

        The preferred device is waited for briefly; after that any free
        device is taken. ``device_of_provider`` tells which one it was.

        Args:
            cancel_token: Optional cancellation token.
            preferred_device: Target device string (e.g. "cuda:0") to prefer.

        Returns:
            An available BaseTTSProvider instance.

        Raises:
            CancelledError: If cancellation is requested.
        """
        started = time.monotonic()
        next_log = started + _WAIT_LOG_INTERVAL_SEC
        with self._available:
            while True:
                _check_cancellation(cancel_token)
                self._check_open()
                preferred = self._device_queues.get(preferred_device) if preferred_device else None
                if preferred is not None and not preferred.empty():
                    return preferred.get_nowait()
                if preferred is None or time.monotonic() - started >= _AFFINITY_PREFER_TIMEOUT_SEC:
                    for dev_queue in self._device_queues.values():
                        if not dev_queue.empty():
                            return dev_queue.get_nowait()
                next_log = self._wait_turn(started, next_log, "a free GPU")

    def acquire_devices(
        self,
        devices: list[str],
        cancel_token: Any | None = None,
    ) -> dict[str, BaseTTSProvider]:
        """Acquire the providers of every device in *devices* in one step.

        Waits until all of them are free and takes them together. Taking
        GPUs one at a time would let two jobs each hold one and wait forever
        for the other's.

        Args:
            devices: Pool devices wanted, e.g. ``["cuda:0", "cuda:1"]``.
            cancel_token: Optional cancellation token.

        Returns:
            Provider per device, in the order of *devices*.

        Raises:
            ValueError: If a device is not in this pool.
            CancelledError: If cancellation is requested.
        """
        unknown = [device for device in devices if device not in self._device_queues]
        if unknown:
            raise ValueError(f"Device(s) {unknown} are not in pool {self._provider_name}: {self._devices}")
        started = time.monotonic()
        next_log = started + _WAIT_LOG_INTERVAL_SEC
        with self._available:
            while True:
                _check_cancellation(cancel_token)
                self._check_open()
                if all(not self._device_queues[device].empty() for device in devices):
                    return {device: self._device_queues[device].get_nowait() for device in devices}
                next_log = self._wait_turn(started, next_log, ", ".join(devices))

    def device_of_provider(self, provider: BaseTTSProvider) -> str:
        """The device *provider* runs on, as named by this pool."""
        return self._device_of(provider) or str(getattr(provider, "device", "") or "cpu")

    def release(self, provider: BaseTTSProvider) -> None:
        """Return a TTS provider instance to its device queue.

        Args:
            provider: The BaseTTSProvider instance to return.
        """
        dev = self._device_of(provider) or getattr(provider, "device", None)
        with self._available:
            target = self._device_queues.get(dev) if dev else None
            try:
                if target is not None:
                    target.put_nowait(provider)
                else:
                    next(q for q in self._device_queues.values() if not q.full()).put_nowait(provider)
            except (queue.Full, StopIteration):
                logger.warning("[gpu_pool] Provider for %s released twice or after cleanup; ignored.", dev)
            self._available.notify_all()

    @contextmanager
    def acquire_context(
        self,
        cancel_token: Any | None = None,
        preferred_device: str | None = None,
    ) -> Generator[BaseTTSProvider, None, None]:
        """Context manager to safely acquire and automatically release a provider."""
        provider = self.acquire(cancel_token=cancel_token, preferred_device=preferred_device)
        try:
            yield provider
        finally:
            self.release(provider)


def _warmup_provider(provider: BaseTTSProvider) -> None:
    """Forces model initialization on the provider's device.

    Called once per provider after pool construction. Ensures
    provider is ready before any synthesis request arrives,
    eliminating lazy-initialization race conditions in concurrent
    multi-chapter synthesis.

    Args:
        provider: Provider instance to warm up.
    """
    try:
        provider.ensure_ready()
        logger.info("Provider on %s warmed up successfully.", provider.device)
    except Exception as exc:
        logger.error(
            "Provider warmup failed on %s (%s: %s). "
            "This device will be excluded from the pool.",
            provider.device,
            type(exc).__name__,
            exc,
        )
        raise


class GPUPoolManager:
    """Singleton manager maintaining active provider pools by name.

    Thread-safe. Access via GPUPoolManager.instance().
    """

    _instance: GPUPoolManager | None = None
    _lock: threading.Lock = threading.Lock()

    def __init__(self) -> None:
        """Private initializer. Use GPUPoolManager.instance() instead."""
        self._pools: dict[str, ProviderPool] = {}
        # Pools being built. The lock is not held during a load (minutes for a
        # big model), so all_pools() and other providers never wait on one.
        self._loading: dict[str, Future[ProviderPool]] = {}
        # Bumped by shutdown(): a load that started before it is discarded.
        self._generation: int = 0
        self._manager_lock = threading.Lock()

    @classmethod
    def instance(cls) -> GPUPoolManager:
        """Retrieve the global GPUPoolManager singleton instance.

        Returns:
            The GPUPoolManager singleton.
        """
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def get_pool(
        self,
        provider_name: str,
        provider_factory: Callable[[str], BaseTTSProvider],
        min_vram_gb: float = _DEFAULT_MIN_VRAM_GB,
        gpu_count_override: int = 0,
        keep_other_providers: bool = False,
        begin_job: bool = False,
        load_key: Hashable | None = None,
        cpu_only: bool = False,
    ) -> ProviderPool:
        """Retrieve or construct the ProviderPool for a given provider name.

        Each provider pool keeps a full model resident on every device it
        manages. By default, requesting a *different* provider than what is
        currently loaded evicts the other loaded provider pool(s) first, so
        two TTS engines' weights are never resident on the same GPU(s) at
        once — this is what previously caused CUDA OOMs / failures when
        switching TTS engines (e.g. Qwen → IndexTTS) within one process,
        since old pools were created but never freed. Pass
        `keep_other_providers=True` to opt out (only safe if you know the
        combined VRAM footprint of all providers fits).

        Args:
            provider_name: Unique provider string identifier (e.g. "qwen").
            provider_factory: Callable constructing a provider instance for a device.
            min_vram_gb: Minimum free VRAM threshold in GB for CUDA devices.
            gpu_count_override: Optional cap on the number of GPUs to allocate (0 = auto).
            keep_other_providers: If True, don't evict other providers' pools
                when loading a new one. Default False (evict to avoid OOM).
            begin_job: If True, call :meth:`ProviderPool.begin_job` on the
                pool under the manager lock, so another provider cannot evict
                it before the run starts. The caller must call ``end_job()``.
            load_key: What the loaded model depends on besides the name (model,
                quantization, dtype, GPU count). A loaded pool is reused only
                when its key equals this one (``None`` accepts any pool); a
                different key rebuilds the pool after freeing the old one, or
                raises while that pool is busy.
            cpu_only: Build the pool on the CPU even when GPUs are visible
                (``device="cpu"``); put it in *load_key* too, so a GPU pool is not reused.

        A load runs without the manager lock. The provider is reserved first,
        so concurrent callers for it wait for that one load (and get its
        error if it fails), and other providers count it as busy.

        Returns:
            The active ProviderPool instance for the specified provider.

        Raises:
            RuntimeError: If switching providers is requested while another
                provider's pool is loading, in a run, or mid-synthesis (a
                provider currently checked out via acquire()), since evicting
                it then would crash that in-flight generation.
        """
        while True:
            with self._manager_lock:
                pool = self._pools.get(provider_name)
                held = getattr(pool, "load_key", None)
                # A pool installed without a key (tests, hand-built pools) is accepted and adopts the key.
                stale = pool is not None and load_key is not None and held is not None and held != load_key
                if pool is not None and not stale:
                    if held is None and load_key is not None:
                        pool.load_key = load_key
                    if begin_job:
                        pool.begin_job()
                    return pool
                pending = self._loading.get(provider_name)
                if pending is None:
                    evicted: list[ProviderPool] = []
                    if not keep_other_providers:
                        busy = self._busy_locked()
                        if busy:
                            raise RuntimeError(
                                f"Cannot switch TTS provider to '{provider_name}': "
                                f"provider(s) {', '.join(busy)} are still loading or mid-synthesis. "
                                "Wait for the current generation to finish before switching engines."
                            )
                        for name in list(self._pools.keys()):
                            logger.info(
                                "[gpu_pool] Switching TTS provider %s -> %s: evicting previous pool to free VRAM.",
                                name, provider_name,
                            )
                            evicted.append(self._pools.pop(name))
                    elif stale:
                        if not pool.is_idle:
                            raise RuntimeError(
                                f"Cannot reload TTS provider '{provider_name}' with new settings: "
                                "it is still in a run or mid-synthesis."
                            )
                        logger.info("[gpu_pool] %s settings changed: reloading the model.", provider_name)
                        evicted.append(self._pools.pop(provider_name))
                    pending = Future()
                    self._loading[provider_name] = pending
                    generation = self._generation
                    break
            # Another thread is loading this provider: wait for it, then look again.
            pending.result()

        try:
            for old_pool in evicted:
                old_pool.cleanup()
            pool = self._build_pool(provider_name, provider_factory, min_vram_gb, gpu_count_override, cpu_only)
            pool.load_key = load_key
        except BaseException as exc:
            with self._manager_lock:
                del self._loading[provider_name]
            pending.set_exception(exc)
            raise
        with self._manager_lock:
            del self._loading[provider_name]
            shut_down = generation != self._generation
            if not shut_down:
                self._pools[provider_name] = pool
                if begin_job:
                    pool.begin_job()
        if shut_down:
            # Publishing now would leave the model on the GPUs with no owner.
            error = RuntimeError(f"The GPU pools were shut down while '{provider_name}' was loading.")
            pending.set_exception(error)
            pool.cleanup()
            raise error
        pending.set_result(pool)
        return pool

    def _busy_locked(self) -> list[str]:
        """Providers loading or with a run or checked-out model (lock held)."""
        return list(self._loading) + [
            name for name, pool in self._pools.items() if not pool.is_idle
        ]

    def busy_providers(self) -> list[str]:
        """Names of providers that hold the GPUs: loading, in a run, or synthesizing.

        Never waits for a load.
        """
        with self._manager_lock:
            return self._busy_locked()

    def _build_pool(
        self,
        provider_name: str,
        provider_factory: Callable[[str], BaseTTSProvider],
        min_vram_gb: float,
        gpu_count_override: int,
        cpu_only: bool = False,
    ) -> ProviderPool:
        """Creates and warms up a pool (slow; called without the manager lock)."""
        detected_devices = ["cpu"] if cpu_only else GPUDetector.detect_devices()
        if gpu_count_override > 0 and detected_devices != ["cpu"]:
            detected_devices = detected_devices[:gpu_count_override]

        filtered_devices = GPUDetector.filter_by_min_vram(
            detected_devices, min_vram_gb
        )
        if not cpu_only:   # the summary reads free VRAM, which opens a CUDA context on every GPU
            GPUDetector.log_summary()

        pool = ProviderPool(
            provider_factory=provider_factory,
            devices=filtered_devices,
            provider_name=provider_name,
        )

        # Sequential warmup — one device at a time.
        # Parallel warmup exhausts CPU RAM on Kaggle T4 x2 because
        # accelerate uses CPU as a staging buffer during meta → GPU
        # weight transfer. Two simultaneous loads require ~14 GB of
        # staging RAM; Kaggle provides only 13 GB total CPU RAM.
        # Sequential loading adds ~30s but is reliable.

        failed_devices: list[str] = []
        last_error: BaseException | None = None

        for device, provider in pool._device_map.items():
            try:
                logger.info(
                    "[gpu_pool] Warming up provider on %s "
                    "(sequential — one device at a time)...",
                    device,
                )
                _warmup_provider(provider)
                logger.info(
                    "[gpu_pool] Provider on %s ready.", device
                )
            except (torch.cuda.OutOfMemoryError, RuntimeError, Exception) as exc:
                logger.error(
                    "[gpu_pool] Warmup failed on %s (%s: %s). "
                    "This device will be excluded from the pool.",
                    device,
                    type(exc).__name__,
                    exc,
                )
                failed_devices.append(device)
                last_error = exc

        if failed_devices:
            logger.warning(
                "Warmup failed for %d device(s): %s. Removing from pool.",
                len(failed_devices),
                ", ".join(failed_devices),
            )
            for device in failed_devices:
                pool._device_queues.pop(device, None)
                pool._device_map.pop(device, None)
            pool._devices = [d for d in pool._devices if d not in failed_devices]

            if not pool._devices:
                details = ", ".join(failed_devices)
                # Carry the real cause: "all warmups failed" alone sends
                # the user hunting through the log for a missing package
                # or an out-of-memory error.
                raise RuntimeError(
                    f"All provider warmups failed ({details}). Cannot synthesize audio. "
                    f"Last error — {type(last_error).__name__}: {last_error}"
                ) from last_error

            logger.info(
                "Continuing with %d of %d devices: %s",
                len(pool._devices),
                len(pool._devices) + len(failed_devices),
                ", ".join(pool._devices),
            )

        return pool

    def all_pools(self) -> dict[str, ProviderPool]:
        """Return a snapshot dictionary of all currently active provider pools.

        Pools still loading are left out; this never waits for a load.

        Returns:
            Dictionary mapping provider names to ProviderPool objects.
        """
        with self._manager_lock:
            return dict(self._pools)

    def evict(self, provider_name: str) -> bool:
        """Explicitly tear down and free the pool for one provider, if loaded.

        Args:
            provider_name: The provider pool to remove.

        Returns:
            True if a pool was found and evicted, False if none was loaded.

        Raises:
            RuntimeError: If the pool is currently loading or mid-synthesis
                (a provider checked out via acquire()).
        """
        with self._manager_lock:
            if provider_name in self._loading:
                raise RuntimeError(
                    f"Cannot evict TTS provider '{provider_name}': still loading."
                )
            pool = self._pools.get(provider_name)
            if pool is None:
                return False
            if not pool.is_idle:
                raise RuntimeError(
                    f"Cannot evict TTS provider '{provider_name}': still mid-synthesis."
                )
            self._pools.pop(provider_name).cleanup()
            return True

    def shutdown(self) -> None:
        """Clean up and clear all active provider pools, freeing GPU memory.

        A load still in progress is cleaned up when it finishes instead of
        being published.
        """
        with self._manager_lock:
            self._generation += 1
            for name, pool in self._pools.items():
                logger.info("Shutting down ProviderPool[%s]", name)
                try:
                    pool.cleanup()
                except Exception as exc:
                    logger.warning("Error during ProviderPool[%s] cleanup: %s", name, exc)
            self._pools.clear()
