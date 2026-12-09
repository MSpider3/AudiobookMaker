"""
test_review_batch_gpu_pool.py
=============================
GPUPoolManager loads a model without holding its lock, and an engine switch
cannot evict a pool that is loading or that a run has reserved.

Before this fix get_pool() held the manager lock for the whole model load
(minutes for a big model). all_pools() takes the same lock and the API called
it on the event loop, so the health check froze; the Gradio UI then ran the
book in-process and loaded a second copy of the model. A pool also became
visible only after warmup and the run's begin_job() came after get_pool(), so
two jobs for different engines could evict each other's pool.

CPU only: providers are fakes whose load blocks on an Event. Every wait has a
timeout, so a deadlock fails the test instead of hanging it.
"""

from __future__ import annotations

import asyncio
import os
import sys
import threading
import time
from typing import Any, Callable

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from audiobook_factory.gpu_pool import GPUDetector, GPUPoolManager
from audiobook_factory.pipeline import AudiobookConfig
from tests.fixtures.mock_provider import MockTTSProvider

_GATE_TIMEOUT_SEC: float = 10.0
_PROMPT_SEC: float = 2.0
_SETTLE_SEC: float = 0.2


class _GatedLoad:
    """A provider factory whose model load blocks until :meth:`open`."""

    def __init__(self, error: Exception | None = None) -> None:
        self.gate = threading.Event()
        self.entered = threading.Event()
        self.created: list[str] = []
        self.providers: list[MockTTSProvider] = []
        self.error = error

    def factory(self, device: str) -> MockTTSProvider:
        self.created.append(device)
        provider = _GatedProvider(AudiobookConfig(), device, self)
        self.providers.append(provider)
        return provider

    def open(self) -> None:
        self.gate.set()


class _GatedProvider(MockTTSProvider):

    def __init__(self, config: AudiobookConfig, device: str, load: _GatedLoad) -> None:
        super().__init__(config, device=device)
        self._load = load

    def ensure_ready(self) -> None:
        self._load.entered.set()
        if not self._load.gate.wait(timeout=_GATE_TIMEOUT_SEC):
            raise RuntimeError("test gate never opened")
        if self._load.error is not None:
            raise self._load.error
        super().ensure_ready()


def _in_thread(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple[threading.Thread, dict]:
    out: dict = {}

    def _run() -> None:
        try:
            out["value"] = fn(*args, **kwargs)
        except BaseException as exc:  # handed to the test thread
            out["error"] = exc

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    return thread, out


def _promptly(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Runs *fn* in a thread; fails the test if it blocks."""
    thread, out = _in_thread(fn, *args, **kwargs)
    thread.join(_PROMPT_SEC)
    assert not thread.is_alive(), f"{getattr(fn, '__name__', fn)} blocked while a model was loading"
    if "error" in out:
        raise out["error"]
    return out["value"]


@pytest.fixture
def manager(monkeypatch):
    """A fresh manager on one CPU device (Kaggle has two GPUs)."""
    monkeypatch.setattr(GPUDetector, "detect_devices", staticmethod(lambda: ["cpu"]))
    GPUPoolManager._instance = None
    loads: list[_GatedLoad] = []
    mgr = GPUPoolManager.instance()
    mgr.test_loads = loads
    yield mgr
    for load in loads:
        load.open()
    try:
        mgr.shutdown()
    except Exception:
        pass
    GPUPoolManager._instance = None


def _gated(mgr: GPUPoolManager, error: Exception | None = None) -> _GatedLoad:
    load = _GatedLoad(error)
    mgr.test_loads.append(load)
    return load


def _start_load(mgr: GPUPoolManager, name: str, load: _GatedLoad, **kwargs: Any) -> tuple[threading.Thread, dict]:
    thread, out = _in_thread(mgr.get_pool, name, load.factory, min_vram_gb=0.0, **kwargs)
    assert load.entered.wait(_GATE_TIMEOUT_SEC), "the load never started"
    return thread, out


def _finish(thread: threading.Thread, out: dict) -> Any:
    thread.join(_GATE_TIMEOUT_SEC)
    assert not thread.is_alive(), "get_pool never returned"
    if "error" in out:
        raise out["error"]
    return out["value"]


class TestLoadWithoutTheLock:

    def test_all_pools_answers_while_a_load_blocks(self, manager):
        load = _gated(manager)
        thread, out = _start_load(manager, "engine-a", load)

        assert _promptly(manager.all_pools) == {}, "a pool still loading must not be listed"
        assert _promptly(manager.busy_providers) == ["engine-a"]

        load.open()
        pool = _finish(thread, out)
        assert manager.all_pools() == {"engine-a": pool}
        assert manager.busy_providers() == []

    def test_concurrent_callers_for_one_provider_load_it_once(self, manager):
        load = _gated(manager)
        first = _start_load(manager, "engine-a", load, begin_job=True)
        others = [
            _in_thread(manager.get_pool, "engine-a", load.factory, min_vram_gb=0.0, begin_job=True)
            for _ in range(2)
        ]
        time.sleep(_SETTLE_SEC)
        assert load.created == ["cpu"], "a second caller started its own load"

        load.open()
        pools = [_finish(*first)] + [_finish(*other) for other in others]
        assert all(p is pools[0] for p in pools)
        assert load.created == ["cpu"]

        # Each of the three callers holds a run on the pool.
        pool = pools[0]
        pool.end_job()
        pool.end_job()
        assert not pool.is_idle
        pool.end_job()
        assert pool.is_idle

    def test_failed_load_reaches_waiters_and_the_next_call_retries(self, manager):
        load = _gated(manager, error=RuntimeError("boom: weights missing"))
        first = _start_load(manager, "engine-a", load)
        waiter = _in_thread(manager.get_pool, "engine-a", load.factory, min_vram_gb=0.0)
        time.sleep(_SETTLE_SEC)

        load.open()
        for thread, out in (first, waiter):
            with pytest.raises(RuntimeError, match="boom"):
                _finish(thread, out)
        assert load.created == ["cpu"], "the waiter must get the error, not load again"
        assert manager.all_pools() == {}
        assert manager.busy_providers() == [], "a failed load must not stay reserved"

        retry = _gated(manager)
        retry.open()
        pool = _promptly(manager.get_pool, "engine-a", retry.factory, min_vram_gb=0.0)
        assert manager.all_pools() == {"engine-a": pool}


    def test_shutdown_during_a_load_frees_the_model_instead_of_publishing_it(self, manager):
        load = _gated(manager)
        thread, out = _start_load(manager, "engine-a", load)
        with pytest.raises(RuntimeError, match="still loading"):
            _promptly(manager.evict, "engine-a")

        _promptly(manager.shutdown)
        load.open()
        with pytest.raises(RuntimeError, match="shut down"):
            _finish(thread, out)
        assert manager.all_pools() == {}
        assert manager.busy_providers() == []
        assert [p.is_ready for p in load.providers] == [False], "the late model was not cleaned up"


class TestEngineSwitch:

    def test_other_engine_cannot_load_while_one_is_loading(self, manager):
        from audiobook_factory import pipeline as pipeline_mod

        load_a = _gated(manager)
        thread, out = _start_load(manager, "engine-a", load_a)
        load_b = _gated(manager)
        load_b.open()

        with pytest.raises(RuntimeError, match="mid-synthesis"):
            _promptly(manager.get_pool, "engine-b", load_b.factory, min_vram_gb=0.0)
        assert load_b.created == [], "engine-b must not load next to engine-a"
        with pytest.raises(RuntimeError, match="being generated"):
            _promptly(pipeline_mod._pool_for_preview, "engine-b")

        load_a.open()
        pool_a = _finish(thread, out)
        assert pool_a.get_provider_for_device("cpu").is_ready is True

    def test_a_run_reserved_by_get_pool_cannot_be_evicted(self, manager):
        load_a = _gated(manager)
        load_a.open()
        pool_a = manager.get_pool("engine-a", load_a.factory, min_vram_gb=0.0, begin_job=True)
        provider_a = pool_a.get_provider_for_device("cpu")
        assert not pool_a.is_idle, "begin_job=True must reserve the pool for the run"

        load_b = _gated(manager)
        load_b.open()
        with pytest.raises(RuntimeError, match="mid-synthesis"):
            manager.get_pool("engine-b", load_b.factory, min_vram_gb=0.0)
        with pytest.raises(RuntimeError, match="mid-synthesis"):
            manager.evict("engine-a")
        assert provider_a.is_ready is True

        pool_a.end_job()
        manager.get_pool("engine-b", load_b.factory, min_vram_gb=0.0)
        assert provider_a.is_ready is False
        assert set(manager.all_pools()) == {"engine-b"}

    @pytest.mark.asyncio
    async def test_api_engine_wait_counts_a_pool_still_loading(self, manager):
        from api.worker import Task, _wait_for_other_providers_idle
        from audiobook_factory.pipeline import CancelToken

        load = _gated(manager)
        thread, out = _start_load(manager, "engine-a", load)
        task = Task(task_id="test-wait-loading", config_dict={}, chapters=[], cancel_token=CancelToken())
        try:
            await asyncio.wait_for(
                _wait_for_other_providers_idle(AudiobookConfig(tts_provider_name="engine-b"), task, timeout=0.3),
                timeout=5.0,
            )
            assert any("engine-a" in line and "Waiting" in line for line in task.logs), task.logs
        finally:
            load.open()
            _finish(thread, out)


class TestHealthDuringLoad:

    def test_health_answers_while_a_pool_is_loading(self, manager):
        from fastapi.testclient import TestClient

        from api.server import app

        load = _gated(manager)
        with TestClient(app) as client:
            thread, out = _start_load(manager, "engine-a", load)
            try:
                began = time.monotonic()
                res = client.get("/api/v1/health")
                elapsed = time.monotonic() - began
                assert res.status_code == 200
                assert elapsed < 5, "the health check waited for the model load"
                assert res.json()["gpu"]["provider_pools"] == {}
            finally:
                load.open()
                _finish(thread, out)


class TestTaskSlotsOffTheLoop:

    @pytest.mark.asyncio
    async def test_a_slow_capacity_read_does_not_stall_the_event_loop(self):
        from api.worker import _TaskSlots

        gate = threading.Event()

        def _slow_capacity() -> int:
            gate.wait(_GATE_TIMEOUT_SEC)
            return 1

        slots = _TaskSlots(_slow_capacity)
        acquiring = asyncio.create_task(slots.acquire())
        try:
            began = time.monotonic()
            await asyncio.sleep(0.05)
            assert time.monotonic() - began < 1.0, "the capacity read blocked the event loop"
            assert not acquiring.done()
        finally:
            gate.set()
        await asyncio.wait_for(acquiring, timeout=5.0)
        assert slots.in_use == 1

    @pytest.mark.asyncio
    async def test_two_acquires_at_capacity_one_admit_one_until_release(self):
        from api.worker import _TaskSlots

        slots = _TaskSlots(lambda: 1)
        first = asyncio.create_task(slots.acquire())
        second = asyncio.create_task(slots.acquire())
        try:
            await asyncio.sleep(_SETTLE_SEC)
            assert [first.done(), second.done()].count(True) == 1
            assert slots.in_use == 1

            slots.release()
            await asyncio.wait_for(asyncio.gather(first, second), timeout=5.0)
            assert slots.in_use == 1
        finally:
            for task in (first, second):
                task.cancel()
