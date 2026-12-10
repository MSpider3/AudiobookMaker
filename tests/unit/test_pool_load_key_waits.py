"""
test_pool_load_key_waits.py
===========================
Same engine, different load key: the API worker waits for the busy pool (instead of
failing in get_pool), and the voice preview does not borrow a pool with another model.
Fake engines only: no GPU, no models.
"""
from __future__ import annotations

import asyncio
import os
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from audiobook_factory import pipeline as pipeline_mod  # noqa: E402
from audiobook_factory.gpu_pool import GPUPoolManager  # noqa: E402
from audiobook_factory.pipeline import AudiobookConfig, CancelToken, _pool_load_key  # noqa: E402
from tests.fixtures.mock_provider import MockTTSProvider  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh_manager():
    GPUPoolManager._instance = None
    yield
    try:
        GPUPoolManager.instance().shutdown()
    except Exception:
        pass
    GPUPoolManager._instance = None


def _loaded_pool(cfg: AudiobookConfig, busy: bool):
    pool = GPUPoolManager.instance().get_pool(
        cfg.tts_provider_name, lambda dev: MockTTSProvider.create_for_device(dev, cfg), min_vram_gb=0.0,
        load_key=_pool_load_key(cfg, "float16"), begin_job=busy,
    )
    return pool


def test_load_key_matches_ignores_dtype_but_not_model_or_options():
    base = AudiobookConfig(tts_provider_name="mock", tts_model_name="small")
    held = _pool_load_key(base, "bfloat16")
    assert pipeline_mod._load_key_matches(held, base)
    assert not pipeline_mod._load_key_matches(held, AudiobookConfig(tts_provider_name="mock", tts_model_name="big"))
    assert not pipeline_mod._load_key_matches(
        held, AudiobookConfig(tts_provider_name="mock", tts_model_name="small", tts_options={"dtype": "x"}))
    assert pipeline_mod._load_key_matches(None, base), "a pool without a key fits anything"


@pytest.mark.asyncio
async def test_worker_waits_for_a_busy_pool_of_the_same_engine_with_another_model():
    from api.worker import Task, _wait_for_other_providers_idle

    old = AudiobookConfig(tts_provider_name="mock", tts_model_name="small")
    new = AudiobookConfig(tts_provider_name="mock", tts_model_name="big")
    pool = _loaded_pool(old, busy=True)
    task = Task(task_id="t", config_dict={}, chapters=[], cancel_token=CancelToken())

    waiter = asyncio.create_task(_wait_for_other_providers_idle(new, task, timeout=10.0))
    await asyncio.sleep(0.3)
    assert not waiter.done(), "must wait while the old model is in use"
    pool.end_job()
    await asyncio.wait_for(waiter, timeout=5.0)


@pytest.mark.asyncio
async def test_worker_does_not_wait_for_a_busy_pool_with_the_same_key():
    from api.worker import Task, _wait_for_other_providers_idle

    cfg = AudiobookConfig(tts_provider_name="mock", tts_model_name="small")
    _loaded_pool(cfg, busy=True)
    task = Task(task_id="t", config_dict={}, chapters=[], cancel_token=CancelToken())
    await asyncio.wait_for(_wait_for_other_providers_idle(cfg, task, timeout=10.0), timeout=2.0)


def test_preview_does_not_borrow_a_pool_loaded_with_another_model():
    old = AudiobookConfig(tts_provider_name="mock", tts_model_name="small")
    new = AudiobookConfig(tts_provider_name="mock", tts_model_name="big")
    _loaded_pool(old, busy=False)
    assert pipeline_mod._pool_for_preview("mock", new) is None
    assert GPUPoolManager.instance().all_pools() == {}, "the idle pool of the other model is freed"


def test_preview_borrows_an_idle_pool_with_the_matching_key():
    cfg = AudiobookConfig(tts_provider_name="mock", tts_model_name="small")
    pool = _loaded_pool(cfg, busy=False)
    assert pipeline_mod._pool_for_preview("mock", cfg) is pool
    assert pipeline_mod._pool_for_preview("mock") is pool, "no config: old behaviour"
