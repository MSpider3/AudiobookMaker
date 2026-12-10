"""
test_engine_worker_lifecycle.py
===============================
A worker must not outlive its parent, and the parent must reap it. Fakes only:
no subprocess, GPU or engine.
"""

from __future__ import annotations

import os
import subprocess
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from audiobook_factory import engine_worker
from audiobook_factory.tts_providers import remote_provider


def test_watcher_keeps_waiting_while_the_parent_lives_then_exits_once() -> None:
    parents = iter([100, 100, 100, 1])   # reparented to init on the 4th poll
    sleeps: list[float] = []
    exits: list[bool] = []

    result = engine_worker.watch_parent(
        100, getppid=lambda: next(parents), on_orphaned=lambda: exits.append(True),
        sleep=sleeps.append, interval=0.5,
    )

    assert result is True and exits == [True]
    assert sleeps == [0.5, 0.5, 0.5]


def test_watcher_exits_at_once_when_already_orphaned() -> None:
    exits: list[bool] = []
    engine_worker.watch_parent(100, getppid=lambda: 1, on_orphaned=lambda: exits.append(True), sleep=lambda _: None)
    assert exits == [True]


def test_start_parent_watcher_is_a_daemon_thread_for_the_current_parent(monkeypatch) -> None:
    seen: dict = {}
    monkeypatch.setattr(engine_worker, "watch_parent", lambda pid: seen.setdefault("pid", pid))
    thread = engine_worker.start_parent_watcher()
    thread.join(timeout=5)
    assert thread.daemon and seen["pid"] == os.getppid()


class _FakeProcess:
    """Stands in for Popen: ignores a polite wait unless told otherwise."""

    def __init__(self, exits_on: str | None) -> None:
        self.exits_on, self.actions, self.done = exits_on, [], False

    def wait(self, timeout=None):
        if self.done or (self.exits_on is None and not self.actions):
            self.done = True
            return 0
        if self.exits_on in self.actions:
            self.done = True
            return 0
        raise subprocess.TimeoutExpired("fake", timeout)

    def terminate(self) -> None:
        self.actions.append("terminate")

    def kill(self) -> None:
        self.actions.append("kill")


def test_reap_leaves_a_worker_that_exits_on_its_own_alone() -> None:
    process = _FakeProcess(exits_on=None)
    remote_provider._LIVE_WORKERS.add(process)
    remote_provider.reap(process, graceful_seconds=0.0)
    assert process.actions == [] and process not in remote_provider._LIVE_WORKERS


def test_reap_terminates_a_stuck_worker() -> None:
    process = _FakeProcess(exits_on="terminate")
    remote_provider.reap(process, graceful_seconds=0.0)
    assert process.actions == ["terminate"]


def test_reap_kills_a_worker_that_ignores_terminate() -> None:
    process = _FakeProcess(exits_on="kill")
    remote_provider._LIVE_WORKERS.add(process)
    remote_provider.reap(process, graceful_seconds=0.0)
    assert process.actions == ["terminate", "kill"] and process not in remote_provider._LIVE_WORKERS


def test_exit_handler_reaps_every_live_worker(monkeypatch) -> None:
    stuck = _FakeProcess(exits_on="terminate")
    monkeypatch.setattr(remote_provider, "_LIVE_WORKERS", {stuck})
    remote_provider._reap_all()
    assert stuck.actions == ["terminate"] and not remote_provider._LIVE_WORKERS
