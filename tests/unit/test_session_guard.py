"""SessionGuard: environment detection, deadline cancel, progress save (fake clock/env)."""

from __future__ import annotations

import os
import sys
import zipfile

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from audiobook_factory.config import CancelToken
from audiobook_factory import session_guard
from audiobook_factory.session_guard import SessionGuard, detect_environment

_HOUR = 3600.0


class _Clock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


def _make(env, tmp_path, clock=None, **kw):
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    (out / "generation_progress.json").write_text("{}")
    cancel = CancelToken()
    logs: list[str] = []
    calls: list[tuple] = []
    clock = clock or _Clock()
    guard = SessionGuard(
        cancel, str(out), logs.append, env=env, clock=clock,
        notify_fn=lambda *a: calls.append(a), start_epoch=clock.now,
        archive_dir=str(tmp_path / "arch"), **kw,
    )
    os.makedirs(tmp_path / "arch", exist_ok=True)
    return guard, cancel, clock, logs, calls


def test_detects_environments():
    assert detect_environment({"KAGGLE_KERNEL_RUN_TYPE": "Interactive"}) == "kaggle"
    assert detect_environment({"COLAB_RELEASE_TAG": "x"}) == "colab"
    assert detect_environment({}) == "local"


def test_local_env_never_triggers(tmp_path):
    guard, cancel, clock, _, calls = _make({}, tmp_path)
    clock.now += 100 * _HOUR
    assert guard.check() is False
    assert not cancel.is_cancelled
    guard.start()
    assert guard.finish() == "" and calls == []


def test_opt_out_env_disables_guard(tmp_path):
    guard, cancel, clock, _, _ = _make({"KAGGLE_KERNEL_RUN_TYPE": "Batch", "ABM_SESSION_GUARD": "off"}, tmp_path)
    clock.now += 100 * _HOUR
    assert guard.check() is False and not cancel.is_cancelled


def test_kaggle_triggers_at_deadline_cancels_saves_and_notifies(tmp_path):
    guard, cancel, clock, logs, calls = _make({"KAGGLE_KERNEL_RUN_TYPE": "Batch"}, tmp_path)
    clock.now += 11 * _HOUR
    assert guard.check() is False and not cancel.is_cancelled
    clock.now += 0.25 * _HOUR
    assert guard.check() is True and cancel.is_cancelled
    archive = guard.finish()
    assert archive.endswith("abm_progress.zip")
    with zipfile.ZipFile(archive) as zf:
        assert any(n.endswith("generation_progress.json") for n in zf.namelist())
    assert calls and "progress saved" in calls[0][2]
    assert any("RESTORE_FROM" in line for line in logs)


def test_deadline_env_override(tmp_path):
    guard, cancel, clock, _, _ = _make({"KAGGLE_KERNEL_RUN_TYPE": "Batch", "ABM_SESSION_DEADLINE_MIN": "10"}, tmp_path)
    clock.now += 11 * 60
    assert guard.check() is True


def test_deadline_zero_stops_at_the_first_check(tmp_path):
    guard, cancel, _clock, _, _ = _make({"KAGGLE_KERNEL_RUN_TYPE": "Batch", "ABM_SESSION_DEADLINE_MIN": "0"}, tmp_path)
    assert guard.check() is True and cancel.is_cancelled
    assert cancel.reason == session_guard.STOP_REASON  # the API reports a guard stop, not a user cancel


def test_kaggle_url_base_alone_is_not_kaggle(tmp_path):
    # Set on desktops that use the Kaggle API; PID 1 there is the machine boot.
    assert detect_environment({"KAGGLE_URL_BASE": "https://www.kaggle.com"}, kaggle_dir=str(tmp_path / "no")) == "local"
    assert detect_environment({"KAGGLE_URL_BASE": "https://www.kaggle.com"}, kaggle_dir=str(tmp_path)) == "kaggle"


def test_colab_copies_to_drive_when_mounted(tmp_path):
    drive = tmp_path / "drive"
    drive.mkdir()
    guard, cancel, clock, _, calls = _make({"COLAB_RELEASE_TAG": "x"}, tmp_path, drive_root=str(drive))
    clock.now += 11 * _HOUR
    assert guard.check() is True
    dest = guard.finish()
    assert dest == str(drive / "AudiobookMaker" / "abm_progress.zip") and os.path.isfile(dest)
    assert "Google Drive" in calls[0][2]


def test_colab_without_drive_warns(tmp_path):
    guard, cancel, clock, logs, calls = _make(
        {"COLAB_GPU": "1"}, tmp_path, drive_root=str(tmp_path / "missing")
    )
    clock.now += 11 * _HOUR
    guard.check()
    guard.finish()
    assert any("not mounted" in line for line in logs)
    assert "Drive not mounted" in calls[0][2]


@pytest.mark.skipif(not os.path.exists("/proc/1/stat"), reason="Linux /proc only")
def test_default_session_start_is_the_container_start_not_this_process():
    # The run may live in a subprocess started hours into the session (start_api.py).
    assert session_guard._process_start_epoch() <= session_guard._process_start_epoch("self") + 1.0


def test_run_pipeline_accepts_no_log_queue(monkeypatch, tmp_path):
    from audiobook_factory import pipeline
    from audiobook_factory.config import AudiobookConfig

    monkeypatch.setattr(pipeline, "notify", lambda *a: None)
    monkeypatch.setattr(pipeline, "_run_pipeline", lambda *a, **k: ["a.wav"])
    cfg = AudiobookConfig(output_dir=str(tmp_path), book_title="B")
    assert pipeline.run_pipeline(cfg, [], None, None) == ["a.wav"]


def test_two_books_stopped_in_one_session_share_one_archive(tmp_path):
    import json
    import threading

    root = tmp_path / "library"
    guards = []
    for name in ("Book A", "Book B"):
        out = root / name
        out.mkdir(parents=True)
        (out / "generation_progress.json").write_text("{}")
        clock = _Clock()
        guard = SessionGuard(
            CancelToken(), str(out), lambda _m: None, env={"KAGGLE_KERNEL_RUN_TYPE": "Batch"}, clock=clock,
            notify_fn=lambda *a: None, start_epoch=clock.now, archive_dir=str(tmp_path / "arch"),
        )
        clock.now += 12 * _HOUR
        assert guard.check() is True
        guards.append(guard)
    threads = [threading.Thread(target=g.finish) for g in guards]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    with zipfile.ZipFile(tmp_path / "arch" / "abm_progress.zip") as zf:
        names = zf.namelist()
        manifest = json.loads(zf.read(".abm_archive.json"))
    assert any(n.startswith("Book A/") for n in names) and any(n.startswith("Book B/") for n in names)
    assert manifest["output_root"] == str(root)


def test_single_book_archive_restores_into_the_book_folder_in_a_fresh_session(tmp_path):
    import json

    out = tmp_path / "old" / "audiobook_output" / "My Book"
    out.mkdir(parents=True)
    (out / "generation_progress.json").write_text("{}")
    clock = _Clock()
    guard = SessionGuard(
        CancelToken(), str(out), lambda _m: None, env={"KAGGLE_KERNEL_RUN_TYPE": "Batch"}, clock=clock,
        notify_fn=lambda *a: None, start_epoch=clock.now, archive_dir=str(tmp_path / "arch"),
    )
    clock.now += 12 * _HOUR
    assert guard.check() is True
    archive = guard.finish()
    # What the notebook restore cell does in a fresh session: the manifest's folder is the output base.
    import progress_archive
    fresh = tmp_path / "new" / "audiobook_output"
    progress_archive.unpack(archive, str(fresh))
    assert (fresh / "My Book" / "generation_progress.json").is_file()
    assert json.loads(zipfile.ZipFile(archive).read(".abm_archive.json"))["output_root"] == str(out.parent)


def test_stop_message_shows_minutes_below_an_hour_and_hours_above():
    assert session_guard._format_span(60) == "1 min"
    assert session_guard._format_span(10) == "1 min"
    assert session_guard._format_span(45 * 60) == "45 min"
    assert session_guard._format_span(11.25 * _HOUR) == "11.2 h"
