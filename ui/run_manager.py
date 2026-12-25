"""Runs started by the page: worker threads, backend tasks, progress and ETA."""
from __future__ import annotations

import collections
import dataclasses
import json
import logging
import os
import queue
import threading
import time
from typing import Any, Callable


from audiobook_factory.pipeline import AudiobookConfig, CancelToken, run_pipeline
from audiobook_factory.text_extractor import ExtractedChapter
from audiobook_factory.utils import decode_done_message
from ui import api_client, form, results, sessions, shared

logger = logging.getLogger(__name__)

#
# A run lives in a registry keyed by the book's output folder, not in the
# generator that started it. A reloaded page (new Gradio session) finds the
# run again, shows its log and progress, and can cancel it.

class _RunLogSink(queue.Queue):
    """``log_queue`` for ``run_pipeline`` that appends straight to the run."""

    def __init__(self, run: "_Run") -> None:
        super().__init__()
        self._run = run

    def put(self, item: Any, block: bool = True, timeout: float | None = None) -> None:  # noqa: ARG002
        files = decode_done_message(item) if isinstance(item, str) else None
        if files is not None:
            return
        self._run.add_log(str(item))


class _RunProgressSink(queue.Queue):
    """``prog_queue`` for ``run_pipeline`` that records the latest fraction."""

    def __init__(self, run: "_Run") -> None:
        super().__init__()
        self._run = run

    def put(self, item: Any, block: bool = True, timeout: float | None = None) -> None:  # noqa: ARG002
        try:
            current, total = item
            if float(total) > 0:
                self._run.set_progress(float(current) / float(total))
        except (TypeError, ValueError):
            pass


class _EtaEstimator:
    """Time remaining from the progress made over the last few minutes.

    A whole-run average would be thrown off by chapters that are skipped
    instantly because they are already complete; a recent window forgets
    those jumps.
    """

    def __init__(self, window_sec: float = shared._ETA_WINDOW_SEC) -> None:
        self._window = window_sec
        self._samples: collections.deque[tuple[float, float]] = collections.deque()

    def update(self, fraction: float, now: float | None = None) -> None:
        """Records the progress fraction observed at *now*."""
        now = time.monotonic() if now is None else now
        fraction = min(1.0, max(0.0, float(fraction)))
        if self._samples and fraction < self._samples[-1][1]:
            self._samples.clear()
        if not self._samples or fraction != self._samples[-1][1]:
            self._samples.append((now, fraction))
        while len(self._samples) > 2 and now - self._samples[0][0] > self._window:
            self._samples.popleft()

    def remaining(self, now: float | None = None) -> float | None:
        """Estimated seconds left, or None while there is too little to go on."""
        if len(self._samples) < 2:
            return None
        now = time.monotonic() if now is None else now
        start_time, start_fraction = self._samples[0]
        _, fraction = self._samples[-1]
        span = now - start_time
        gained = fraction - start_fraction
        if span < shared._ETA_MIN_SPAN_SEC or gained <= 0:
            return None
        return max(0.0, (1.0 - fraction) * span / gained)


class _Run:
    """One generation run: its log, progress, result and cancel token."""

    def __init__(self, key: str, book_title: str, output_dir: str, owner: str, output_format: str) -> None:
        self.key = key
        self.book_title = book_title
        self.output_dir = output_dir
        self.owner = owner
        self.output_format = output_format
        self.cancel = CancelToken()
        self.task_id: str | None = None
        self.local = True                 # False while the backend does the work
        self.remote_log_count = 0         # backend log lines received so far
        self.started = time.monotonic()
        self.finished_at: float | None = None
        self.out_files: list[str] = []
        self.error: str = ""
        self.final_status: str = ""       # backend verdict: completed / failed / cancelled
        self.chapters: list[ExtractedChapter] = []
        self.chapter_nums: list[int] = []
        self.extraction_key: Any = None
        self.reused_extraction = False
        self._lock = threading.Lock()
        self._lines: list[str] = []
        self._fraction = 0.0
        self._done = threading.Event()
        self.log_q = _RunLogSink(self)
        self.prog_q = _RunProgressSink(self)

    # ── written by the worker ────────────────────────────────────────────────
    def add_log(self, message: str) -> None:
        with self._lock:
            self._lines.extend(str(message).split("\n"))

    def set_progress(self, fraction: float) -> None:
        with self._lock:
            self._fraction = min(1.0, max(0.0, float(fraction)))

    def finish(self) -> None:
        self.finished_at = time.monotonic()
        self._done.set()

    # ── read by the UI ───────────────────────────────────────────────────────
    @property
    def done(self) -> bool:
        return self._done.is_set()

    @property
    def cancelled(self) -> bool:
        return self.cancel.is_cancelled or self.final_status == "cancelled"

    @property
    def elapsed(self) -> float:
        return (self.finished_at or time.monotonic()) - self.started

    def snapshot(self) -> tuple[int, float]:
        """``(number of log lines, progress fraction)`` right now."""
        with self._lock:
            return len(self._lines), self._fraction

    def tail(self, lines: int = shared._LOG_TAIL_LINES) -> str:
        """The last *lines* log lines, with a note when older ones are hidden."""
        with self._lock:
            total = len(self._lines)
            shown = self._lines[-lines:]
        text = "\n".join(shown)
        if total > lines:
            text = f"… {total - lines:,} earlier lines hidden — the full log is saved with the book …\n" + text
        return text

    def full_log(self) -> str:
        with self._lock:
            return "\n".join(self._lines)

    def request_cancel(self) -> None:
        """Stops the run, wherever it is executing."""
        self.cancel.cancel()
        task_id = self.task_id
        if task_id:
            try:
                api_client._api_request("POST", f"/api/v1/tasks/{task_id}/cancel", timeout=5)
            except Exception as exc:
                logger.warning("Could not cancel backend task %s: %s", task_id, exc)


_RUNS: dict[str, _Run] = {}
_RUNS_LOCK = threading.Lock()


def _run_key(output_dir: str) -> str:
    return sessions._canonical(output_dir)


def _active_run_for(output_dir: str) -> _Run | None:
    """The unfinished run of this book, if there is one."""
    with _RUNS_LOCK:
        run = _RUNS.get(_run_key(output_dir))
    return run if run is not None and not run.done else None


def _active_runs() -> list[_Run]:
    with _RUNS_LOCK:
        runs = [r for r in _RUNS.values() if not r.done]
    return sorted(runs, key=lambda r: r.started)


def _active_local_run() -> _Run | None:
    """A run that is using this process's GPU pool right now."""
    return next((r for r in _active_runs() if r.local), None)


def _visible_runs(session_id: str) -> list[_Run]:
    """Active runs this session may see: all of them unless multi-user."""
    runs = _active_runs()
    if sessions._multi_user_enabled() and session_id != "local":
        runs = [r for r in runs if r.owner == session_id]
    return runs


def _chapter_numbers(chapters: list[ExtractedChapter]) -> list[int]:
    """The numbers the pipeline gives these chapters (files, tags, progress)."""
    from audiobook_factory.pipeline import _number_chapters

    return [num for num, _ in _number_chapters(chapters)]


async def _listen_task_ws(run: _Run, task_id: str) -> None:
    """Follows a backend task's event stream until it ends.

    Raises when the stream breaks before the task finished, so the caller
    can fall back to polling.
    """
    import websockets

    finished = False
    try:
        async with websockets.connect(api_client._api_ws_url(task_id), max_size=None) as ws:
            while True:
                data = json.loads(await ws.recv())
                kind = data.get("type")
                if kind == "log":
                    run.add_log(str(data.get("message", "")))
                    # Lines can be trimmed or dropped on the way: trust the server's index.
                    index = data.get("index")
                    run.remote_log_count = int(index) + 1 if isinstance(index, int) else run.remote_log_count + 1
                elif kind == "progress":
                    run.set_progress(float(data.get("progress") or 0.0))
                elif kind == "status":
                    if data.get("status") in ("completed", "failed", "cancelled"):
                        run.final_status = data["status"]
                        finished = True
                elif kind == "completed":
                    run.out_files = [f for f in data.get("files") or [] if isinstance(f, str)]
                    run.final_status = "completed"
                    finished = True
                elif kind == "session_end":
                    if data.get("files"):
                        run.out_files = [f for f in data["files"] if isinstance(f, str)]
                    run.final_status = data.get("status") or run.final_status or (
                        "cancelled" if data.get("cancelled") else "completed" if data.get("success") else "failed"
                    )
                    if data.get("error"):
                        run.error = str(data["error"])
                    return
                elif kind == "error":
                    raise RuntimeError(str(data.get("message") or "backend stream error"))
    except Exception:
        if finished:
            return
        raise


def _poll_task(run: _Run, task_id: str) -> None:
    """Follows a backend task by polling, for when the WebSocket is gone."""
    offset = run.remote_log_count
    failures = 0
    while True:
        try:
            r = api_client._api_request("GET", f"/api/v1/tasks/{task_id}", params={"since": offset}, timeout=10)
            if r.status_code == 404:
                run.error = "The backend no longer knows this task (was it restarted?)."
                run.final_status = "failed"
                return
            r.raise_for_status()
            state = r.json()
            failures = 0
        except Exception as exc:
            failures += 1
            if failures >= 20:
                run.error = f"Lost contact with the backend: {exc}"
                run.final_status = "failed"
                return
            time.sleep(shared._API_POLL_INTERVAL_SEC)
            continue
        logs = state.get("logs") or []
        if "log_offset" not in state:
            # Older backend: the whole log on every request.
            logs = logs[offset:]
        else:
            # Later than asked when the backend dropped old lines.
            offset = int(state["log_offset"])
        for line in logs:
            run.add_log(str(line))
        offset += len(logs)
        run.remote_log_count = offset
        run.set_progress(float(state.get("progress") or 0.0))
        status = state.get("status")
        if status in ("completed", "failed", "cancelled"):
            run.final_status = status
            run.out_files = [f for f in state.get("output_files") or [] if isinstance(f, str)]
            if state.get("error_message"):
                run.error = str(state["error_message"])
            return
        time.sleep(shared._API_POLL_INTERVAL_SEC)


def _follow_task(run: _Run, task_id: str) -> None:
    """Streams a backend task into *run* until the task ends."""
    import asyncio

    try:
        asyncio.run(_listen_task_ws(run, task_id))
    except Exception as exc:
        run.add_log(f"⚠️ Live stream interrupted ({exc}). Polling the backend instead…")
        _poll_task(run, task_id)


def _generate_via_api(run: _Run, cfg: AudiobookConfig, chapters: list[ExtractedChapter]) -> bool:
    """Hands the run to the backend.

    Returns False when the backend could not be reached at all (the caller
    then generates in this process). A backend that *rejects* the request is
    an error, not a reason to load a second model here.
    """
    import requests

    payload = {
        "config": dataclasses.asdict(cfg),
        "chapters": [
            {"num": ch.num, "title": ch.title, "text": ch.text, "sentences": ch.sentences,
             **({"narration_cues": ch.narration_cues} if ch.narration_cues else {})}
            for ch in chapters
        ],
    }
    run.add_log("📡 Sending the job to the backend…")
    try:
        r = api_client._api_request("POST", "/api/v1/generate", json=payload, timeout=120)
    except requests.ConnectionError as exc:
        run.add_log(f"⚠️ Backend unreachable ({exc}). Generating in the UI process instead.")
        return False
    if r.status_code != 200:
        raise shared._UiError(f"The backend rejected the job: {api_client._api_error_detail(r)}")
    task_id = str(r.json().get("task_id") or "")
    if not task_id:
        raise shared._UiError("The backend accepted the job but returned no task id.")
    run.local = False
    run.task_id = task_id
    run.cancel.task_id = task_id  # type: ignore[attr-defined]
    run.add_log(f"✅ Queued on the backend. Task ID: {task_id}")
    # Cancel may have been pressed while the request was in flight; the
    # backend has never heard of it.
    if run.cancel.is_cancelled:
        run.request_cancel()
    _follow_task(run, task_id)
    return True


def _run_worker(run: _Run, cfg: AudiobookConfig, load_chapters: Callable[[_Run], list[ExtractedChapter]]) -> None:
    """Thread body of a run: extract, then generate here or on the backend."""
    try:
        chapters = load_chapters(run)
        run.chapters = chapters or []
        run.chapter_nums = _chapter_numbers(run.chapters)
        if not chapters:
            run.error = "No chapters with text were found for this selection."
            return
        # Cancel pressed during extraction: nothing has been queued or
        # loaded yet, so stop here.
        if run.cancel.is_cancelled:
            run.add_log("⛔ Cancelled before generation started.")
            return
        if api_client.is_api_healthy() and _generate_via_api(run, cfg, chapters):
            return
        run.local = True
        run.out_files = list(run_pipeline(cfg, chapters, run.log_q, run.prog_q, run.cancel) or [])
    except shared._UiError as exc:
        run.error = str(exc)
        run.add_log(f"❌ {exc}")
    except Exception as exc:
        logger.exception("Generation run crashed")
        run.error = str(exc)
        run.add_log(f"❌ [Fatal Error] Pipeline crashed: {exc}")
    finally:
        try:
            log_path = os.path.join(run.output_dir, shared._LOG_FILE_NAME)
            with open(log_path, "w", encoding="utf-8") as fh:
                fh.write(run.full_log() + "\n")
        except OSError as exc:
            logger.debug("Could not save the generation log: %s", exc)
        run.finish()


def _start_run(
    cfg: AudiobookConfig,
    owner: str,
    load_chapters: Callable[[_Run], list[ExtractedChapter]],
) -> _Run:
    """Registers and starts a run for ``cfg.output_dir``."""
    key = _run_key(cfg.output_dir)
    run = _Run(key, cfg.book_title, cfg.output_dir, owner, cfg.output_format)
    with _RUNS_LOCK:
        existing = _RUNS.get(key)
        if existing is not None and not existing.done:
            return existing
        _RUNS[key] = run
    threading.Thread(target=_run_worker, args=(run, cfg, load_chapters), daemon=True).start()
    return run


def _book_busy(book_dir: str) -> bool:
    """True while this book is generating: a run of this UI, or a backend task for its title.

    shortcut: a CLI run of the same book is not seen; it needs a lock file in the book folder.
    """
    if _active_run_for(book_dir) is not None:
        return True
    title = (results._read_progress(os.path.join(book_dir, shared._PROGRESS_FILE_NAME)).get("settings") or {}).get("book_title")
    return bool(title) and api_client.is_api_healthy() and _find_backend_task(str(title)) is not None


def _remake_chunks(
    book_dir: str, redo_map: dict[int, list[int]], request: Any, takes: int = 0,
    before: Callable[[], None] | None = None,
) -> str:
    """Starts a run that remakes the chunks of ``redo_map`` with the settings the book was made with.

    With *takes* (2 or 3) the chunks keep their audio and that many takes are made of each.
    *before* changes the book's chunks; it runs only once nothing can refuse the run any more.
    """
    prog_path = os.path.join(book_dir, shared._PROGRESS_FILE_NAME)
    session_id = sessions._get_session_id(request)
    if not sessions._owns_progress(prog_path, session_id):
        return "⚠️ Access denied: this book belongs to another session."
    if _book_busy(book_dir) or (not api_client.is_api_healthy() and _active_local_run() is not None):
        return "⚠️ A book is being generated. Wait for it to finish or cancel it first."
    data = results._read_progress(prog_path)
    # The run takes every chapter of the book: an unfinished one would be generated
    # in full, which is not what "remake this chunk" asks for.
    if any(isinstance(c, dict) and c.get("status") != "completed" for c in data.get("chapters") or []):
        return "⚠️ This book is not finished. Resume it on the Generate tab first, then remake chunks."
    settings = dict(data.get("settings") or {})
    settings.update(
        output_dir=book_dir, redo_chunks=redo_map, redo_flagged=False, redo_chapters=[],
        force_reprocess=False, preview_mode=False, redo_takes=takes,
    )
    cfg = AudiobookConfig.from_dict(settings)
    # Re-mastering kept chunks needs neither the clip nor the model.
    rebuild_only = bool(redo_map) and not any(redo_map.values())
    if not rebuild_only:
        if cfg.voice_file and not (cfg.voice_preset or cfg.voice_palette) and not os.path.isfile(cfg.voice_file):
            return (
                "⚠️ The narrator clip saved with this book is gone "
                f"({cfg.voice_file}). Put the file back at that path, or use Rebuild chapter, which needs no clip."
            )
        problem = form._voice_problem(cfg)
        if problem:
            return problem

    def load_chapters(run: _Run) -> list[ExtractedChapter]:
        return results._load_cached_chapters_if_available(prog_path, None, run.add_log, session_id=session_id) or []

    if before:
        before()
    _start_run(cfg, session_id, load_chapters)
    return "🔧 Remaking started. Follow it in the Generate tab (reload the page to re-attach); press Refresh here when it is done."


def _find_backend_task(book_title: str) -> str | None:
    """Task id of a queued / running backend task for this book title."""
    try:
        r = api_client._api_request("GET", "/api/v1/tasks", timeout=5)
        if r.status_code != 200:
            return None
        for task in r.json().get("tasks") or []:
            if task.get("status") in ("queued", "running") and task.get("book_title") == book_title:
                return str(task.get("task_id") or "") or None
    except Exception as exc:
        logger.debug("Could not list backend tasks: %s", exc)
    return None


def _attach_backend_task(cfg: AudiobookConfig, owner: str, task_id: str) -> _Run:
    """Creates a run that follows a backend task started before this UI."""
    key = _run_key(cfg.output_dir)
    run = _Run(key, cfg.book_title, cfg.output_dir, owner, cfg.output_format)
    run.local = False
    run.task_id = task_id
    run.cancel.task_id = task_id  # type: ignore[attr-defined]
    with _RUNS_LOCK:
        existing = _RUNS.get(key)
        if existing is not None and not existing.done:
            return existing
        _RUNS[key] = run

    def _follow() -> None:
        try:
            run.add_log(f"🔗 Re-attached to backend task {task_id}.")
            _follow_task(run, task_id)
        finally:
            run.finish()

    threading.Thread(target=_follow, daemon=True).start()
    return run
