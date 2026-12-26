"""
ui_queue.py
===========
Local book queue: several books, each with its own settings snapshot, run one
after another. The "Book queue" tab is local only (hidden on Kaggle / Colab).

``BookQueue`` is plain Python (no Gradio): a worker thread takes the pending
books in order and hands each to a ``run_book`` callable. One failing book is
marked failed and the queue goes on. Cancel stops the current book and leaves
the rest pending. The queue lives in memory only.

Engine switching and VRAM release between books come from
``GPUPoolManager.get_pool`` (it frees the other engine's pool, including an
own-environment ``RemoteProvider`` worker, before the next one loads).
"""
from __future__ import annotations

import dataclasses
import itertools
import logging
import os
import shutil
import tempfile
import threading
import time
from typing import Any, Callable

from audiobook_factory.session_guard import detect_environment
from audiobook_factory.utils import md_escape

logger = logging.getLogger(__name__)

PENDING, RUNNING, DONE, FAILED, CANCELLED = "pending", "running", "done", "failed", "cancelled"
_POLL_SEC: float = 0.5


class BookCancelled(Exception):
    """Raised by ``run_book`` when the book was cancelled elsewhere (e.g. the Generate tab)."""


@dataclasses.dataclass
class BookItem:
    """One queued book. ``payload`` is whatever ``run_book`` needs (opaque here)."""

    id: int
    title: str
    payload: Any = None
    status: str = PENDING
    message: str = ""


class BookQueue:
    """Ordered books run one at a time on a background thread.

    Parameters
    ----------
    run_book:
        ``run_book(item, cancel)`` runs one book to the end. It returns an
        optional message, or raises to fail the book; it should stop soon after
        ``cancel`` (a ``threading.Event``) is set.
    on_finished:
        Called once when the runner stops (queue empty or cancelled), e.g. to
        free idle GPU pools.
    on_removed:
        Called with a book that was removed from the queue (``remove`` / ``clear``),
        e.g. to delete its stashed uploads.
    """

    def __init__(
        self,
        run_book: Callable[[BookItem, threading.Event], str | None],
        on_finished: Callable[[], None] | None = None,
        on_removed: Callable[[BookItem], None] | None = None,
    ) -> None:
        self._run_book = run_book
        self._on_removed = on_removed
        self._on_finished = on_finished
        self._lock = threading.Lock()
        self._items: list[BookItem] = []
        self._ids = itertools.count(1)
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None

    # ── editing ──────────────────────────────────────────────────────────────
    def add(self, title: str, payload: Any = None) -> int:
        """Appends a pending book and returns its id."""
        with self._lock:
            item = BookItem(next(self._ids), title, payload)
            self._items.append(item)
            return item.id

    def _dropped(self, items: list[BookItem]) -> None:
        for item in items:
            if self._on_removed is not None:
                try:
                    self._on_removed(item)
                except Exception as exc:
                    logger.warning("Book queue cleanup of %r failed: %s", item.title, exc)

    def remove(self, item_id: int) -> bool:
        """Removes a book that is not running. Returns False if it cannot be."""
        with self._lock:
            for i, item in enumerate(self._items):
                if item.id == item_id and item.status != RUNNING:
                    del self._items[i]
                    break
            else:
                return False
        self._dropped([item])
        return True

    def move(self, item_id: int, delta: int) -> bool:
        """Moves a pending book up (negative) or down among the pending ones."""
        with self._lock:
            pending = [i for i, item in enumerate(self._items) if item.status == PENDING]
            for pos, index in enumerate(pending):
                if self._items[index].id != item_id:
                    continue
                target = pos + delta
                if not 0 <= target < len(pending):
                    return False
                other = pending[target]
                self._items[index], self._items[other] = self._items[other], self._items[index]
                return True
        return False

    def clear(self) -> int:
        """Removes every book that is not running. Returns how many."""
        with self._lock:
            kept = [item for item in self._items if item.status == RUNNING]
            gone = [item for item in self._items if item.status != RUNNING]
            self._items = kept
        self._dropped(gone)
        return len(gone)

    def status(self) -> list[BookItem]:
        """A snapshot of the books, in order."""
        with self._lock:
            return [dataclasses.replace(item) for item in self._items]

    # ── running ──────────────────────────────────────────────────────────────
    @property
    def running(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    def start(self) -> bool:
        """Runs the pending books; failed and cancelled ones are queued again.

        False if already running or there is nothing to run.
        """
        with self._lock:
            if self.running:
                return False
            for item in self._items:
                if item.status in (FAILED, CANCELLED):
                    item.status, item.message = PENDING, ""
            if not any(i.status == PENDING for i in self._items):
                return False
            self._cancel = threading.Event()
            self._thread = threading.Thread(target=self._loop, args=(self._cancel,), daemon=True)
            self._thread.start()
            return True

    def cancel_current(self) -> bool:
        """Stops the running book; the rest stay pending."""
        if not self.running:
            return False
        self._cancel.set()
        return True

    def wait(self, timeout: float | None = None) -> bool:
        """Blocks until the runner stops. True if it has stopped."""
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
        return not self.running

    def _next_pending(self) -> BookItem | None:
        with self._lock:
            for item in self._items:
                if item.status == PENDING:
                    item.status = RUNNING
                    return item
        return None

    def _loop(self, cancel: threading.Event) -> None:
        try:
            while not cancel.is_set():
                item = self._next_pending()
                if item is None:
                    break
                outcome, message = DONE, ""
                try:
                    message = self._run_book(item, cancel) or ""
                    if cancel.is_set():
                        outcome = CANCELLED
                except BookCancelled:
                    outcome, message = CANCELLED, "cancelled"
                except Exception as exc:  # one failing book must not stop the queue
                    logger.warning("Queued book %r failed: %s", item.title, exc)
                    outcome, message = FAILED, str(exc)
                with self._lock:
                    item.status, item.message = outcome, message
        finally:
            if self._on_finished is not None:
                try:
                    self._on_finished()
                except Exception as exc:
                    logger.warning("Book queue cleanup failed: %s", exc)


def release_idle_pools() -> None:
    """Frees every loaded TTS pool that is idle (a busy one is left alone)."""
    from audiobook_factory.gpu_pool import GPUPoolManager

    manager = GPUPoolManager.instance()
    for name in list(manager.all_pools()):
        try:
            manager.evict(name)
        except RuntimeError as exc:
            logger.info("Pool %s not released: %s", name, exc)


def is_available(environment: str | None = None) -> bool:
    """The queue is for local desktops; Kaggle and Colab sessions are too short for it."""
    return (environment or detect_environment()) == "local"


# ── Gradio tab ───────────────────────────────────────────────────────────────

_TABLE_HEADERS: list[str] = ["#", "Book", "Status", "Note"]


def _rows(queue: BookQueue) -> list[list[Any]]:
    return [[i.id, i.title, i.status, i.message] for i in queue.status()]


def _stash_copy(path: str, folder: str) -> str:
    """Copies an upload next to the queue's own files so it outlives Gradio's temp cleanup."""
    if not path or not os.path.isfile(path):
        return path
    target = os.path.join(folder, os.path.basename(path))
    shutil.copy2(path, target)
    return target


def _stash_upload(value: Any, folder: str) -> Any:
    """Copies one upload, or each of a multi-file upload."""
    if isinstance(value, list):
        return [_stash_upload(item, folder) for item in value]
    path = str(getattr(value, "name", value) or "")
    return _stash_copy(path, folder) or value


def mount(app_mod: Any, C: dict[str, Any], client_token: Any, environment: str | None = None) -> bool:
    """Builds the "Book queue" tab inside the open ``gr.Tabs``; False when hidden.

    ``app_mod`` holds the page functions the tab needs (``ui.page._page_api``; passed in to avoid a circular import).
    The tab reuses the Generate tab's settings: *Add current book* snapshots
    the book and every setting as they are right now.
    """
    # One process-wide queue: in multi-user mode every user would see and run everyone's books.
    if not is_available(environment) or app_mod._multi_user_enabled():
        return False
    import gradio as gr

    stash = tempfile.mkdtemp(prefix="abm_queue_")

    def drop_stash(item: BookItem) -> None:
        payload = item.payload or {}
        folder = payload.get("folder", "")
        # A book that ran keeps its copies: its saved settings point at the cover and voice
        # clip (Remake of an m4b needs them). Only never-run books are cleaned up.
        if folder and not payload.get("ran") and os.path.dirname(folder) == stash:
            shutil.rmtree(folder, ignore_errors=True)

    def wait_for_gpu(cancel: threading.Event) -> None:
        # A Generate click owns the GPU: wait for it, do not fail the book.
        while app_mod._active_local_run() is not None and not cancel.is_set():
            time.sleep(_POLL_SEC)
        if cancel.is_set():
            raise BookCancelled()

    def run_book(item: BookItem, cancel: threading.Event) -> str:
        p = item.payload
        wait_for_gpu(cancel)
        prep = app_mod._prepare_run(
            p["session"], None, p["book"], p["scan"], p["pages"], p["ocr"],
            None, None, p["choices"], p["cfg_vals"],
        )
        if prep.problem:
            raise RuntimeError(prep.problem)
        if prep.show is not None:
            raise RuntimeError(prep.show[1])
        # Extracting the book can take minutes: a Generate click may have started a run meanwhile.
        wait_for_gpu(cancel)
        p["ran"] = True  # from here the book's saved settings point at these copies
        run = app_mod._start_run(prep.cfg, p["session"], prep.load_chapters)
        cancel_sent = False
        while not run.done:
            if cancel.is_set() and not cancel_sent:
                run.request_cancel()
                cancel_sent = True
            time.sleep(_POLL_SEC)
        if run.cancelled:
            raise BookCancelled()
        if run.error or not run.out_files:
            raise RuntimeError(run.error or "No audio was produced.")
        return f"{len(run.out_files)} file(s)"

    queue = BookQueue(run_book, on_finished=release_idle_pools, on_removed=drop_stash)
    cfg_inputs = [C[key] for key in app_mod._UI_KEYS]
    book_inputs = [C["book_file"], C["scan_state"], C["page_ranges"], C["epub_ocr"], C["all_choices"]]

    with gr.Tab("📚 Book queue"):
        gr.Markdown(
            "Queue several books and run them one after another, each with the settings it had when "
            "you added it. Set up a book on the other tabs, then press **Add current book**."
        )
        table = gr.Dataframe(headers=_TABLE_HEADERS, value=_rows(queue), interactive=False, wrap=True)
        note = gr.Markdown("")
        with gr.Row():
            add_btn = gr.Button("➕ Add current book", variant="primary")
            run_btn = gr.Button("▶️ Run queue")
            cancel_btn = gr.Button("⛔ Cancel current book")
            refresh_btn = gr.Button("🔄 Refresh")
        with gr.Row():
            item_id = gr.Number(label="Book #", value=1, precision=0)
            up_btn = gr.Button("⬆️ Up")
            down_btn = gr.Button("⬇️ Down")
            remove_btn = gr.Button("🗑️ Remove")
            clear_btn = gr.Button("Clear all not running")

    # No ``request`` parameter: Gradio injects one only when it is annotated
    # ``gr.Request``, and an ``Any`` one shifted every input by one. The browser
    # token is the session id anyway (``_get_session_id`` prefers it).
    def on_add(file_obj: Any, scan_res: Any, pages: Any, ocr: Any, choices: Any,
               token: Any, *cfg_vals: Any) -> tuple[Any, str]:
        ui = app_mod._ui_values(cfg_vals)
        title = str(ui.get("book_title") or "").strip()
        book_path = app_mod._file_path(file_obj)
        if not title or not book_path:
            return _rows(queue), "⚠️ Upload a book and give it a title first."
        try:
            app_mod._build_config(ui, book_path=book_path, output_dir=app_mod._book_output_dir(title))
        except ValueError as exc:
            return _rows(queue), f"⚠️ {md_escape(exc)}"
        folder = tempfile.mkdtemp(dir=stash)
        # Gradio may delete its temp uploads before the book runs: keep our own copies.
        values = dict(ui)
        for key in ("voice_file", "cover_image", "pronunciation_file", "narration_file"):
            path = app_mod._file_path(ui.get(key))
            values[key] = _stash_copy(path, folder) or ui.get(key)
        values["voice_palette"] = _stash_upload(ui.get("voice_palette"), folder)
        payload = {
            "folder": folder,
            "session": app_mod._get_session_id(None, token),
            "book": _stash_copy(book_path, folder), "scan": scan_res, "pages": pages, "ocr": ocr,
            "choices": choices, "cfg_vals": tuple(values[key] for key in app_mod._UI_KEYS),
        }
        queue.add(title, payload)
        return _rows(queue), f"Added **{md_escape(title)}** ({len(queue.status())} in the queue)."

    def on_run() -> tuple[Any, str]:
        started = queue.start()
        return _rows(queue), "▶️ Running." if started else "ℹ️ Nothing to run, or already running."

    def on_cancel() -> tuple[Any, str]:
        stopped = queue.cancel_current()
        return _rows(queue), "⛔ Cancelling; the rest stay pending." if stopped else "ℹ️ Nothing is running."

    def edit(action: Callable[[int], bool], fail: str) -> Callable[[Any], tuple[Any, str]]:
        def handler(number: Any) -> tuple[Any, str]:
            ok = action(int(number or 0))
            return _rows(queue), "" if ok else fail
        return handler

    def on_clear() -> tuple[Any, str]:
        return _rows(queue), f"Removed {queue.clear()} book(s)."

    out = [table, note]
    add_btn.click(on_add, inputs=[*book_inputs, client_token, *cfg_inputs], outputs=out,
                  api_name="queue_add", concurrency_limit=None)
    run_btn.click(on_run, outputs=out, api_name="queue_run")
    cancel_btn.click(on_cancel, outputs=out, api_name="queue_cancel", concurrency_limit=None)
    refresh_btn.click(lambda: (_rows(queue), ""), outputs=out, api_name="queue_refresh")
    up_btn.click(edit(lambda n: queue.move(n, -1), "Only pending books can move."), inputs=[item_id], outputs=out)
    down_btn.click(edit(lambda n: queue.move(n, 1), "Only pending books can move."), inputs=[item_id], outputs=out)
    remove_btn.click(edit(queue.remove, "That book is running or not in the queue."), inputs=[item_id], outputs=out)
    clear_btn.click(on_clear, outputs=out)
    if hasattr(gr, "Timer"):
        gr.Timer(3).tick(lambda: _rows(queue), outputs=[table])
    return True
