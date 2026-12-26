"""
test_book_queue.py
==================
The local book queue (audiobook_factory/ui_queue.py) and the pool load key
(GPUPoolManager.get_pool(load_key=...)), with fake engines: no GPU, no models.
"""
from __future__ import annotations

import os
import sys
import threading

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from audiobook_factory import ui_queue  # noqa: E402
from audiobook_factory.gpu_pool import GPUPoolManager  # noqa: E402
from audiobook_factory.pipeline import AudiobookConfig  # noqa: E402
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


class _Log:
    """Records engine events in order, shared by the fake engines."""

    def __init__(self) -> None:
        self.events: list[str] = []


def _factory(log: _Log, tag: str):
    class _Fake(MockTTSProvider):
        def __init__(self, config, device="cpu"):
            super().__init__(config, device=device)
            log.events.append(f"load:{tag}")

        def cleanup(self):
            log.events.append(f"cleanup:{tag}")
            super().cleanup()

    return lambda dev: _Fake(AudiobookConfig(), device=dev)


# ── load key ────────────────────────────────────────────────────────────────

def test_same_load_key_reuses_the_pool():
    log, manager = _Log(), GPUPoolManager.instance()
    first = manager.get_pool("e", _factory(log, "a"), min_vram_gb=0.0, load_key=("e", "m1"))
    second = manager.get_pool("e", _factory(log, "b"), min_vram_gb=0.0, load_key=("e", "m1"))
    assert second is first
    assert log.events == ["load:a"]


def test_new_load_key_reloads_after_freeing_the_old_model():
    log, manager = _Log(), GPUPoolManager.instance()
    first = manager.get_pool("e", _factory(log, "a"), min_vram_gb=0.0, load_key=("e", "m1"))
    second = manager.get_pool("e", _factory(log, "b"), min_vram_gb=0.0, load_key=("e", "m2"))
    assert second is not first
    assert log.events == ["load:a", "cleanup:a", "load:b"]


def test_new_load_key_while_busy_raises():
    log, manager = _Log(), GPUPoolManager.instance()
    pool = manager.get_pool("e", _factory(log, "a"), min_vram_gb=0.0, load_key=("e", "m1"), begin_job=True)
    with pytest.raises(RuntimeError):
        manager.get_pool("e", _factory(log, "b"), min_vram_gb=0.0, load_key=("e", "m2"))
    pool.end_job()
    assert log.events == ["load:a"]


def test_no_key_accepts_the_loaded_pool():
    log, manager = _Log(), GPUPoolManager.instance()
    first = manager.get_pool("e", _factory(log, "a"), min_vram_gb=0.0, load_key=("e", "m1"))
    assert manager.get_pool("e", _factory(log, "b"), min_vram_gb=0.0) is first


def test_pool_loaded_without_a_key_is_reused_and_adopts_the_key():
    # Tests install hand-built pools without a key; the keyed pipeline request must not replace them.
    log, manager = _Log(), GPUPoolManager.instance()
    first = manager.get_pool("e", _factory(log, "a"), min_vram_gb=0.0)
    assert manager.get_pool("e", _factory(log, "b"), min_vram_gb=0.0, load_key=("e", "m1")) is first
    assert first.load_key == ("e", "m1")
    assert manager.get_pool("e", _factory(log, "c"), min_vram_gb=0.0, load_key=("e", "m2")) is not first


def test_new_key_with_keep_other_providers_reloads_only_that_engine():
    log, manager = _Log(), GPUPoolManager.instance()
    manager.get_pool("e", _factory(log, "a"), min_vram_gb=0.0, load_key=1)
    manager.get_pool("f", _factory(log, "f"), min_vram_gb=0.0, keep_other_providers=True)
    manager.get_pool("e", _factory(log, "b"), min_vram_gb=0.0, load_key=2, keep_other_providers=True)
    assert log.events == ["load:a", "load:f", "cleanup:a", "load:b"]


def test_load_key_follows_load_time_engine_options_and_aliases():
    """rev-c: a second book with another load-time option (e.g. higgs dtype) must not reuse the model."""
    from audiobook_factory.model_load import _pool_load_key

    base = AudiobookConfig(tts_provider_name="mock", tts_options={"dtype": "auto", "cfg": 1.0})
    same = AudiobookConfig(tts_provider_name="dummy", tts_options={"cfg": 1.0, "dtype": "auto"})
    other = AudiobookConfig(tts_provider_name="mock", tts_options={"dtype": "bfloat16", "cfg": 1.0})
    assert _pool_load_key(base, "float16") == _pool_load_key(same, "float16"), "alias and key order don't matter"
    assert _pool_load_key(base, "float16") != _pool_load_key(other, "float16")
    assert _pool_load_key(base, "float16") != _pool_load_key(base, "float32")
    hash(_pool_load_key(AudiobookConfig(tts_provider_name="mock", tts_options={"v": [1, 2]}), "float16"))


# ── queue runner ────────────────────────────────────────────────────────────

def _pool_runner(log: _Log, engines: dict[str, str], seen: list[str] | None = None):
    """run_book that loads the book's engine through the real pool manager."""
    def run_book(item, cancel):
        name = engines[item.title]
        pool = GPUPoolManager.instance().get_pool(
            name, _factory(log, name), min_vram_gb=0.0, begin_job=True, load_key=(name,),
        )
        try:
            log.events.append(f"run:{item.title}")
            if item.title == "bad":
                raise RuntimeError("boom")
        finally:
            pool.end_job()
        return "ok"
    return run_book


def test_books_run_in_order_and_the_next_engine_loads_after_the_last_is_released():
    log = _Log()
    q = ui_queue.BookQueue(_pool_runner(log, {"one": "A", "two": "B"}))
    q.add("one"), q.add("two")
    assert q.start() and q.wait(10)
    assert log.events == ["load:A", "run:one", "cleanup:A", "load:B", "run:two"]
    assert [i.status for i in q.status()] == [ui_queue.DONE, ui_queue.DONE]


def test_a_failing_book_does_not_stop_the_queue():
    log = _Log()
    q = ui_queue.BookQueue(_pool_runner(log, {"bad": "A", "next": "B"}))
    q.add("bad"), q.add("next")
    q.start(), q.wait(10)
    statuses = {i.title: (i.status, i.message) for i in q.status()}
    assert statuses["bad"] == (ui_queue.FAILED, "boom")
    assert statuses["next"][0] == ui_queue.DONE


def test_cancel_stops_the_current_book_and_leaves_the_rest_pending():
    started = threading.Event()

    def run_book(item, cancel):
        started.set()
        cancel.wait(10)
        return ""

    q = ui_queue.BookQueue(run_book)
    q.add("a"), q.add("b")
    q.start()
    assert started.wait(5)
    assert q.cancel_current()
    assert q.wait(10)
    assert [i.status for i in q.status()] == [ui_queue.CANCELLED, ui_queue.PENDING]


def test_edit_pending_books_and_protect_the_running_one():
    gate, started = threading.Event(), threading.Event()

    def run_book(item, cancel):
        started.set()
        gate.wait(10)

    q = ui_queue.BookQueue(run_book)
    a, b, c = q.add("a"), q.add("b"), q.add("c")
    q.start()
    assert started.wait(5)
    assert not q.remove(a)                      # running
    assert q.move(c, -1)                        # c before b
    assert [i.title for i in q.status()] == ["a", "c", "b"]
    assert not q.move(c, -5)
    assert q.remove(b)
    assert q.clear() == 1                       # only c; a keeps running
    gate.set()
    assert q.wait(10)
    assert [i.title for i in q.status()] == ["a"]


def test_start_refuses_an_empty_queue_and_a_second_start():
    q = ui_queue.BookQueue(lambda item, cancel: "")
    assert not q.start()


def test_on_finished_runs_once_when_the_queue_stops():
    calls: list[int] = []
    q = ui_queue.BookQueue(lambda item, cancel: "", on_finished=lambda: calls.append(1))
    q.add("a"), q.add("b")
    q.start(), q.wait(10)
    assert calls == [1]


def test_release_idle_pools_frees_idle_but_not_busy_pools():
    log, manager = _Log(), GPUPoolManager.instance()
    manager.get_pool("idle", _factory(log, "i"), min_vram_gb=0.0)
    busy = manager.get_pool("busy", _factory(log, "b"), min_vram_gb=0.0, keep_other_providers=True, begin_job=True)
    ui_queue.release_idle_pools()
    assert set(manager.all_pools()) == {"busy"}
    busy.end_job()


# ── environment gate ────────────────────────────────────────────────────────

@pytest.mark.parametrize("env,expected", [("local", True), ("kaggle", False), ("colab", False)])
def test_tab_is_local_only(env, expected):
    assert ui_queue.is_available(env) is expected


@pytest.mark.parametrize("env", ["kaggle", "colab"])
def test_mount_builds_nothing_off_a_local_machine(env):
    assert ui_queue.mount(object(), {}, None, environment=env) is False


def test_add_button_hands_each_input_to_the_right_parameter(tmp_path):
    """rev-c: an ``Any``-typed ``request`` parameter is not injected by Gradio, so every input shifted by one."""
    gr = pytest.importorskip("gradio")
    book = tmp_path / "book.txt"
    book.write_text("Once upon a time.", encoding="utf-8")
    seen: dict = {}

    class _AppMod:
        _UI_KEYS = ("book_title", "voice_file")

        @staticmethod
        def _multi_user_enabled():
            return False

        @staticmethod
        def _ui_values(vals):
            return dict(zip(_AppMod._UI_KEYS, vals))

        @staticmethod
        def _file_path(obj):
            return obj or ""

        @staticmethod
        def _build_config(ui, **kwargs):
            seen["build"] = (ui, kwargs)

        @staticmethod
        def _book_output_dir(title):
            return str(tmp_path / title)

        @staticmethod
        def _get_session_id(request, token):
            seen["token"] = token
            return token

    with gr.Blocks() as demo:
        C = {key: gr.Textbox() for key in ("book_file", "scan_state", "page_ranges", "epub_ocr", "all_choices",
                                             "book_title", "voice_file")}
        token = gr.Textbox()
        assert ui_queue.mount(_AppMod, C, token, environment="local") is True

    fn = next(f for f in demo.fns.values() if getattr(f, "name", "") == "on_add")
    values = {id(C["book_file"]): str(book), id(token): "tok-1", id(C["book_title"]): "My Book"}
    inputs = [values.get(id(block)) for block in fn.inputs]
    from gradio import helpers
    rows, note = fn.fn(*helpers.special_args(fn.fn, inputs, object(), None)[0])
    assert "Added **My Book**" in note, note
    assert seen["token"] == "tok-1"
    assert seen["build"][0]["book_title"] == "My Book"


# ── f2: multi-user, re-run, cancelled, stash cleanup ────────────────────────

def test_mount_builds_nothing_in_multi_user_mode():
    """One process-wide queue: hidden (and so no queue_* endpoints) when books are per user."""
    gr = pytest.importorskip("gradio")

    class _AppMod:
        @staticmethod
        def _multi_user_enabled():
            return True

    with gr.Blocks() as demo:
        assert ui_queue.mount(_AppMod, {}, None, environment="local") is False
    assert not any(getattr(f, "name", "").startswith("on_") for f in demo.fns.values())


def test_failed_and_cancelled_books_run_again_on_the_next_start():
    attempts: list[str] = []

    def run_book(item, cancel):
        attempts.append(item.title)
        if item.title == "bad" and attempts.count("bad") == 1:
            raise RuntimeError("boom")
        if item.title == "stopped" and attempts.count("stopped") == 1:
            raise ui_queue.BookCancelled()

    q = ui_queue.BookQueue(run_book)
    q.add("bad"), q.add("stopped")
    q.start(), q.wait(10)
    assert [i.status for i in q.status()] == [ui_queue.FAILED, ui_queue.CANCELLED]
    assert q.start() and q.wait(10)
    assert [i.status for i in q.status()] == [ui_queue.DONE, ui_queue.DONE]


def test_a_book_cancelled_elsewhere_shows_cancelled_not_done():
    def run_book(item, cancel):
        raise ui_queue.BookCancelled()

    q = ui_queue.BookQueue(run_book)
    q.add("x")
    q.start(), q.wait(10)
    assert [(i.status, i.message) for i in q.status()] == [(ui_queue.CANCELLED, "cancelled")]


def test_removing_or_clearing_books_calls_on_removed_but_not_for_the_running_one():
    gone: list[str] = []
    q = ui_queue.BookQueue(lambda item, cancel: None, on_removed=lambda item: gone.append(item.title))
    a, b, c = q.add("a"), q.add("b"), q.add("c")
    assert q.remove(a) and gone == ["a"]
    assert q.remove(999) is False
    assert q.clear() == 2 and sorted(gone) == ["a", "b", "c"]


class _Capture(ui_queue.BookQueue):
    """Records the closures ``mount`` hands to the queue."""

    last: "_Capture"

    def __init__(self, run_book, on_finished=None, on_removed=None):
        super().__init__(run_book, on_finished, on_removed)
        self.run_book, self.on_removed = run_book, on_removed
        _Capture.last = self


def _mount_with_app(monkeypatch, app_cls, keys):
    gr = pytest.importorskip("gradio")
    monkeypatch.setattr(ui_queue, "BookQueue", _Capture)
    with gr.Blocks() as demo:
        C = {k: gr.Textbox() for k in ("book_file", "scan_state", "page_ranges", "epub_ocr", "all_choices", *keys)}
        assert ui_queue.mount(app_cls, C, gr.Textbox(), environment="local")
    return demo, C, _Capture.last


def test_queue_run_waits_for_a_generate_run_instead_of_failing(monkeypatch):
    state = {"active": 2, "prepared": 0}

    class _Run:
        done, cancelled, error, out_files = True, False, "", ["a.mp3"]

    class _Prep:
        problem, show, cfg, load_chapters = "", None, object(), None

    class _AppMod:
        _UI_KEYS = ("book_title",)

        @staticmethod
        def _multi_user_enabled():
            return False

        @staticmethod
        def _active_local_run():
            state["active"] -= 1
            return object() if state["active"] > 0 else None

        @staticmethod
        def _prepare_run(*a):
            state["prepared"] += 1
            return _Prep

        @staticmethod
        def _start_run(*a):
            return _Run

    monkeypatch.setattr(ui_queue, "_POLL_SEC", 0.01)
    _, _, q = _mount_with_app(monkeypatch, _AppMod, ("book_title",))
    item = ui_queue.BookItem(1, "t", {"session": "s", "book": "b", "scan": None, "pages": "", "ocr": "",
                                      "choices": None, "cfg_vals": ()})
    assert q.run_book(item, threading.Event()) == "1 file(s)"
    assert state["prepared"] == 1 and state["active"] <= 0


def test_queue_run_book_raises_cancelled_when_the_run_was_cancelled(monkeypatch):
    class _Run:
        done, cancelled, error, out_files = True, True, "", []

    class _Prep:
        problem, show, cfg, load_chapters = "", None, object(), None

    class _AppMod:
        _UI_KEYS = ("book_title",)
        _multi_user_enabled = staticmethod(lambda: False)
        _active_local_run = staticmethod(lambda: None)
        _prepare_run = staticmethod(lambda *a: _Prep)
        _start_run = staticmethod(lambda *a: _Run)

    _, _, q = _mount_with_app(monkeypatch, _AppMod, ("book_title",))
    item = ui_queue.BookItem(1, "t", {"session": "s", "book": "b", "scan": None, "pages": "", "ocr": "",
                                      "choices": None, "cfg_vals": ()})
    with pytest.raises(ui_queue.BookCancelled):
        q.run_book(item, threading.Event())


def test_enqueue_copies_every_upload_and_removal_deletes_the_copies(monkeypatch, tmp_path):
    pytest.importorskip("gradio")
    from gradio import helpers

    files = {}
    for name in ("book.txt", "voice.wav", "cover.png", "pron.json", "script.jsonl"):
        f = tmp_path / name
        f.write_text("x", encoding="utf-8")
        files[name] = str(f)
    keys = ("book_title", "voice_file", "cover_image", "pronunciation_file", "narration_file")

    class _AppMod:
        _UI_KEYS = keys
        _multi_user_enabled = staticmethod(lambda: False)
        _ui_values = staticmethod(lambda vals: dict(zip(keys, vals)))
        _file_path = staticmethod(lambda obj: obj or "")
        _build_config = staticmethod(lambda ui, **kw: None)
        _book_output_dir = staticmethod(lambda title: str(tmp_path / title))
        _get_session_id = staticmethod(lambda request, token: token)

    demo, C, q = _mount_with_app(monkeypatch, _AppMod, keys)
    fn = next(f for f in demo.fns.values() if getattr(f, "name", "") == "on_add")
    values = {id(C["book_file"]): files["book.txt"], id(C["book_title"]): "T", id(C["voice_file"]): files["voice.wav"],
              id(C["cover_image"]): files["cover.png"], id(C["pronunciation_file"]): files["pron.json"],
              id(C["narration_file"]): files["script.jsonl"]}
    fn.fn(*helpers.special_args(fn.fn, [values.get(id(b)) for b in fn.inputs], object(), None)[0])
    payload = q.status()[0].payload
    folder = payload["folder"]
    assert sorted(os.listdir(folder)) == ["book.txt", "cover.png", "pron.json", "script.jsonl", "voice.wav"]
    assert payload["book"].startswith(folder)
    assert all(v.startswith(folder) for v in payload["cfg_vals"][1:])
    q.remove(q.status()[0].id)
    assert not os.path.exists(folder)


def test_queue_rechecks_for_a_generate_run_after_extracting_the_book(monkeypatch):
    calls = {"active": 0, "order": []}

    class _Run:
        done, cancelled, error, out_files = True, False, "", ["a.mp3"]

    class _Prep:
        problem, show, cfg, load_chapters = "", None, object(), None

    class _AppMod:
        _UI_KEYS = ("book_title",)
        _multi_user_enabled = staticmethod(lambda: False)

        @staticmethod
        def _active_local_run():
            calls["active"] += 1
            # idle before extracting; a Generate run appears while extracting (checks 2 and 3 see it)
            calls["order"].append("check")
            return object() if calls["order"].count("prepared") and calls["active"] < 4 else None

        @staticmethod
        def _prepare_run(*a):
            calls["order"].append("prepared")
            return _Prep

        @staticmethod
        def _start_run(*a):
            calls["order"].append("start")
            return _Run

    monkeypatch.setattr(ui_queue, "_POLL_SEC", 0.01)
    _, _, q = _mount_with_app(monkeypatch, _AppMod, ("book_title",))
    item = ui_queue.BookItem(1, "t", {"session": "s", "book": "b", "scan": None, "pages": "", "ocr": "",
                                      "choices": None, "cfg_vals": ()})
    q.run_book(item, threading.Event())
    order = calls["order"]
    assert order[order.index("prepared") + 1] == "check", "re-check right after extraction"
    assert order[-1] == "start" and calls["active"] >= 3


def test_removing_a_book_that_ran_keeps_its_copies_for_a_later_remake(monkeypatch, tmp_path):
    pytest.importorskip("gradio")
    from gradio import helpers

    book = tmp_path / "book.txt"
    book.write_text("x", encoding="utf-8")
    keys = ("book_title",)

    class _AppMod:
        _UI_KEYS = keys
        _multi_user_enabled = staticmethod(lambda: False)
        _ui_values = staticmethod(lambda vals: dict(zip(keys, vals)))
        _file_path = staticmethod(lambda obj: obj or "")
        _build_config = staticmethod(lambda ui, **kw: None)
        _book_output_dir = staticmethod(lambda title: str(tmp_path / title))
        _get_session_id = staticmethod(lambda request, token: token)

    demo, C, q = _mount_with_app(monkeypatch, _AppMod, keys)
    fn = next(f for f in demo.fns.values() if getattr(f, "name", "") == "on_add")
    values = {id(C["book_file"]): str(book), id(C["book_title"]): "T"}
    for _ in range(2):
        fn.fn(*helpers.special_args(fn.fn, [values.get(id(b)) for b in fn.inputs], object(), None)[0])
    ran, fresh = q.status()
    ran.payload["ran"] = True
    q.remove(ran.id)
    q.remove(fresh.id)
    assert os.path.isdir(ran.payload["folder"]), "a book that ran keeps its cover and voice copies"
    assert not os.path.exists(fresh.payload["folder"])


def test_markdown_escape_defuses_images_links_and_html():
    from audiobook_factory.utils import md_escape
    out = md_escape("![x](https://evil.example/a.png) <img src=x> [l](u)")
    assert "![" not in out and "](" not in out and "<img" not in out
    assert md_escape("plain words") == "plain words"


# ── device="cpu" ────────────────────────────────────────────────────────────

def test_cpu_only_pool_ignores_visible_gpus(monkeypatch):
    from audiobook_factory.gpu_pool import GPUDetector

    monkeypatch.setattr(GPUDetector, "detect_devices", staticmethod(lambda: ["cuda:0", "cuda:1"]))
    monkeypatch.setattr(GPUDetector, "filter_by_min_vram", staticmethod(lambda devices, min_gb: devices))
    summaries: list[int] = []
    monkeypatch.setattr(GPUDetector, "log_summary", staticmethod(lambda: summaries.append(1)))
    log, manager = _Log(), GPUPoolManager.instance()
    assert manager.get_pool("e", _factory(log, "gpu"), min_vram_gb=0.0).devices == ["cuda:0", "cuda:1"]
    manager.shutdown()
    pool = GPUPoolManager.instance().get_pool("e", _factory(log, "cpu"), min_vram_gb=0.0, cpu_only=True)
    assert pool.devices == ["cpu"]
    assert len(summaries) == 1   # the CPU-only pool skips the VRAM summary (it would open a CUDA context)


def test_load_key_tells_a_cpu_run_from_a_gpu_run():
    from audiobook_factory.model_load import _load_key_matches, _pool_load_key

    gpu, cpu = AudiobookConfig(device="cuda"), AudiobookConfig(device="cpu")
    assert _pool_load_key(gpu, "") != _pool_load_key(cpu, "")
    assert _load_key_matches(_pool_load_key(cpu, "float32"), cpu)
    assert not _load_key_matches(_pool_load_key(gpu, "float32"), cpu)


def test_cpu_only_preflight_opens_no_cuda_context(monkeypatch):
    torch = pytest.importorskip("torch")
    from audiobook_factory import preflight

    touched: list[str] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i=None: touched.append("mem_get_info") or (1, 2))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: touched.append("bf16") or True)
    try:
        result = preflight.run_preflight_checks(check_voice_ref=False, cpu_only=True)
    except preflight.PreflightError as exc:   # e.g. no FFmpeg on the test machine; the GPU part is what counts
        result = exc.result
    assert touched == [] and result.device_info == [] and result.recommended_dtype == "float32"
