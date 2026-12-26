"""Take editor end to end on CPU: make takes of one chunk, listen, use one, resume.

Mock provider whose every call sounds different (same length and loudness), the real ``run_pipeline``
and the real Gradio callbacks and app hook (``run_manager._remake_chunks``).
"""
from __future__ import annotations

import json
import os
import shutil

import numpy as np
import pytest
import soundfile as sf

import ui_chunk_editor
from audiobook_factory import chunk_store
from audiobook_factory.gpu_pool import GPUPoolManager, ProviderPool
from audiobook_factory.narration_book import book_rows
from tests.unit.test_chunk_editor import (
    _Provider, _TEXT, _bytes, _cache, _chapter, _config, _progress, _run,
)

gr = pytest.importorskip("gradio")


class _Varying(_Provider):
    """Each spoken text comes out at another pitch, so takes can be told apart."""

    def _generate_synthetic_waveform(self, text, sample_rate=24000):
        signal, duration = super()._generate_synthetic_waveform(text, sample_rate)
        self.spoken = getattr(self, "spoken", [])
        self.spoken.append(text)
        self.calls = getattr(self, "calls", 0) + 1  # never reset, so no two calls sound alike
        tone = 0.2 * np.sin(2 * np.pi * (150 + 40 * self.calls) * np.arange(len(signal)) / sample_rate)
        return tone.astype(np.float32), duration


@pytest.fixture(autouse=True)
def _fresh_pool():
    GPUPoolManager.instance().shutdown()
    yield
    GPUPoolManager.instance().shutdown()


@pytest.fixture
def book(tmp_path):
    out = str(tmp_path / "TakeBook")
    os.makedirs(out)
    return out


def _install(cfg) -> _Varying:
    pool = ProviderPool(lambda dev: _Varying(cfg, device=dev), ["cpu"], "mock")
    GPUPoolManager.instance()._pools["mock"] = pool
    return pool.get_provider_for_device("cpu")


def _page(book, monkeypatch, demos=None):
    """The tab's callbacks, wired to the app's real remake hook run in this thread."""
    from ui import api_client, run_manager

    monkeypatch.setattr(api_client, "is_api_healthy", lambda: False)
    monkeypatch.setattr(run_manager.sessions, "_owns_progress", lambda *a: True)
    monkeypatch.setattr(run_manager, "_active_local_run", lambda: None)
    monkeypatch.setattr(run_manager, "_start_run", lambda cfg, owner, load: _run(cfg, [_chapter(1)]))
    hooks = ui_chunk_editor.Hooks(os.path.dirname(book), lambda _d: False, run_manager._remake_chunks)
    with gr.Blocks() as demo:
        ui_chunk_editor.build(hooks)
    if demos is not None:
        demos.append(demo)
    return {fn.name: fn.fn for fn in demo.fns.values()}


def _chapter_audio(path):
    return sf.read(path, dtype="float32")[0]


def _make_and_use(book, cfg, provider, files, monkeypatch):
    """Makes 3 takes of chunk 1, uses take 2, and checks nothing else moved."""
    name, page = os.path.basename(book), _page(book, monkeypatch)
    before = [_bytes(book, i) for i in range(3)]
    original = _chapter_audio(files[0])
    provider.texts.clear()
    provider.spoken = []

    assert "Remaking started" in page["on_make"](None, name, 1, 1, 3)
    assert len(provider.spoken) == 2 and provider.texts == [], "only takes 2 and 3 of one chunk are spoken"
    assert [_bytes(book, i) for i in (0, 2)] == [before[0], before[2]]
    assert chunk_store.take_in_book(_cache(book), 1, 1) == 1, "making takes does not change the book"
    np.testing.assert_allclose(_chapter_audio(files[0]), original, atol=1e-3)

    update, player = page["on_takes"](name, 1, 1)
    labels = [label for label, _ in update["choices"]]
    assert player is None and [v for _, v in update["choices"]] == [1, 2, 3]
    assert "in the book now" in labels[0] and " s" in labels[0] and "in the book now" not in labels[1]
    second = page["on_take"](name, 1, 1, 2)
    assert ".temp_chunks" not in second and os.path.isfile(second)

    provider.spoken = []
    message = page["on_use"](None, name, 1, 1, 2)
    assert message.startswith("Take 2 is now") and provider.spoken == []
    assert chunk_store.take_in_book(_cache(book), 1, 1) == 2
    assert [_bytes(book, i) for i in (0, 2)] == [before[0], before[2]]
    changed = _chapter_audio(files[0])
    assert len(changed) == len(original)
    differs = np.flatnonzero(np.abs(changed - original) > 0.02)
    edge = int(len(original) * 0.2)
    assert differs.size and differs.min() > edge and differs.max() < len(original) - edge, "only the middle changed"
    return _bytes(book, 1)


class TestClassicBook:

    def test_make_takes_use_one_and_resume_keeps_it(self, book, monkeypatch):
        cfg = _config(book)
        provider = _install(cfg)
        files, _ = _run(cfg, [_chapter(1)])
        chosen = _make_and_use(book, cfg, provider, files, monkeypatch)

        provider.spoken = []
        os.remove(files[0])  # a rerun that has to rebuild the chapter
        _run(_config(book), [_chapter(1)])
        assert provider.spoken == [] and _bytes(book, 1) == chosen
        saved = _progress(book)
        assert saved["settings"]["redo_takes"] == 0 and saved["settings"]["redo_chunks"] == {}

    def test_asking_again_speaks_only_the_missing_take(self, book, monkeypatch):
        cfg = _config(book)
        provider = _install(cfg)
        _run(cfg, [_chapter(1)])
        name, page = os.path.basename(book), _page(book, monkeypatch)
        page["on_make"](None, name, 1, 1, 2)
        second = open(chunk_store.take_path(_cache(book), 1, 2), "rb").read()
        provider.spoken = []
        page["on_make"](None, name, 1, 1, 3)
        assert len(provider.spoken) == 1
        assert open(chunk_store.take_path(_cache(book), 1, 2), "rb").read() == second
        assert "already has 3 takes" in page["on_make"](None, name, 1, 1, 3) and len(provider.spoken) == 1

    def test_remaking_the_chunk_replaces_its_takes(self, book, monkeypatch):
        cfg = _config(book)
        _install(cfg)
        _run(cfg, [_chapter(1)])
        name, page = os.path.basename(book), _page(book, monkeypatch)
        page["on_make"](None, name, 1, 1, 2)
        page["on_make"](None, name, 1, 0, 2)
        page["on_remake"](None, name, 1, 1, "Other words now.")
        assert chunk_store.list_takes(_cache(book), 1, 1) == []
        assert len(chunk_store.list_takes(_cache(book), 1, 0)) == 2

    def test_changed_words_drop_the_takes_of_the_old_words(self, book, monkeypatch):
        cfg = _config(book)
        _install(cfg)
        _run(cfg, [_chapter(1)])
        _page(book, monkeypatch)["on_make"](None, os.path.basename(book), 1, 1, 2)
        data = _progress(book)
        data["chapters"][0]["status"] = "pending"  # an unfinished chapter is resumed from its kept chunks
        with open(os.path.join(book, "generation_progress.json"), "w", encoding="utf-8") as fh:
            json.dump(data, fh)
        _run(cfg, [_chapter(1, _TEXT.replace("closes the chapter", "ends the chapter"))])
        assert chunk_store.list_takes(_cache(book), 1, 1) == []

    def test_using_a_take_clears_the_chunks_flag_so_redo_flagged_keeps_it(self, book, monkeypatch):
        cfg = _config(book)
        _install(cfg)
        _run(cfg, [_chapter(1)])
        name, page = os.path.basename(book), _page(book, monkeypatch)
        page["on_make"](None, name, 1, 1, 2)
        data = _progress(book)
        data["chapters"][0]["flagged_chunks"] = [{"chunk": 1, "reason": "too long"}]
        with open(os.path.join(book, "generation_progress.json"), "w", encoding="utf-8") as fh:
            json.dump(data, fh)
        page["on_use"](None, name, 1, 1, 2)
        assert _progress(book)["chapters"][0]["flagged_chunks"] == []

    def test_voice_design_and_a_running_book_are_refused_in_plain_words(self, book):
        cfg = _config(book, tts_model_name="Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign")
        _install(cfg)
        _run(cfg, [_chapter(1)])
        name = os.path.basename(book)
        idle = ui_chunk_editor.Hooks(os.path.dirname(book), lambda _d: False, lambda *a: pytest.fail("no run"))
        with pytest.raises(ValueError, match="Use a fixed voice or clone for multiple takes"):
            ui_chunk_editor.make_takes(idle, name, 1, 1, 2)
        busy = ui_chunk_editor.Hooks(os.path.dirname(book), lambda _d: True, lambda *a: "")
        for action in (ui_chunk_editor.make_takes, ui_chunk_editor.use_take):
            with pytest.raises(chunk_store.EditRefused):
                action(busy, name, 1, 1, 2)

    def test_old_book_without_takes_lists_none_and_a_gone_take_is_refused(self, book):
        cfg = _config(book)
        _install(cfg)
        _run(cfg, [_chapter(1)])
        hooks = ui_chunk_editor.Hooks(
            os.path.dirname(book), lambda _d: False, lambda _d, _m, _r, _t, before: before() or "",
        )
        name = os.path.basename(book)
        assert ui_chunk_editor.take_choices(hooks, name, 1, 1) == []
        assert ui_chunk_editor.take_audio(hooks, name, 1, 1, 2) == ""
        with pytest.raises(ValueError, match="not there"):
            ui_chunk_editor.use_take(hooks, name, 1, 1, 2)
        shutil.rmtree(os.path.join(book, ".temp_chunks"))
        assert ui_chunk_editor.take_choices(hooks, name, 1, 1) == []


    @pytest.mark.parametrize("why", ["not finished", "being generated", "another session"])
    def test_a_take_is_not_used_when_the_chapter_cannot_be_rebuilt(self, book, monkeypatch, why):
        from ui import run_manager

        cfg = _config(book)
        _install(cfg)
        _run(cfg, [_chapter(1)])
        name, page = os.path.basename(book), _page(book, monkeypatch)
        page["on_make"](None, name, 1, 1, 2)
        before = _bytes(book, 1)
        if why == "not finished":
            data = _progress(book)
            data["chapters"].append({"num": 2, "status": "pending"})
            with open(os.path.join(book, "generation_progress.json"), "w", encoding="utf-8") as fh:
                json.dump(data, fh)
        elif why == "being generated":
            monkeypatch.setattr(run_manager, "_active_local_run", lambda: object())
        else:
            monkeypatch.setattr(run_manager.sessions, "_owns_progress", lambda *a: False)

        message = page["on_use"](None, name, 1, 1, 2)

        assert why in message and "not changed" in message and "is now" not in message
        assert _bytes(book, 1) == before and chunk_store.take_in_book(_cache(book), 1, 1) == 1

    def test_only_choosing_a_chunk_loads_the_text_box(self, book, monkeypatch):
        demos = []
        _page(book, monkeypatch, demos)
        box = next(b for b in demos[0].blocks.values() if getattr(b, "label", "") == "Text spoken for this chunk")

        writers = [fn.name for fn in demos[0].fns.values() if box in fn.outputs]

        assert writers == ["on_chunk"], "Refresh and Use this take must not replace unsaved text"


class TestReviewedScript:

    @pytest.mark.parametrize("row_takes", [1, 2])
    def test_make_takes_use_one_and_resume_with_the_same_script_keeps_it(self, book, monkeypatch, row_takes):
        rows = book_rows([(1, _chapter(1))])
        rows[1]["takes"] = row_takes
        cfg = _config(book, narration_script=rows)
        provider = _install(cfg)
        files, _ = _run(cfg, [_chapter(1)])
        name, page = os.path.basename(book), _page(book, monkeypatch)
        before = [_bytes(book, i) for i in range(3)]
        provider.spoken = []

        page["on_make"](None, name, 1, 1, 3)
        assert len(provider.spoken) == 3 - row_takes
        assert [_bytes(book, i) for i in range(3)] == before
        other = next(t for t in (1, 2, 3) if t != chunk_store.take_in_book(_cache(book), 1, 1))
        provider.spoken = []
        page["on_use"](None, name, 1, 1, other)
        chosen = _bytes(book, 1)
        assert chosen != before[1] and [_bytes(book, 0), _bytes(book, 2)] == [before[0], before[2]]

        os.remove(files[0])
        _run(_config(book, narration_script=rows), [_chapter(1)])
        assert provider.spoken == [] and _bytes(book, 1) == chosen
        assert chunk_store.take_in_book(_cache(book), 1, 1) == other
