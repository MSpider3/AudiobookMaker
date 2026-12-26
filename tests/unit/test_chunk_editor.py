"""Chunk editor end to end on CPU: edit -> remake -> chapter rebuilt, other chunks untouched.

Mock provider, no models. The same ``run_pipeline`` path the app uses for "remake", driven by ``redo_chunks``.
"""
from __future__ import annotations

import json
import os
import queue
import shutil
import sys
import tempfile

import numpy as np
import pytest
import soundfile as sf

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import ui_chunk_editor
from audiobook_factory import chunk_store
from audiobook_factory.gpu_pool import GPUPoolManager, ProviderPool
from audiobook_factory.pipeline import AudiobookConfig, _reconcile_chapter_entries, run_pipeline
from audiobook_factory.text_extractor import ExtractedChapter
from tests.fixtures.mock_provider import MockTTSProvider

_VOICE = os.path.join(_ROOT, "tests", "fixtures", "audio", "synthetic_voice_reference.wav")
_BAD = "zanzibar"
_TEXT = "\n\n".join([
    "The first paragraph is calm and entirely ordinary.",
    "The second paragraph is the one the narrator will get wrong today.",
    "The third paragraph closes the chapter quietly.",
])
_NEW = "The second paragraph is now short."


class _Provider(MockTTSProvider):
    """Records every text; runs eight times too long on texts containing ``_BAD`` while ``broken``."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.broken = False
        self.texts: list[str] = []

    def _generate_synthetic_waveform(self, text, sample_rate=24000):
        signal, duration = super()._generate_synthetic_waveform(text, sample_rate)
        if self.broken and _BAD in text:
            return np.tile(signal, 8), duration * 8
        return signal, duration

    def synthesize_batch(self, texts, voice_ref, *, return_bytes=True):
        self.texts.extend(texts)
        return super().synthesize_batch(texts, voice_ref, return_bytes=return_bytes)


def _config(out_dir: str, **overrides) -> AudiobookConfig:
    settings = dict(
        book_title="EditBook", voice_file=_VOICE, output_dir=out_dir, output_format="wav",
        tts_provider_name="mock", export_lrc=False, max_chapter_retries=0, retry_failed_at_end=False,
        verify_chunks="duration", verify_max_retries=1,
    )
    settings.update(overrides)
    return AudiobookConfig(**settings)


def _chapter(num: int, text: str = _TEXT) -> ExtractedChapter:
    return ExtractedChapter(num=num, title=f"Part {num}", text=text, sentences=[])


def _run(cfg, chapters):
    log_q: queue.Queue = queue.Queue()
    files = run_pipeline(cfg, chapters, log_q, queue.Queue())
    logs = []
    while not log_q.empty():
        logs.append(log_q.get())
    return files, logs


def _install(cfg) -> _Provider:
    pool = ProviderPool(lambda dev: _Provider(cfg, device=dev), ["cpu"], "mock")
    GPUPoolManager.instance()._pools["mock"] = pool
    return pool.get_provider_for_device("cpu")


def _prog_path(out: str) -> str:
    return os.path.join(out, "generation_progress.json")


def _progress(out: str) -> dict:
    with open(_prog_path(out), encoding="utf-8") as fh:
        return json.load(fh)


def _cache(out: str, num: int = 1) -> str:
    return os.path.join(out, ".temp_chunks", f"abm_ch{num:03d}")


def _bytes(out: str, i: int, num: int = 1, ext: str = "flac") -> bytes:
    with open(os.path.join(_cache(out, num), f"chunk_ch_{num}_{i}.{ext}"), "rb") as fh:
        return fh.read()


def _edit(out: str, cfg: AudiobookConfig, index: int, text: str, num: int = 1) -> None:
    entry = next(e for e in _progress(out)["chapters"] if e["num"] == num)
    planned = next(c.planned for c in chunk_store.list_chunks(cfg, entry) if c.index == index)
    chunk_store.save_edit(_prog_path(out), num, index, planned, text, max_len=cfg.max_len, pause=float(cfg.pause))


@pytest.fixture(autouse=True)
def _fresh_pool():
    GPUPoolManager.instance().shutdown()
    yield
    GPUPoolManager.instance().shutdown()


@pytest.fixture
def book(tmp_path):
    out = str(tmp_path / "EditBook")
    os.makedirs(out)
    return out


class TestEditThenRemake:

    def test_only_the_edited_chunk_is_remade_and_the_others_are_byte_identical(self, book):
        cfg = _config(book)
        provider = _install(cfg)
        files, _ = _run(cfg, [_chapter(1)])
        before = [_bytes(book, i) for i in range(3)]
        key_before = open(os.path.join(_cache(book), "chunk_cache.key")).read()
        duration_before = sf.info(files[0]).duration
        provider.texts.clear()

        _edit(book, cfg, 1, _NEW)
        redone, logs = _run(_config(book, redo_chunks={1: [1]}), [_chapter(1)])

        assert redone == files and provider.texts == [_NEW]
        assert _bytes(book, 0) == before[0] and _bytes(book, 2) == before[2]
        assert _bytes(book, 1) != before[1]
        assert open(os.path.join(_cache(book), "chunk_cache.key")).read() == key_before, "an edit must not change the cache key"
        assert sf.info(redone[0]).duration < duration_before, "the chapter was rebuilt with the shorter chunk"
        assert any("Remaking chunks" in line for line in logs)

    def test_the_edit_and_the_one_shot_instruction_are_saved_correctly(self, book):
        cfg = _config(book)
        _install(cfg)
        _run(cfg, [_chapter(1)])
        _edit(book, cfg, 1, _NEW)
        _run(_config(book, redo_chunks={1: [1]}), [_chapter(1)])
        data = _progress(book)
        assert data["chapters"][0]["chunk_edits"]["1"]["text"] == _NEW
        assert data["settings"]["redo_chunks"] == {}, "a remake must not repeat on every later run"

    def test_edit_is_applied_again_when_the_chapter_is_redone_from_scratch(self, book):
        cfg = _config(book)
        provider = _install(cfg)
        _run(cfg, [_chapter(1)])
        _edit(book, cfg, 1, _NEW)
        provider.texts.clear()
        _run(_config(book, redo_chapters=[1]), [_chapter(1)])
        assert _NEW in provider.texts and len(provider.texts) == 3

    def test_rebuild_only_synthesizes_nothing(self, book):
        cfg = _config(book)
        provider = _install(cfg)
        files, _ = _run(cfg, [_chapter(1)])
        os.remove(files[0])
        provider.texts.clear()
        redone, logs = _run(_config(book, redo_chunks={1: []}), [_chapter(1)])
        assert provider.texts == [] and os.path.exists(redone[0])
        assert any("Rebuilding the chapter from its kept chunks" in line for line in logs)

    def test_flags_of_chunks_that_were_not_remade_survive(self, book):
        cfg = _config(book)
        provider = _install(cfg)
        provider.broken = True
        bad_text = _TEXT.replace("the one the narrator will get wrong today", f"about {_BAD} and it runs far too long")
        _run(cfg, [_chapter(1, bad_text)])
        assert [f["chunk"] for f in _progress(book)["chapters"][0]["flagged_chunks"]] == [1]
        _edit(book, cfg, 0, "The first paragraph is now different.")
        _run(_config(book, redo_chunks={1: [0]}), [_chapter(1, bad_text)])
        assert [f["chunk"] for f in _progress(book)["chapters"][0]["flagged_chunks"]] == [1]


class TestOldFilesStillWork:

    def test_old_wav_cache_is_used_and_only_the_remade_chunk_becomes_flac(self, book):
        cfg = _config(book)
        provider = _install(cfg)
        _run(cfg, [_chapter(1)])
        for i in range(3):  # turn the cache into what an older version wrote
            flac = os.path.join(_cache(book), f"chunk_ch_1_{i}.flac")
            data, rate = sf.read(flac, dtype="float32")
            sf.write(os.path.join(_cache(book), f"chunk_ch_1_{i}.wav"), data, rate)
            os.remove(flac)
        wav_before = _bytes(book, 0, ext="wav")
        provider.texts.clear()

        _edit(book, cfg, 1, _NEW)
        _run(_config(book, redo_chunks={1: [1]}), [_chapter(1)])

        assert provider.texts == [_NEW]
        names = sorted(os.listdir(_cache(book)))
        assert "chunk_ch_1_1.flac" in names and "chunk_ch_1_1.wav" not in names
        assert _bytes(book, 0, ext="wav") == wav_before

    def test_progress_file_without_chunk_edits_loads_and_runs(self, book):
        cfg = _config(book)
        _install(cfg)
        _run(cfg, [_chapter(1)])
        data = _progress(book)
        data["chapters"][0].pop("chunk_edits", None)
        with open(_prog_path(book), "w", encoding="utf-8") as fh:
            json.dump(data, fh)
        files, _ = _run(cfg, [_chapter(1)])
        assert len(files) == 1

    def test_edits_survive_reconciling_the_progress_entries(self):
        previous = [{"num": 1, "title": "Part 1", "status": "completed", "chunk_edits": {"1": {"original": "a", "text": "b"}}}]
        merged = _reconcile_chapter_entries(previous, [(1, _chapter(1))])
        assert merged[0]["chunk_edits"] == {"1": {"original": "a", "text": "b"}}


class TestStaleEdits:

    def test_edit_of_a_chunk_that_no_longer_exists_is_dropped(self, book):
        cfg = _config(book)
        provider = _install(cfg)
        _run(cfg, [_chapter(1)])
        _edit(book, cfg, 1, _NEW)
        provider.texts.clear()
        changed = _TEXT.replace("the one the narrator will get wrong today", "rewritten by the author")
        _, logs = _run(_config(book, redo_chapters=[1]), [_chapter(1, changed)])
        assert _NEW not in provider.texts
        assert any("Dropping edit" in line for line in logs)
        assert _progress(book)["chapters"][0]["chunk_edits"] == {}


class TestRefusedWhileRunning:

    def _hooks(self, book, running):
        return ui_chunk_editor.Hooks(os.path.dirname(book), lambda _dir: running, lambda *a: "started")

    def test_edit_remake_and_finish_are_refused_during_a_run(self, book):
        cfg = _config(book)
        _install(cfg)
        _run(cfg, [_chapter(1)])
        hooks = self._hooks(book, running=True)
        name = os.path.basename(book)
        with pytest.raises(chunk_store.EditRefused):
            ui_chunk_editor.save_text(hooks, name, 1, 1, _NEW)
        with pytest.raises(chunk_store.EditRefused):
            ui_chunk_editor.remake_chunk(hooks, name, 1, 1, _NEW)
        with pytest.raises(chunk_store.EditRefused):
            ui_chunk_editor.rebuild_chapter(hooks, name, 1)
        with pytest.raises(chunk_store.EditRefused):
            ui_chunk_editor.finish_book(hooks, name)
        assert "chunk_edits" not in _progress(book)["chapters"][0] or not _progress(book)["chapters"][0]["chunk_edits"]
        assert os.path.exists(_cache(book))

    def test_tab_lists_flagged_chunks_first_and_remake_hands_the_chunk_to_the_app(self, book):
        cfg = _config(book)
        provider = _install(cfg)
        provider.broken = True
        _run(cfg, [_chapter(1, _TEXT.replace("the one the narrator will get wrong today", f"about {_BAD} and it runs far too long"))])
        calls = []
        hooks = ui_chunk_editor.Hooks(os.path.dirname(book), lambda _dir: False, lambda d, m, r: calls.append((d, m)) or "ok")
        name = os.path.basename(book)

        assert ui_chunk_editor.book_names(hooks.output_root) == [name]
        assert ui_chunk_editor.chapter_choices(hooks, name)[0][0].endswith("(flagged)")
        choices = ui_chunk_editor.chunk_choices(hooks, name, 1)
        assert choices[0][1] == 1 and choices[0][0].startswith("[flagged]")
        text, audio, reason = ui_chunk_editor.chunk_detail(hooks, name, 1, 1)
        assert _BAD in text and audio.endswith(".flac") and reason

        assert ui_chunk_editor.remake_chunk(hooks, name, 1, 1, _NEW) == "ok"
        assert calls == [(os.path.realpath(book), {1: [1]})]
        assert ui_chunk_editor.chunk_detail(hooks, name, 1, 1)[0] == _NEW

    def test_book_name_cannot_escape_the_output_folder(self, book):
        hooks = self._hooks(book, running=False)
        for bad in ("", "..", "../x", "a/b"):
            with pytest.raises(ValueError):
                ui_chunk_editor.finish_book(hooks, bad)


class TestFinishBook:

    def test_finish_deletes_only_chunk_files_and_the_book_stays(self, book):
        cfg = _config(book)
        _install(cfg)
        files, _ = _run(cfg, [_chapter(1)])
        hooks = ui_chunk_editor.Hooks(os.path.dirname(book), lambda _d: False, lambda *a: "")
        before = sorted(os.listdir(book))
        ui_chunk_editor.finish_book(hooks, os.path.basename(book))
        assert not os.path.exists(os.path.join(book, ".temp_chunks"))
        assert sorted(os.listdir(book)) == [n for n in before if n != ".temp_chunks"]
        assert os.path.exists(files[0]) and os.path.exists(_prog_path(book))


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not available")
class TestSingleFileBook:

    def test_remake_rebuilds_the_chapter_from_chunks_and_combines_the_book_again(self, book):
        cfg = _config(book, single_file_mode=True, output_format="mp3")
        provider = _install(cfg)
        chapters = [_chapter(1), _chapter(2)]
        first, _ = _run(cfg, chapters)
        assert len(first) == 1
        assert not [f for f in os.listdir(book) if f.startswith("Chapter ")], "only the FLAC chunks are kept, no chapter files"
        size_before = os.path.getsize(first[0])
        provider.texts.clear()

        _edit(book, cfg, 1, _NEW, num=2)
        second, logs = _run(_config(book, single_file_mode=True, output_format="mp3", redo_chunks={2: [1]}), chapters)

        assert second == first and provider.texts == [_NEW], "the other chapter is rebuilt from its chunks, not synthesized"
        assert os.path.getsize(second[0]) < size_before
        assert any("Combined file created" in line for line in logs)
        assert not [f for f in os.listdir(book) if f.startswith("Chapter ")]
        assert os.path.exists(os.path.join(_cache(book, 1), "chunk_ch_1_0.flac"))


class TestAppHooks:
    """rev-c: the app's side of the tab (``run_manager._book_busy``, ``_remake_chunks``, multi-user)."""

    def test_book_generating_in_the_backend_is_busy_and_cannot_be_remade(self, tmp_path, monkeypatch):
        from ui import api_client, run_manager

        book = tmp_path / "Book"
        book.mkdir()
        (book / "generation_progress.json").write_text(
            json.dumps({"settings": {"book_title": "Book"}, "chapters": []}), encoding="utf-8")
        monkeypatch.setattr(run_manager, "_active_run_for", lambda _d: None)
        monkeypatch.setattr(api_client, "is_api_healthy", lambda: True)
        monkeypatch.setattr(run_manager, "_find_backend_task", lambda title: "t1" if title == "Book" else None)
        monkeypatch.setattr(run_manager, "_start_run", lambda *a, **k: pytest.fail("a second run of the book must not start"))

        assert run_manager._book_busy(str(book)) is True
        assert "being generated" in run_manager._remake_chunks(str(book), {1: [0]}, None)
        monkeypatch.setattr(run_manager, "_find_backend_task", lambda title: None)
        assert run_manager._book_busy(str(book)) is False

    def test_remake_of_an_unfinished_book_is_refused(self, tmp_path, monkeypatch):
        from ui import api_client, run_manager

        book = tmp_path / "Book"
        book.mkdir()
        (book / "generation_progress.json").write_text(json.dumps({
            "settings": {"book_title": "Book"},
            "chapters": [{"num": 1, "status": "completed"}, {"num": 2, "status": "pending"}],
        }), encoding="utf-8")
        monkeypatch.setattr(run_manager, "_book_busy", lambda _d: False)
        monkeypatch.setattr(api_client, "is_api_healthy", lambda: False)
        monkeypatch.setattr(run_manager, "_active_local_run", lambda: None)
        monkeypatch.setattr(run_manager, "_start_run", lambda *a, **k: pytest.fail("chapter 2 would be generated in full"))
        assert "not finished" in run_manager._remake_chunks(str(book), {1: [0]}, None)

    def test_tab_is_left_out_in_multi_user_mode(self, tmp_path, monkeypatch):
        from ui import page, shared

        monkeypatch.setenv("ABM_API_URL", "")
        monkeypatch.setenv("ABM_MULTI_USER", "1")
        monkeypatch.setattr(shared, "_OUTPUT_DIR", str(tmp_path))
        names = {getattr(fn, "name", "") for fn in page.build_app().fns.values()}
        assert "on_finish" not in names and "on_remake" not in names


def test_chunk_audio_is_served_from_outside_the_hidden_chunk_folder(tmp_path):
    hidden = tmp_path / ".temp_chunks" / "abm_ch001"
    hidden.mkdir(parents=True)
    src = hidden / "chunk_0003.flac"
    src.write_bytes(b"fLaC-bytes")

    copy = ui_chunk_editor._playable_copy(str(src))

    assert ".temp_chunks" not in copy and open(copy, "rb").read() == b"fLaC-bytes"
    assert ui_chunk_editor._playable_copy("") == "" and ui_chunk_editor._playable_copy(str(tmp_path / "gone.flac")) == ""


class TestVoiceClipKeptWithTheBook:

    def test_clip_is_copied_into_the_book_and_saved_in_the_settings(self, book, tmp_path):
        upload = tmp_path / "gradio" / "clip.wav"
        upload.parent.mkdir()
        shutil.copyfile(_VOICE, upload)
        cfg = _config(book, voice_file=str(upload))
        _install(cfg)
        _run(cfg, [_chapter(1)])
        kept = os.path.join(book, "voice", "clip.wav")
        assert os.path.isfile(kept)
        assert _progress(book)["settings"]["voice_file"] == kept

    def test_failed_copy_keeps_the_original_and_warns(self, book, tmp_path, monkeypatch):
        from audiobook_factory import pipeline
        from audiobook_factory import voice_inputs
        monkeypatch.setattr(pipeline.shutil, "copyfile", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
        logs: list[str] = []
        cfg = _config(book)
        assert voice_inputs._stash_voice_clip(cfg, logs.append).voice_file == _VOICE
        assert logs and "disk full" in logs[0]

    def test_rebuild_needs_neither_the_clip_nor_the_engine(self, book, tmp_path):
        upload = tmp_path / "clip.wav"
        shutil.copyfile(_VOICE, upload)
        cfg = _config(book, voice_file=str(upload))
        _install(cfg)
        files, _ = _run(cfg, [_chapter(1)])
        os.remove(files[0])
        GPUPoolManager.instance().shutdown()  # an engine load would now fail the test
        gone = _config(book, voice_file=str(tmp_path / "missing.wav"), redo_chunks={1: []})
        redone, logs = _run(gone, [_chapter(1)])
        assert os.path.exists(redone[0])
        assert any("TTS engine is not loaded" in line for line in logs)
        assert GPUPoolManager.instance()._pools == {}


class TestFinishKeepsUnfinishedChapters:

    def test_unfinished_chapter_keeps_its_resume_chunks(self, tmp_path):
        for num in (1, 2):
            d = tmp_path / ".temp_chunks" / f"abm_ch{num:03d}"
            d.mkdir(parents=True)
            (d / "x.flac").write_bytes(b"c")
        (tmp_path / "generation_progress.json").write_text(json.dumps({"chapters": [
            {"num": 1, "status": "completed"}, {"num": 2, "status": "pending"}]}))
        assert chunk_store.finish_book(str(tmp_path)) == 1
        assert os.listdir(tmp_path / ".temp_chunks") == ["abm_ch002"]


def test_preview_copies_go_to_one_private_folder(tmp_path):
    src = tmp_path / "a.flac"
    src.write_bytes(b"x")
    first = ui_chunk_editor._playable_copy(str(src))
    second = ui_chunk_editor._playable_copy(str(src))
    folder = os.path.dirname(first)
    assert folder == os.path.dirname(second) and os.path.basename(folder).startswith("abm_chunk_preview_")
    assert folder != os.path.join(tempfile.gettempdir(), "abm_chunk_preview")
    assert (os.stat(folder).st_mode & 0o077) == 0


def test_superscript_digits_are_skipped_not_a_crash():
    assert chunk_store.normalize_redo({"²": [1], "2": ["²", "3"]}) == {2: [3]}
    assert chunk_store.edits_of({"chunk_edits": {"²": {"original": "a", "text": "b"}}}) == {}
    assert not chunk_store.is_index("²") and chunk_store.is_index(" 7 ")


class TestRound2:

    def test_transcript_given_as_a_path_still_works_after_the_clip_is_copied(self, book, tmp_path):
        clip = tmp_path / "narrator.wav"
        shutil.copyfile(_VOICE, clip)
        txt = tmp_path / "narrator.txt"
        txt.write_text("words spoken in the clip")
        cfg = _config(book, voice_file=str(clip), voice_transcript=str(txt))
        _install(cfg)
        _run(cfg, [_chapter(1)])
        assert _progress(book)["settings"]["voice_transcript"] == "words spoken in the clip"

    def test_a_file_that_is_not_audio_is_not_copied(self, book, tmp_path):
        from audiobook_factory import voice_inputs
        secret = tmp_path / "notes.txt"
        secret.write_text("x" * 500)
        logs: list[str] = []
        cfg = voice_inputs._stash_voice_clip(_config(book, voice_file=str(secret)), logs.append)
        assert cfg.voice_file == str(secret) and not os.path.exists(os.path.join(book, "voice"))
        assert logs and "not readable audio" in logs[0]

    def _gone_book(self, book, tmp_path, two=False):
        clip = tmp_path / "clip.wav"
        shutil.copyfile(_VOICE, clip)
        cfg = _config(book, voice_file=str(clip))
        _install(cfg)
        chapters = [_chapter(1)] + ([_chapter(2)] if two else [])
        files, _ = _run(cfg, chapters)
        GPUPoolManager.instance().shutdown()
        os.remove(book + "/voice/clip.wav")
        return files, chapters

    def test_rebuild_without_clip_refuses_changed_text_and_deletes_nothing(self, book, tmp_path):
        files, _ = self._gone_book(book, tmp_path)
        os.remove(files[0])
        cfg = _config(book, voice_file=os.path.join(book, "voice", "clip.wav"), redo_chunks={1: []})
        redone, _ = _run(cfg, [_chapter(1, _TEXT + "\n\nA fourth, new paragraph.")])
        assert not redone or not os.path.exists(redone[0])
        assert len(os.listdir(_cache(book))) > 3  # chunks and keys still there

    def test_rebuild_leaves_another_chapter_with_a_missing_file_alone(self, book, tmp_path):
        files, chapters = self._gone_book(book, tmp_path, two=True)
        for f in files:
            os.remove(f)
        before = sorted(os.listdir(_cache(book, 2)))
        cfg = _config(book, voice_file=os.path.join(book, "voice", "clip.wav"), redo_chunks={1: []})
        _run(cfg, chapters)
        assert sorted(os.listdir(_cache(book, 2))) == before

    def test_rebuild_without_clip_works_when_only_the_voice_is_missing(self, book, tmp_path):
        files, chapters = self._gone_book(book, tmp_path)
        os.remove(files[0])
        cfg = _config(book, voice_file=os.path.join(book, "voice", "clip.wav"), redo_chunks={1: []})
        redone, _ = _run(cfg, chapters)
        assert os.path.exists(redone[0])

    def test_rebuild_of_one_chapter_still_lists_the_other_finished_chapters(self, book, tmp_path):
        files, chapters = self._gone_book(book, tmp_path, two=True)
        os.remove(files[0])  # only chapter 1 is rebuilt; chapter 2's file stays
        cfg = _config(book, voice_file=os.path.join(book, "voice", "clip.wav"), redo_chunks={1: []})
        redone, _ = _run(cfg, chapters)
        assert len(redone) == 2 and all(os.path.exists(f) for f in redone)

    def test_old_cache_without_the_voice_free_key_says_why_it_cannot_rebuild(self, book, tmp_path):
        from audiobook_factory import pipeline
        from audiobook_factory import chapter_text
        files, chapters = self._gone_book(book, tmp_path)
        os.remove(os.path.join(_cache(book), chapter_text._CHUNK_NOVOICE_KEY_FILE))
        cfg = _config(book, voice_file=os.path.join(book, "voice", "clip.wav"))
        problem = pipeline._flagged_redo_problem(cfg, chapters[0], 1, [])
        assert problem and "put the clip back" in problem

    def test_cover_image_is_kept_in_the_book_folder_and_non_images_are_not(self, book, tmp_path):
        from audiobook_factory import voice_inputs
        cover = tmp_path / "front.PNG"
        cover.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 64)
        cfg = voice_inputs._stash_cover_image(_config(book, cover_image=str(cover)), lambda _m: None)
        assert cfg.cover_image == os.path.join(book, "voice", "cover.png") and os.path.isfile(cfg.cover_image)
        fake = tmp_path / "secret.png"
        fake.write_text("not an image")
        logs: list[str] = []
        kept = voice_inputs._stash_cover_image(_config(book, cover_image=str(fake)), logs.append)
        assert kept.cover_image == str(fake) and logs

    def test_superscript_chapter_number_does_not_crash_the_run(self, book, tmp_path):
        cfg = _config(book)
        _install(cfg)
        files, _ = _run(cfg, [_chapter(1)])
        prog = _progress(book)
        prog["chapters"].append({"num": "²", "status": "completed"})
        with open(_prog_path(book), "w", encoding="utf-8") as fh:
            json.dump(prog, fh)
        _run(_config(book, redo_chunks={1: []}), [_chapter(1)])
