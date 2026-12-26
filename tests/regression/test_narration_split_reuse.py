"""A row that splits differently must not discard or misplace later speech."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from audiobook_factory import chunk_store, narration_book, pipeline
from audiobook_factory.config import CancelToken
from audiobook_factory.progress_io import read_progress_file, update_chapter_fields
from tests.regression.test_narration_full_book import _NEXT, _REPEAT, _run, book, pytestmark  # noqa: F401

_SPLIT = "One half. Other half."


@pytest.fixture
def shifted(book, monkeypatch):  # noqa: F811
    """One finished chapter, and the same script with a first row that now needs two chunks."""
    cfg, chapters, provider = book
    monkeypatch.setattr("audiobook_factory.chapter_pipeline._chunk", lambda text, limit: ["One half.", "Other half."] if text == _SPLIT else [text])
    cfg.narration_script[2]["takes"] = 2
    files, logs = _run(cfg, chapters[:1])
    assert len(files) == 1, logs
    provider.texts.clear()
    rows = [dict(row) for row in cfg.narration_script]
    rows[0]["spoken_text"] = _SPLIT
    return cfg, replace(cfg, narration_script=rows), chapters[:1], provider, files[0]


def test_added_split_reuses_later_speech_in_the_right_place(shifted):
    _, edited, chapters, provider, output = shifted
    _, logs = _run(edited, chapters)
    assert sorted(provider.texts) == ["One half.", "Other half."], logs
    reused = output.read_bytes()
    takes = Path(pipeline._chapter_temp_dir(edited, 1)) / "narration_takes"
    assert {p.name for p in takes.iterdir()} == {"3"}
    assert len(list((takes / "3").glob("*.wav"))) == 2

    _run(replace(edited, force_reprocess=True), chapters)
    assert output.read_bytes() == reused


def test_removed_split_reuses_later_speech_and_leaves_no_extra_chunks(shifted):
    original, edited, chapters, provider, output = shifted
    before = output.read_bytes()
    _run(edited, chapters)
    provider.texts.clear()
    progress = str(Path(original.output_dir) / "generation_progress.json")
    update_chapter_fields(progress, 1, {"flagged_chunks": [{"chunk": 1, "reason": "too short", "text": "Other half."}]})
    _, logs = _run(original, chapters)
    assert provider.texts == [_REPEAT], logs
    assert read_progress_file(progress)["chapters"][0]["flagged_chunks"] == []
    assert output.read_bytes() == before
    temp = pipeline._chapter_temp_dir(original, 1)
    assert [i for i in range(6) if chunk_store.existing_chunk(temp, 1, i)] == [0, 1, 2]


def test_interrupted_move_never_replays_misplaced_speech(shifted, monkeypatch):
    original, edited, chapters, provider, output = shifted
    before = output.read_bytes()
    real = narration_book.os.replace
    moved = []

    def fail_midway(source, target):
        if narration_book._MOVES_DIR in f"{source}{target}":
            moved.append(target)
            if len(moved) == 4:  # three go to staging first, so this one is a final placement
                raise OSError("disk went away")
        real(source, target)

    monkeypatch.setattr(narration_book.os, "replace", fail_midway)
    _run(edited, chapters)
    assert len(moved) == 4
    monkeypatch.setattr(narration_book.os, "replace", real)
    _, logs = _run(original, chapters)
    assert output.read_bytes() == before, logs


def test_flags_follow_reused_speech(shifted):
    original, edited, chapters, _, _ = shifted
    progress = str(Path(original.output_dir) / "generation_progress.json")
    flags = [{"chunk": 0, "reason": "too short", "text": _REPEAT}, {"chunk": 2, "reason": "clipping", "text": _NEXT}]
    update_chapter_fields(progress, 1, {"flagged_chunks": flags})
    rows = [dict(row) for row in original.narration_script]
    rows[1]["pause_after_ms"] += 500
    _run(replace(original, narration_script=rows), chapters)
    assert read_progress_file(progress)["chapters"][0]["flagged_chunks"] == flags

    _run(edited, chapters)
    assert read_progress_file(progress)["chapters"][0]["flagged_chunks"] == [dict(flags[1], chunk=3)]


def test_flags_move_with_speech_even_if_the_run_is_interrupted(shifted):
    original, edited, chapters, provider, _ = shifted
    progress = str(Path(original.output_dir) / "generation_progress.json")
    flag = {"chunk": 2, "reason": "clipping", "text": _NEXT}
    update_chapter_fields(progress, 1, {"flagged_chunks": [flag]})
    cancel = CancelToken()
    provider.cancel_on = ("One half.", cancel)
    _run(edited, chapters, cancel)
    assert cancel.is_cancelled
    assert read_progress_file(progress)["chapters"][0]["flagged_chunks"] == [dict(flag, chunk=3)]


def test_hand_edited_chunk_is_not_moved_to_another_line(shifted):
    original, edited, chapters, provider, _ = shifted
    progress = str(Path(original.output_dir) / "generation_progress.json")
    chunk_store.save_edit(progress, 1, 1, _REPEAT, "My own words.", max_len=original.max_len, pause=original.pause)
    _run(replace(original, redo_chunks={1: [1]}), chapters)
    assert provider.texts == ["My own words."]
    provider.texts.clear()
    _run(edited, chapters)
    assert sorted(provider.texts) == [_REPEAT, "One half.", "Other half."]
    assert not read_progress_file(progress)["chapters"][0].get("chunk_edits")
