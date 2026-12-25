"""Verify reviewed narration through the Gradio generation handlers."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ui import api_client, form, generate, handlers, run_manager, shared
from audiobook_factory.narration_book import read_book_script, validate_book


def _values(**settings):
    return tuple(settings.get(key) for key in form._UI_KEYS)


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.setattr(shared, "_OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setattr(api_client, "is_api_healthy", lambda: False)
    monkeypatch.setattr(form, "_voice_problem", lambda _cfg: None)
    monkeypatch.delenv("ABM_MULTI_USER", raising=False)
    book = tmp_path / "book.html"
    book.write_text('<meta charset="utf-8"><p>The <em>wind</em> blew through the room.</p>'
                    '<hr><p>Café lights flickered.</p>', encoding="utf-8")
    return str(book)


def test_export_review_restore_and_reapply_after_completion(source, tmp_path, monkeypatch):
    status, download, cache = generate.on_export_narration_script(source, None, "", False, None, None, *_values())
    assert status == "Exported 2 narration rows."
    rows = read_book_script(download)
    assert [row["chapter"] for row in rows] == [1, 1]
    assert rows[0]["pause_after_ms"] == 2000
    assert rows[0]["emphasis"] == [[4, 8]]
    assert "Café" in Path(download).read_text(encoding="utf-8")

    rows[1]["spoken_text"] = "Caffay lights flickered."
    review = tmp_path / "reviewed.jsonl"
    review.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    progress = Path(shared._progress_path("Reviewed Book"))
    progress.parent.mkdir(parents=True)
    progress.write_text(json.dumps({"chapters": [{
        "num": 1, "title": cache["chapters"][0].title, "status": "completed",
        "text": cache["chapters"][0].text, "narration_key": "previous-review",
    }]}), encoding="utf-8")
    values = _values(book_title="Reviewed Book", use_narration_script=True, narration_file=str(review))
    status, result, *_ = generate.on_export_config(None, source, None, "", False, cache, None, "", *values)
    assert "Config exported" in status
    saved = json.loads(Path(result["value"]).read_text(encoding="utf-8"))
    assert saved["settings"]["narration_script"] == rows
    assert "narration_file" not in saved["settings"]
    assert saved["chapters"][0]["narration_key"] == "previous-review"
    assert saved["chapters"][0]["narration_cues"]
    expected_cues = saved["chapters"][0]["narration_cues"]

    restored = dict(zip(handlers._RESTORE_SLOTS, handlers.on_progress_upload_handler(str(progress))))
    assert restored["use_narration_script"]["value"] is True
    assert restored["narration_file"]["value"] is None
    values = _values(book_title="Reviewed Book", use_narration_script=True,
                     narration_settings=restored["narration_settings"])
    prep = generate._prepare_run("local", None, None, None, "", False, None, None, None, values)
    received = []

    def fake_pipeline(config, chapters, *_args):
        assert chapters[0].narration_cues == expected_cues
        received.extend(validate_book(generate._narration_tasks(chapters), config.narration_script)[1])
        return []

    monkeypatch.setattr(run_manager, "run_pipeline", fake_pipeline)
    run = run_manager._Run("reviewed-book", "Reviewed Book", str(progress.parent), "local", "mp3")
    run_manager._run_worker(run, prep.cfg, prep.load_chapters)
    assert not run.error
    assert received[1]["spoken_text"] == "Caffay lights flickered."
    assert form._build_config({"narration_settings": restored["narration_settings"]}).narration_script is None


def test_failed_jsonl_import_blocks_generation_without_disclosing_path(source, tmp_path):
    broken = tmp_path / "broken.jsonl"
    broken.write_text("this is not JSON", encoding="utf-8")
    values = _values(use_narration_script=True, narration_file=str(broken))
    prep = generate._prepare_run("local", None, source, None, "", False, None, None, None, values)
    assert "Invalid narration JSONL: line 1" in prep.problem
    assert str(broken) not in prep.problem


@pytest.mark.parametrize("redo", [None, [1]])
def test_reviewed_generation_checks_uploaded_book_instead_of_stale_progress(source, redo):
    _, download, cache = generate.on_export_narration_script(source, None, "", False, None, None, *_values())
    values = _values(book_title="Changed", use_narration_script=True, narration_file=download)
    progress = Path(shared._progress_path("Changed"))
    progress.parent.mkdir(parents=True)
    progress.write_text(json.dumps({"chapters": [{
        "num": 1, "title": cache["chapters"][0].title, "text": cache["chapters"][0].text,
    }]}), encoding="utf-8")
    Path(source).write_text("<p>The wind blew through the room.</p><p>The crowd went home.</p>", encoding="utf-8")
    prep = generate._prepare_run("local", redo, source, None, "", False, None, cache, None, values)
    run = run_manager._Run("changed", "Changed", str(progress.parent), "local", "mp3")
    with pytest.raises(shared._UiError, match="Script differs from source"):
        prep.load_chapters(run)


def test_new_book_drops_narration_settings_restored_for_another(source):
    fresh = dict(zip(handlers._BOOK_SLOTS, handlers.on_book_upload(source, None)))
    assert fresh["narration_settings"] == {}
    restored = dict(zip(handlers._BOOK_SLOTS, handlers.on_book_upload(source, ["1"])))
    assert "value" not in restored["narration_settings"]


def test_exporting_classic_settings_keeps_reviewed_rows_of_other_chapters(source):
    progress = Path(shared._progress_path("Mixed"))
    progress.parent.mkdir(parents=True)
    row = {"chapter": 7, "id": "7:1", "text": "Later.", "spoken_text": "Layter."}
    progress.write_text(json.dumps({"book_title": "Mixed", "settings": {"narration_script": [row]}, "chapters": []}),
                        encoding="utf-8")
    status, *_ = generate.on_export_config(None, source, None, "", False, None, None, "", *_values(book_title="Mixed"))
    assert "Config exported" in status
    assert json.loads(progress.read_text(encoding="utf-8"))["settings"]["narration_script"] == [row]


def test_uploaded_script_must_cover_every_selected_chapter(source, tmp_path):
    row = {"chapter": 9, "id": "9:1", "text": "Elsewhere."}
    script = tmp_path / "other.jsonl"
    script.write_text(json.dumps(row), encoding="utf-8")
    run = run_manager._Run("short", "Short", str(tmp_path / "out"), "local", "mp3")
    common = dict(book_title="Short", use_narration_script=True)
    uploaded = generate._prepare_run("local", None, source, None, "", False, None, None, None,
                                _values(**common, narration_file=str(script)))
    with pytest.raises(shared._UiError, match="Script length differs"):
        uploaded.load_chapters(run)
    restored = generate._prepare_run("local", None, source, None, "", False, None, None, None,
                                _values(**common, narration_settings={"narration_script": [row]}))
    assert len(restored.load_chapters(run)) == 1
