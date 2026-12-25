"""Full runs: the model revision is remembered, and a series dictionary never discards speech."""
from __future__ import annotations

import json
import queue
from pathlib import Path

from audiobook_factory import chapter_pipeline, pipeline
from audiobook_factory.config import AudiobookConfig
from audiobook_factory.narration_delivery import delivery_scope
from audiobook_factory.progress_io import read_progress_file
from audiobook_factory.text_extractor import ExtractedChapter
from tests.unit.test_voice_palette import calls  # noqa: F401  (fixture)


def _run(tmp_path: Path, **kwargs) -> str:
    config = AudiobookConfig(tts_provider_name="mock", output_dir=str(tmp_path / "book"), output_format="wav",
                             verify_chunks="off", **kwargs)
    chapter = ExtractedChapter(num=1, title="One", text="Nyra walked home before the night fell.", sentences=[])
    log: queue.Queue = queue.Queue()
    assert pipeline.run_pipeline(config, [chapter], log, queue.Queue())
    return "\n".join(log.queue)


def _entry(tmp_path: Path) -> dict:
    return read_progress_file(str(tmp_path / "book" / "generation_progress.json"))["chapters"][0]


def test_revision_is_stored_and_a_change_only_warns(tmp_path, calls, monkeypatch):  # noqa: F811
    monkeypatch.setattr(pipeline, "revision_tag", lambda config: "org/name@aaa")
    assert "voice model has changed" not in _run(tmp_path)
    assert _entry(tmp_path)["model_revision"] == "org/name@aaa"

    calls.clear()
    monkeypatch.setattr(pipeline, "revision_tag", lambda config: "org/name@bbb")
    assert "voice model has changed since chapter(s) 1" in _run(tmp_path)
    assert not calls and _entry(tmp_path)["model_revision"] == "org/name@aaa"

    assert "voice model has changed" not in _run(tmp_path, redo_chapters=[1])
    assert _entry(tmp_path)["model_revision"] == "org/name@bbb"


def _dictionary(tmp_path: Path, rendering: str = "Neera") -> None:
    (tmp_path / "Saga.dictionary.json").write_text(json.dumps([{
        "term": "Nyra", "locale": "en", "rendering": rendering, "source": "series",
        "approved": True, "locked": False, "confidence": 1}]), encoding="utf-8")


def test_series_dictionary_is_used_and_saved(tmp_path, calls):  # noqa: F811
    _dictionary(tmp_path)

    assert "Series dictionary used: Saga.dictionary.json (1 approved" in _run(
        tmp_path, series="Saga", contextual_pronunciation=True)

    assert "Neera" in calls[0][0][0]
    saved = read_progress_file(str(tmp_path / "book" / "generation_progress.json"))["settings"]
    assert saved["narration_dictionary"][0]["rendering"] == "Neera"


def test_series_dictionary_found_later_keeps_finished_chapters(tmp_path, calls):  # noqa: F811
    _run(tmp_path, series="Saga", contextual_pronunciation=True)
    _dictionary(tmp_path)
    calls.clear()

    assert "Series dictionary not applied" in _run(tmp_path, series="Saga", contextual_pronunciation=True)
    assert not calls and _entry(tmp_path)["status"] == "completed"

    _run(tmp_path, series="Saga", contextual_pronunciation=True, redo_chapters=[1])
    assert "Neera" in calls[0][0][0]


def test_resume_follows_the_edited_series_file_and_the_switch(tmp_path, calls):  # noqa: F811
    book = {"series": "Saga", "contextual_pronunciation": True}

    def saved() -> list[dict]:
        return read_progress_file(str(tmp_path / "book" / "generation_progress.json"))["settings"][
            "narration_dictionary"]

    _dictionary(tmp_path)
    _run(tmp_path, **book)

    _dictionary(tmp_path, "Nigh-ra")
    calls.clear()
    log = _run(tmp_path, **book, narration_dictionary=saved())
    assert "Series dictionary not applied" in log and "Series dictionary used" not in log and not calls
    _run(tmp_path, **book, narration_dictionary=saved(), redo_chapters=[1])
    assert "Nigh-ra" in calls[0][0][0] and [e["rendering"] for e in saved()] == ["Nigh-ra"]

    calls.clear()
    _run(tmp_path, **book, narration_dictionary=saved(), series_dictionary=False, redo_chapters=[1])
    assert "Nyra" in calls[0][0][0] and saved() == []


def test_only_expressive_lines_are_marked_for_the_checks():
    config = AudiobookConfig()
    assert chapter_pipeline._check_hints(config, "A line.") == {}
    with delivery_scope("neutral"):
        assert chapter_pipeline._check_hints(config, "A line.") == {}
    with delivery_scope({"A line.": "tense"}):
        assert chapter_pipeline._check_hints(config, "A line.") == {"expressive": True}
    palette = AudiobookConfig(voice_palette="p", voice_file="p/soft.wav")
    assert chapter_pipeline._check_hints(palette, "A line.") == {"expressive": True}


def test_a_finished_chapter_that_is_made_again_is_named(tmp_path, calls):  # noqa: F811
    style = {"contextual_pronunciation": True}
    assert "are made again" not in _run(tmp_path, **style)
    assert "are made again" not in _run(tmp_path, **style)

    assert "Chapter(s) 1 are made again" in _run(tmp_path, audio_repair=True, **style)
    assert "are made again" not in _run(tmp_path, audio_repair=True, redo_chapters=[1], **style)
