"""--preview-passages: the choice of passages, and the command line around it."""
from __future__ import annotations

import json
import os

import pytest

import cli
from audiobook_factory.config import AudiobookConfig
from audiobook_factory.estimate import estimate_audio_seconds
from audiobook_factory.narration_book import book_rows, script_rows, validate_book
from audiobook_factory.preview_passages import pick_passages, preview_book
from audiobook_factory.text_extractor import ExtractedChapter
from tests.fixtures import mock_provider
from tests.unit.test_cli_run import _isolated, _job  # noqa: F401  (autouse fixture)

_PLAIN = "The road ran along the river and nobody on it spoke for a long while that day."
_ANGRY = '"Get out of my house," snapped Anna.'
_SOFT = '"Stay a little longer," Boris whispered.'
_THOUGHT = "She would never come back, he thought."
_HARD = "In 1847 Dr. Malvern sailed for Auralis with 36 crates."
_LONG = "The hall was wide and cold and full of the smell of old paper and candle wax. " * 6


def _chapter(num: int, paragraphs: list[str], title: str = "", **extra) -> ExtractedChapter:
    text = "\n\n".join(paragraphs)
    return ExtractedChapter(num=num, title=title or f"Part {num}", text=text, sentences=[text], **extra)


def _plain(num: int, count: int = 12) -> list[str]:
    return [f"{_PLAIN} It was mile {chr(97 + num)}{chr(97 + i)} of the walk." for i in range(count)]


def _book() -> list[tuple[int, ExtractedChapter]]:
    chapters = [
        _chapter(1, _plain(1) + [_ANGRY] + _plain(2, 3)),
        _chapter(2, _plain(3, 4) + [_SOFT, _THOUGHT, "* * *"] + _plain(4, 4)),
        _chapter(3, _plain(5, 4) + [_HARD, _LONG] + _plain(6, 4),
                 narration_cues={_HARD: ("", [(0, 2)])}),
    ]
    return [(c.num, c) for c in chapters]


def _rows(tasks, language="English"):
    return script_rows(tasks, None, language)


def _seconds(passages) -> float:
    return sum(p.seconds for p in passages)


def test_same_input_gives_the_same_choice():
    assert pick_passages(_book(), _rows(_book()), 120) == pick_passages(_book(), _rows(_book()), 120)


def test_passages_fit_the_time_and_never_repeat_a_row():
    passages = pick_passages(_book(), _rows(_book()), 120)
    assert 60 < _seconds(passages) <= 120
    used = [(p.chapter, i) for p in passages for i in range(p.start, p.stop)]
    assert len(used) == len(set(used))


def test_every_kind_of_passage_is_covered():
    kinds = set().union(*(p.kinds for p in pick_passages(_book(), _rows(_book()), 240)))
    assert {"narration", "dialogue", "speaker Anna", "speaker Boris", "angry delivery", "soft delivery",
            "inner thought", "emphasis", "scene change", "hard words", "long description"} <= kinds


def test_dialogue_keeps_a_row_of_context():
    tasks = _book()
    passage = next(p for p in pick_passages(tasks, _rows(tasks), 240) if "angry delivery" in p.kinds)
    assert passage.stop - passage.start >= 2


def test_a_short_book_is_used_whole():
    tasks = [(1, _chapter(1, [_PLAIN, _ANGRY])), (2, _chapter(2, [_SOFT]))]
    passages = pick_passages(tasks, _rows(tasks), 240)
    assert [(p.chapter, p.start, p.stop) for p in passages] == [(1, 0, 2), (2, 0, 1)]


def test_a_book_without_dialogue_still_fills_the_time_across_the_book():
    tasks = [(n, _chapter(n, _plain(n, 20))) for n in (1, 2, 3)]
    passages = pick_passages(tasks, _rows(tasks), 90)
    assert 45 < _seconds(passages) <= 90
    assert len({p.chapter for p in passages}) > 1


def test_front_matter_is_left_out():
    tasks = [(1, _chapter(1, _plain(1), title="Copyright")), (2, _chapter(2, _plain(2))),
             (3, _chapter(3, _plain(3), probably_matter=True))]
    assert {p.chapter for p in pick_passages(tasks, _rows(tasks), 60)} == {2}


def test_non_english_books_work_without_english_cues():
    lines = [f"La strada seguiva il fiume e nessuno parlava, giorno {i}." for i in range(30)]
    tasks = [(1, _chapter(1, lines + ["“Vai via”, disse Anna."]))]
    passages = pick_passages(tasks, _rows(tasks, "Italian"), 60, language="Italian")
    kinds = set().union(*(p.kinds for p in passages))
    assert passages and _seconds(passages) <= 60
    assert not any(k.endswith("delivery") or k.startswith("speaker") for k in kinds)


def test_paragraphs_that_are_all_longer_than_the_limit_are_refused():
    tasks = [(1, _chapter(1, [_LONG * 4]))]
    with pytest.raises(ValueError, match="longer than"):
        pick_passages(tasks, _rows(tasks), 60)


def test_classic_preview_chapters_are_slices_of_the_book():
    tasks = _book()
    chapters, script, passages = preview_book(tasks, AudiobookConfig(), 4)
    assert script is None
    assert [c.num for c in chapters] == list(range(1, len(passages) + 1))
    assert chapters[0].title == f"Preview 1 - Chapter {passages[0].chapter}: Part {passages[0].chapter}"
    for chapter, passage in zip(chapters, passages):
        assert chapter.text in dict(tasks)[passage.chapter].text
        rows = book_rows([(chapter.num, chapter)])
        assert sum(estimate_audio_seconds(r["text"]) for r in rows) == pytest.approx(passage.seconds)
    assert any("* * *" in c.text for c in chapters)


def test_reviewed_rows_move_to_the_new_chapters_with_all_their_values():
    tasks = _book()
    edits = _rows(tasks)
    repeated = next(r for r in edits if r["text"] == _HARD)
    repeated.update(spoken_text="Doctor Malvern sailed.", takes=2, take=2, style="tense",
                    speaker="Narrator", pause_after_ms=1234, locked=True)
    config = AudiobookConfig(narration_script=edits)
    chapters, script, _ = preview_book(tasks, config, 4)
    grouped = validate_book([(c.num, c) for c in chapters], script, partial=True)
    moved = next(r for rows in grouped.values() for r in rows if r["text"] == _HARD)
    for key in ("spoken_text", "takes", "take", "style", "speaker", "pause_after_ms", "locked", "emphasis"):
        assert moved[key] == repeated[key], key


def test_a_second_copy_of_a_paragraph_is_addressed_in_its_new_chapter():
    tasks = [(1, _chapter(1, _plain(1, 30) + [_ANGRY] + _plain(2, 3) + [_ANGRY]))]
    edits = _rows(tasks)
    chapters, script, _ = preview_book(tasks, AudiobookConfig(narration_script=edits), 1)
    validate_book([(c.num, c) for c in chapters], script, partial=True)
    for chapter in chapters:
        ids = [r["id"] for r in script if r["chapter"] == chapter.num]
        assert ids == [r["id"] for r in book_rows([(chapter.num, chapter)])]


# ── Command line ─────────────────────────────────────────────────────────────

@pytest.fixture
def spoken(monkeypatch):
    """Every text the mock engine is asked to speak."""
    heard: list[str] = []
    batch = mock_provider.MockTTSProvider.synthesize_batch
    single = mock_provider.MockTTSProvider.synthesize

    def _batch(self, texts, voice_ref, **kwargs):
        heard.extend(texts)
        return batch(self, texts, voice_ref, **kwargs)

    def _single(self, text, voice_ref, out_path=None, **kwargs):
        heard.append(text)
        return single(self, text, voice_ref, out_path, **kwargs)

    monkeypatch.setattr(mock_provider.MockTTSProvider, "synthesize_batch", _batch)
    monkeypatch.setattr(mock_provider.MockTTSProvider, "synthesize", _single)
    return heard


def _cli_job(tmp_path, **settings):
    chapters = [{"num": n, "title": c.title, "status": "pending", "text": c.text, "sentences": c.sentences,
                 "narration_cues": c.narration_cues} for n, c in _book()]
    return _job(tmp_path, chapters=chapters, **settings)


def _snapshot(folder: str) -> dict[str, bytes]:
    result = {}
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if not (root == folder and d == "preview")]
        for name in files:
            with open(os.path.join(root, name), "rb") as fh:
                result[os.path.relpath(os.path.join(root, name), folder)] = fh.read()
    return result


def _audio(folder: str) -> list[str]:
    return sorted(f for f in os.listdir(folder) if f.endswith(".mp3"))


def test_preview_runs_into_its_own_folder_and_leaves_the_book_alone(tmp_path, spoken, capsys):
    path, out = _cli_job(tmp_path)
    assert cli.main([path, "--local", "--chapters", "1"]) == 0
    before = _snapshot(out)
    spoken.clear()
    capsys.readouterr()

    assert cli.main([path, "--local", "--preview-passages", "2", "--book-credits"]) == 0

    assert _snapshot(out) == before
    files = _audio(os.path.join(out, "preview"))
    assert files and all(" - Preview " in f for f in files)
    assert not any("Credits" in f for f in files)
    assert spoken
    text = capsys.readouterr().out
    assert "Preview 1 - Chapter 1: Part 1" in text and "narration" in text


def test_a_changed_setting_is_spoken_again_and_an_unchanged_preview_is_reused(tmp_path, spoken):
    path, _ = _cli_job(tmp_path)
    run = [path, "--local", "--preview-passages", "2"]
    assert cli.main(run) == 0
    spoken.clear()
    assert cli.main(run) == 0
    assert spoken == []
    assert cli.main(run + ["--temperature", "0.33"]) == 0
    assert spoken


def test_a_shorter_preview_replaces_the_old_files(tmp_path):
    path, out = _cli_job(tmp_path)
    preview = os.path.join(out, "preview")
    assert cli.main([path, "--local", "--preview-passages", "4"]) == 0
    first = _audio(preview)
    assert cli.main([path, "--local", "--preview-passages", "1"]) == 0
    second = _audio(preview)
    assert len(second) < len(first)
    with open(os.path.join(preview, "generation_progress.json"), encoding="utf-8") as fh:
        entries = json.load(fh)["chapters"]
    assert len(entries) == len(second)


def test_single_file_preview_is_rebuilt(tmp_path):
    path, out = _cli_job(tmp_path)
    combined = os.path.join(out, "preview", "Cli Run Book.mp3")
    assert cli.main([path, "--local", "--single-file", "--preview-passages", "2"]) == 0
    first = os.path.getsize(combined)
    assert cli.main([path, "--local", "--single-file", "--preview-passages", "1"]) == 0
    assert os.path.getsize(combined) < first


def test_a_preview_after_a_title_change_replaces_the_old_combined_file(tmp_path):
    path, out = _cli_job(tmp_path)
    run = [path, "--local", "--single-file", "--preview-passages", "1"]
    assert cli.main(run) == 0
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    data["book_title"] = "New Title"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh)

    assert cli.main(run) == 0

    combined = [f for f in _audio(os.path.join(out, "preview")) if " - Preview " not in f]
    assert combined == ["New Title.mp3"]


def test_a_book_in_one_long_paragraph_gives_a_plain_message(tmp_path, capsys):
    path, out = _job(tmp_path, chapters=[{"num": 1, "title": "One", "status": "pending",
                                          "text": _LONG * 20, "sentences": [_LONG * 20]}])
    assert cli.main([path, "--local", "--preview-passages", "1"]) == 1
    assert "longer than" in capsys.readouterr().out
    assert not os.path.exists(out)


def test_a_reviewed_book_previews_with_its_script(tmp_path, spoken):
    tasks = _book()
    edits = _rows(tasks)
    next(r for r in edits if r["text"] == _ANGRY).update(spoken_text="Leave this house at once.")
    path, _ = _cli_job(tmp_path, narration_script=edits)
    assert cli.main([path, "--local", "--preview-passages", "4"]) == 0
    assert "Leave this house at once." in spoken


def test_dry_run_lists_the_passages_and_writes_nothing(tmp_path, capsys):
    path, out = _cli_job(tmp_path)
    assert cli.main([path, "--dry-run", "--preview-passages"]) == 0
    assert not os.path.exists(out)
    text = capsys.readouterr().out
    assert "Preview passages" in text and "Preview 1 - Chapter" in text


@pytest.mark.parametrize("flags", [
    ["--export-narration-script", "x.jsonl"], ["--embed-cover-only"], ["--update-tags-only"],
    ["--redo", "1"], ["--redo-flagged"], ["--abs-library-dir", "lib"],
])
def test_combinations_that_make_no_sense_are_refused(tmp_path, capsys, flags):
    path, _ = _cli_job(tmp_path)
    with pytest.raises(SystemExit) as stop:
        cli.main([path, "--preview-passages", *flags])
    assert stop.value.code == 2
    assert "cannot be combined" in capsys.readouterr().err


@pytest.mark.parametrize("minutes", ["0.5", "16", "nan"])
def test_minutes_outside_one_to_fifteen_are_refused(tmp_path, capsys, minutes):
    path, _ = _cli_job(tmp_path)
    with pytest.raises(SystemExit):
        cli.main([path, "--preview-passages", minutes])
    assert "between 1 and 15" in capsys.readouterr().err
