"""One-file review report of a finished or partly finished book. CPU, mock engine."""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from audiobook_factory import review_report as rr
from audiobook_factory.config import AudiobookConfig
from audiobook_factory.filename_sanitizer import make_safe_filename

SR = 24000
SENTENCES = ["The lamp was lit.", "A door slammed hard.", "Nobody came down.", "The night went on."]
TEXT = " ".join(SENTENCES)


def _tone(seconds: float = 1.0, level: float = 0.2, pitch: float = 200.0) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return (level * np.sin(2 * np.pi * pitch * t)).astype(np.float32)


def _audio(folder, num: int, title: str, fmt: str = "mp3") -> str:
    path = os.path.join(folder, make_safe_filename(title, num, str(folder), f".{fmt}"))
    wav = str(folder / "src.wav")
    sf.write(wav, _tone(4.0), SR)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", wav, "-metadata", f"title={title}",
                    "-metadata", "artist=Ann", path], check=True)
    os.remove(wav)
    return path


def _chunks(folder, num: int, levels: list[float]) -> None:
    cache = folder / ".temp_chunks" / f"abm_ch{num:03d}"
    cache.mkdir(parents=True)
    for i, level in enumerate(levels):
        sf.write(str(cache / f"chunk_ch_{num}_{i}.flac"), _tone(level=level), SR)


def _srt(folder, num: int, title: str) -> None:
    path = folder / make_safe_filename(title, num, str(folder), ".srt")
    path.write_text("".join(
        f"{i + 1}\n00:00:{i:02d},000 --> 00:00:{i + 1:02d},000\n{text}\n\n" for i, text in enumerate(SENTENCES)
    ), encoding="utf-8")


def _book(folder, chapters: list[dict], **settings) -> None:
    saved = {"book_title": "My Book", "output_format": "mp3", "export_srt": True, "export_lrc": False,
             "pack_sentences": False, **settings}
    (folder / "generation_progress.json").write_text(
        json.dumps({"book_title": "My Book", "settings": saved, "chapters": chapters}), encoding="utf-8")


def _entry(num: int, title: str = "One", status: str = "completed", **extra) -> dict:
    return {"num": num, "title": title, "status": status, "text": TEXT, **extra}


def _report(folder) -> str:
    path = rr.write_review_report(str(folder), lambda _msg: None)
    assert path == str(folder / "My Book - review.html")
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def test_classic_book_lists_flags_and_outliers_with_positions(tmp_path):
    flag = {"chunk": 1, "reason": "too short", "text": SENTENCES[1]}
    _book(tmp_path, [_entry(1, flagged_chunks=[flag])])
    _audio(tmp_path, 1, "One")
    _chunks(tmp_path, 1, [0.2, 0.2, 0.01, 0.2])
    _srt(tmp_path, 1, "One")
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    data = rr.build_report(str(tmp_path))
    places = data["chapters"][0]["places"]

    assert [(p["text"], p["position"]) for p in places] == [(SENTENCES[1], 1.0), (SENTENCES[2], 2.0)]
    assert "too short" in places[0]["reasons"][0]
    assert "louder or quieter" in places[1]["reasons"][0]
    assert data["chapters"][0]["seconds"] == pytest.approx(4.0, abs=0.2)
    assert data["chapters"][0]["wpm"] == pytest.approx(len(TEXT.split()) / 4 * 60, rel=0.1)
    page = _report(tmp_path)
    assert "00:02" in page and "My Book" in page and "<script" not in page and 'name="viewport"' in page
    assert {p: p.read_bytes() for p in before} == before


def _rows(styles: list[str]) -> list[dict]:
    from audiobook_factory.narration_book import book_rows
    from audiobook_factory.text_extractor import ExtractedChapter

    rows = book_rows([(1, ExtractedChapter(num=1, title="One", text="\n\n".join(SENTENCES), sentences=[]))])
    return [dict(row, style=style, speaker="Mara") for row, style in zip(rows, styles)]


def test_reviewed_book_names_the_row_and_lets_directed_lines_differ(tmp_path):
    rows = _rows(["neutral", "angry", "neutral", "neutral"])
    chapter = dict(_entry(1), text="\n\n".join(SENTENCES))
    _book(tmp_path, [chapter], narration_script=rows)
    _audio(tmp_path, 1, "One")
    _chunks(tmp_path, 1, [0.2, 0.01, 0.01, 0.2])
    _srt(tmp_path, 1, "One")

    places = rr.build_report(str(tmp_path))["chapters"][0]["places"]

    assert [p["text"] for p in places] == [SENTENCES[2]]
    assert (places[0]["row_id"], places[0]["speaker"], places[0]["style"]) == (rows[2]["id"], "Mara", "neutral")


def test_position_is_left_out_without_timing_data_or_when_ambiguous(tmp_path):
    flags = [{"chunk": 0, "reason": "r", "text": "Twice."}]
    _book(tmp_path, [_entry(1, flagged_chunks=flags, text="Twice.")])
    _audio(tmp_path, 1, "One")
    assert rr.build_report(str(tmp_path))["chapters"][0]["places"][0]["position"] is None
    path = tmp_path / make_safe_filename("One", 1, str(tmp_path), ".srt")
    path.write_text("1\n00:00:01,000 --> 00:00:02,000\nTwice.\n\n2\n00:00:03,000 --> 00:00:04,000\nTwice.\n")
    assert rr.build_report(str(tmp_path))["chapters"][0]["places"][0]["position"] is None


def test_hostile_titles_text_and_errors_are_escaped(tmp_path):
    bad = "<script>alert(1)</script>"
    _book(tmp_path, [
        _entry(1, title=bad, flagged_chunks=[{"chunk": 0, "reason": bad, "text": bad}]),
        _entry(2, title='"><img src=x>', status="failed", last_error=bad),
    ], book_title=bad)
    path = rr.write_review_report(str(tmp_path), lambda _msg: None)
    with open(path, encoding="utf-8") as fh:
        page = fh.read()
    assert "<script" not in page and "<img" not in page and "&lt;script&gt;" in page


def test_failed_and_missing_chapters_are_counted_and_listed_first(tmp_path):
    _book(tmp_path, [_entry(1), _entry(2, "Two", "failed", last_error="CUDA boom"), _entry(3, "Three", "pending")])
    data = rr.build_report(str(tmp_path))
    assert (data["done"], data["failed"], data["missing"]) == (0, 1, 2)
    assert "Two" in data["worst"][0]
    assert "CUDA boom" in _report(tmp_path)


@pytest.mark.parametrize("content", [
    {"chapters": [{"title": "Old"}, "junk", {"num": "2", "flagged_chunks": "junk"}]},
    {"chapters": None, "settings": []},
    {"chapters": [{"num": 1, "text": None, "flagged_chunks": [{"chunk": "x"}]}], "settings": {"lufs": "loud"}},
])
def test_old_and_damaged_progress_files_still_give_a_report(tmp_path, content):
    (tmp_path / "generation_progress.json").write_text(json.dumps(content), encoding="utf-8")
    assert rr.write_review_report(str(tmp_path), lambda _msg: None)


def test_missing_or_unreadable_progress_file_returns_none(tmp_path):
    logs: list[str] = []
    assert rr.write_review_report(str(tmp_path), logs.append) is None
    (tmp_path / "generation_progress.json").write_text("not json at all", encoding="utf-8")
    assert rr.write_review_report(str(tmp_path), logs.append) is None
    assert logs and sorted(os.listdir(tmp_path)) == ["generation_progress.json"]


def test_broken_output_file_is_noted(tmp_path):
    _book(tmp_path, [_entry(1)])
    (tmp_path / make_safe_filename("One", 1, str(tmp_path), ".mp3")).write_bytes(b"not audio" * 100)
    data = rr.build_report(str(tmp_path))
    assert data["files"][0]["decodes"] is False and "does not decode" in data["worst"][0]


@pytest.mark.parametrize("title", ["The [error] Log", "[fatal] flaw"])
def test_log_level_words_in_a_title_do_not_mark_the_file_broken(tmp_path, title):
    _book(tmp_path, [_entry(1, title=title)])
    _audio(tmp_path, 1, title)
    assert rr.build_report(str(tmp_path))["files"][0]["decodes"] is True


def test_damage_in_the_middle_of_a_file_is_still_found(tmp_path):
    _book(tmp_path, [_entry(1)], output_format="flac")
    path = _audio(tmp_path, 1, "One", "flac")
    with open(path, "r+b") as fh:
        fh.seek(os.path.getsize(path) // 2)
        fh.write(os.urandom(2000))
    assert rr.build_report(str(tmp_path))["files"][0]["decodes"] is False


def _m4b(folder, marks: list[str], name: str = "My Book.m4b") -> None:
    """A combined book with a 2-second chapter mark per title."""
    meta = folder / "meta.txt"
    meta.write_text(";FFMETADATA1\n" + "".join(
        f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={i * 2000}\nEND={(i + 1) * 2000}\ntitle={t}\n"
        for i, t in enumerate(marks)))
    wav = folder / "src.wav"
    sf.write(str(wav), _tone(2.0 * len(marks)), SR)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(wav), "-i", str(meta), "-map_metadata", "1",
                    "-map_chapters", "1", str(folder / name)], check=True)
    wav.unlink()
    meta.unlink()


def test_completed_chapter_without_a_mark_in_the_combined_book_has_no_audio(tmp_path):
    _book(tmp_path, [_entry(1), _entry(2, "Two"), _entry(3, "Three")], single_file_mode=True, output_format="m4b")
    _m4b(tmp_path, ["One", "Two"])
    data = rr.build_report(str(tmp_path))
    assert (data["done"], data["failed"], data["missing"]) == (2, 0, 1)
    assert "Three" in data["worst"][0] and "no audio" in data["worst"][0]


@pytest.mark.parametrize("single_file", [False, True])
def test_leftover_combined_file_is_not_taken_for_the_book(tmp_path, single_file):
    """Chapter mode never reads it; single-file mode ignores one older than a chapter file."""
    _book(tmp_path, [_entry(1), _entry(2, "Two")], single_file_mode=single_file, output_format="m4b")
    _m4b(tmp_path, ["One", "Two", "Old"])
    os.utime(tmp_path / "My Book.m4b", (1, 1) if single_file else None)
    _audio(tmp_path, 1, "One", "m4b")
    data = rr.build_report(str(tmp_path))
    assert data["combined"] is None
    assert data["seconds"] == pytest.approx(4.0, abs=0.2)
    assert (data["done"], data["missing"]) == (1, 1)


def test_final_file_measurements_and_combined_chapter_marks(tmp_path):
    _book(tmp_path, [_entry(1)], single_file_mode=True, output_format="m4b", lufs=-30, true_peak=-1.5)
    meta = tmp_path / "meta.txt"
    meta.write_text(";FFMETADATA1\ntitle=My Book\nartist=Ann\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\n"
                    "END=4000\ntitle=One\n")
    wav = tmp_path / "src.wav"
    sf.write(str(wav), _tone(4.0), SR)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(wav), "-i", str(meta), "-map_metadata", "1",
                    "-map_chapters", "1", str(tmp_path / "My Book.m4b")], check=True)
    wav.unlink()
    _srt(tmp_path, 1, "One")
    (tmp_path / make_safe_filename("One", 1, str(tmp_path), ".srt")).replace(tmp_path / "My Book.srt")

    data = rr.build_report(str(tmp_path))
    result = data["files"][0]

    assert result["decodes"] and result["marks"] == 1 and result["cover"] is False
    assert result["title"] == "My Book" and result["author"] == "Ann"
    assert -20 < result["lufs"] < -15 and -15 < result["true_peak"] < -9
    assert result["notes"] == [f"loudness {result['lufs']:.1f} LUFS; the target is -30"]
    assert data["chapters"][0]["status"] == "completed" and data["missing"] == 0


def test_combined_book_keeps_positions_when_chapter_files_were_kept(tmp_path):
    flag = {"chunk": 1, "reason": "too short", "text": SENTENCES[1]}
    _book(tmp_path, [_entry(1, flagged_chunks=[flag])], single_file_mode=True, output_format="m4b")
    _audio(tmp_path, 1, "One", "m4b")
    meta = tmp_path / "meta.txt"
    meta.write_text(";FFMETADATA1\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=4000\ntitle=One\n")
    wav = tmp_path / "src.wav"
    sf.write(str(wav), _tone(4.0), SR)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(wav), "-i", str(meta), "-map_metadata", "1",
                    "-map_chapters", "1", str(tmp_path / "My Book.m4b")], check=True)
    _srt(tmp_path, 1, "One")
    (tmp_path / make_safe_filename("One", 1, str(tmp_path), ".srt")).replace(tmp_path / "My Book.srt")

    assert rr.build_report(str(tmp_path))["chapters"][0]["places"][0]["position"] == 1.0


def test_missing_ebur128_filter_degrades_to_a_note(tmp_path, monkeypatch):
    _book(tmp_path, [_entry(1)])
    _audio(tmp_path, 1, "One")
    monkeypatch.setattr(rr, "_FILTER", "no_such_filter_here")
    result = rr.build_report(str(tmp_path))["files"][0]
    assert result["decodes"] and result["lufs"] is None
    assert any("could not be measured" in n for n in result["notes"])


def test_hook_is_off_by_default_and_never_raises(tmp_path, monkeypatch):
    _book(tmp_path, [_entry(1)])
    assert rr.run_review_report(AudiobookConfig(output_dir=str(tmp_path)), print) is None
    assert os.listdir(tmp_path) == ["generation_progress.json"]
    monkeypatch.setattr(rr, "build_report", lambda *_args: 1 / 0)
    config = AudiobookConfig(output_dir=str(tmp_path), review_report=True)
    assert rr.run_review_report(config, lambda _msg: None) is None


def test_command_line_accepts_the_progress_file_or_its_folder(tmp_path, capsys):
    _book(tmp_path, [_entry(1)])
    for target in (tmp_path, tmp_path / "generation_progress.json"):
        assert rr.main([str(target)]) == 0
        assert "My Book - review.html" in capsys.readouterr().out
    assert rr.main([str(tmp_path / "nowhere")]) == 1


def test_command_line_reads_the_progress_file_it_is_given(tmp_path, capsys):
    _book(tmp_path, [_entry(1)])
    renamed = tmp_path / "mybook_progress.json"
    (tmp_path / "generation_progress.json").replace(renamed)
    _book(tmp_path, [_entry(1)], book_title="Another Book")
    assert rr.main([str(renamed)]) == 0
    assert "My Book - review.html" in capsys.readouterr().out


@pytest.mark.parametrize("on, stopped", [(False, False), (True, False), (True, True)])
def test_pipeline_writes_the_report_only_when_asked(tmp_path, on, stopped):
    from audiobook_factory.gpu_pool import GPUPoolManager, ProviderPool
    from audiobook_factory.pipeline import CancelToken, run_pipeline
    from audiobook_factory.text_extractor import ExtractedChapter
    from tests.fixtures.mock_provider import MockTTSProvider

    config = AudiobookConfig(
        book_title="My Book", output_dir=str(tmp_path), output_format="wav", tts_provider_name="mock",
        voice_file=os.path.join(_ROOT, "tests", "fixtures", "audio", "synthetic_voice_reference.wav"),
        max_chapter_retries=0, review_report=on,
    )
    chapters = [ExtractedChapter(num=1, title="One", sentences=[], text=TEXT)]
    manager = GPUPoolManager.instance()
    manager.shutdown()
    manager._pools["mock"] = ProviderPool(lambda dev: MockTTSProvider(config, device=dev), ["cpu"], "mock")
    try:
        cancel = CancelToken()
        if stopped:
            cancel.cancel()
        files = run_pipeline(config, chapters, queue.Queue(), queue.Queue(), cancel)
    finally:
        manager.shutdown()

    assert len(files) == (0 if stopped else 1)
    assert (tmp_path / "My Book - review.html").exists() is on


def test_report_is_written_when_chunks_cannot_be_remade(tmp_path):
    from audiobook_factory.pipeline import run_pipeline
    from audiobook_factory.text_extractor import ExtractedChapter

    _book(tmp_path, [_entry(1)], single_file_mode=True, output_format="wav")
    sf.write(str(tmp_path / "My Book.wav"), _tone(), SR)
    config = AudiobookConfig(
        book_title="My Book", output_dir=str(tmp_path), output_format="wav", tts_provider_name="mock",
        voice_file=os.path.join(_ROOT, "tests", "fixtures", "audio", "synthetic_voice_reference.wav"),
        single_file_mode=True, redo_chunks={1: [0]}, review_report=True,
    )
    logs: "queue.Queue[str]" = queue.Queue()
    run_pipeline(config, [ExtractedChapter(num=1, title="One", sentences=[], text=TEXT)], logs, queue.Queue())

    assert any("Can't remake chunks" in line for line in list(logs.queue))
    assert (tmp_path / "My Book - review.html").exists()
