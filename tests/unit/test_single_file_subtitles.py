"""
test_single_file_subtitles.py
=============================
Single-file mode writes one subtitle file per enabled type for the whole
book, next to the combined audio, with every cue shifted to its place.
No real audio: ``_combine_chapters`` is replaced by a fake.
"""

from __future__ import annotations

import os

import pytest

from audiobook_factory import book_assembly
from audiobook_factory.config import AudiobookConfig
from audiobook_factory.filename_sanitizer import make_safe_filename

_DURATIONS = [10.0, 20.0, 5.0]
_TITLES = {1: "Alpha", 2: "Beta", 3: "Gamma"}
_SRT = "1\n00:00:01,000 --> 00:00:02,000\nline {n}\n\n2\n00:00:03,000 --> 00:00:04,000\nmore {n}\n"
_VTT = "WEBVTT\n\n1\n00:00:01.000 --> 00:00:02.000\nline {n}\n"
_LRC = "[00:01.00]line {n}\n"
_TEXT = {".srt": _SRT, ".vtt": _VTT, ".lrc": _LRC}


@pytest.fixture
def book(tmp_path, monkeypatch):
    cfg = AudiobookConfig(output_dir=str(tmp_path), book_title="Book", output_format="mp3",
                          export_lrc=True, export_srt=True, export_vtt=True)
    audio, subs = [], {}
    for n, title in _TITLES.items():
        path = tmp_path / make_safe_filename(title, n, str(tmp_path), ".mp3")
        path.write_bytes(b"x")
        audio.append(str(path))
        for ext, text in _TEXT.items():
            sub = tmp_path / make_safe_filename(title, n, str(tmp_path), ext)
            sub.write_text(text.format(n=n), encoding="utf-8")
            subs[(n, ext)] = str(sub)
    events: list[str] = []

    def fake_combine(config, files, titles, durations_out=None):
        events.append("combine")
        if durations_out is not None:
            durations_out.extend(_DURATIONS)
        out = tmp_path / "Book.mp3"
        out.write_bytes(b"combined")
        return str(out)

    monkeypatch.setattr(book_assembly, "_combine_chapters", fake_combine)
    monkeypatch.setattr(book_assembly, "_chapters_with_flags", lambda *_a: [])
    monkeypatch.setattr(book_assembly, "_await_subtitle_futures", lambda *_a: events.append("await"))
    return cfg, audio, subs, events, tmp_path


def _run(cfg, audio):
    return book_assembly._combine_single_file(cfg, audio, [1, 2, 3], _TITLES, [], None, "p.json", [], lambda _m: None)


def test_book_subtitles_are_shifted_to_their_place_in_the_book(book):
    cfg, audio, _subs, _events, root = book
    _run(cfg, audio)
    assert "00:00:11,000 --> 00:00:12,000\nline 2" in (root / "Book.srt").read_text()
    assert "00:00:31,000 --> 00:00:32,000\nline 3" in (root / "Book.srt").read_text()
    assert "00:00:11.000 --> 00:00:12.000\nline 2" in (root / "Book.vtt").read_text()
    assert "[00:31.00]line 3" in (root / "Book.lrc").read_text()


def test_srt_numbering_continues_across_chapters(book):
    cfg, audio, _subs, _events, root = book
    _run(cfg, audio)
    numbers = [b.split("\n")[0] for b in (root / "Book.srt").read_text().strip().split("\n\n")]
    assert numbers == ["1", "2", "3", "4", "5", "6"]


def test_chapter_subtitles_removed_only_after_book_files_written(book):
    cfg, audio, subs, _events, _root = book
    result = _run(cfg, audio)
    assert result == [str(_root / "Book.mp3")]
    assert not any(os.path.exists(p) for p in subs.values())
    assert not any(os.path.exists(p) for p in audio)


def test_chapter_files_kept_when_chapters_still_flagged(book, monkeypatch):
    cfg, audio, subs, _events, root = book
    monkeypatch.setattr(book_assembly, "_chapters_with_flags", lambda *_a: [2])
    _run(cfg, audio)
    assert all(os.path.exists(p) for p in subs.values())
    assert all(os.path.exists(p) for p in audio)
    assert (root / "Book.srt").exists()


def test_failed_combine_leaves_everything_in_place(book, monkeypatch):
    cfg, audio, subs, _events, root = book

    def boom(*_a, **_k):
        raise RuntimeError("ffmpeg died")

    monkeypatch.setattr(book_assembly, "_combine_chapters", boom)
    assert _run(cfg, audio) == audio
    assert all(os.path.exists(p) for p in subs.values())
    assert not (root / "Book.srt").exists()


def test_subtitle_merge_failure_keeps_chapter_subtitles(book, monkeypatch):
    cfg, audio, subs, _events, _root = book
    monkeypatch.setattr(book_assembly, "_write_book_subtitles", lambda *_a: [])
    result = _run(cfg, audio)
    assert result == [str(_root / "Book.mp3")]
    assert all(os.path.exists(p) for p in subs.values())


def test_subtitle_futures_are_awaited_before_combining(book):
    cfg, audio, _subs, events, _root = book
    _run(cfg, audio)
    assert events == ["await", "combine"]


def test_only_the_enabled_type_is_merged_and_removed(book):
    cfg, audio, subs, _events, root = book
    cfg.export_lrc = cfg.export_vtt = False
    _run(cfg, audio)
    assert (root / "Book.srt").exists() and not (root / "Book.lrc").exists() and not (root / "Book.vtt").exists()
    for (_n, ext), path in subs.items():
        assert os.path.exists(path) == (ext != ".srt"), path


def test_type_whose_book_file_failed_keeps_its_chapter_files(book, monkeypatch):
    cfg, audio, subs, _events, _root = book
    monkeypatch.setattr(book_assembly, "_write_book_subtitles", lambda *_a: [".srt"])
    _run(cfg, audio)
    for (_n, ext), path in subs.items():
        assert os.path.exists(path) == (ext != ".srt"), path
