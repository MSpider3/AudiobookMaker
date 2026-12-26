"""
test_review_batch_pipeline.py
=============================
Review fixes in ``pipeline.py``: single-file data loss guard, transcript file
restrictions, pronunciation ReDoS guard, default ``parallel_mode``.
"""

from __future__ import annotations

import os
import sys
import time

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from audiobook_factory import chapter_text
from audiobook_factory.pipeline import AudiobookConfig, _chapters_missing_output, _get_chapter_parallelism
from audiobook_factory.book_assembly import _combined_book_path, _newest_chapter_file_mtime
from audiobook_factory.chapter_text import _apply_pronunciation
from audiobook_factory.voice_inputs import _MAX_TRANSCRIPT_BYTES, _transcript_from_file


class TestChaptersMissingOutput:
    def test_all_chapters_produced_means_nothing_missing(self):
        status = {1: "completed", 2: "completed"}
        assert _chapters_missing_output(status, [(1, None), (2, None)], {"a.mp3": 1, "b.mp3": 2}) == []

    def test_failed_chapter_is_reported(self):
        status = {1: "completed", 2: "failed", 3: "completed"}
        tasks = [(1, None), (2, None), (3, None)]
        assert _chapters_missing_output(status, tasks, {"a.mp3": 1, "c.mp3": 3}) == [2]

    def test_subset_run_reports_completed_chapters_outside_the_run(self):
        status = {1: "completed", 2: "pending", 3: "completed"}
        assert _chapters_missing_output(status, [(2, None)], {"b.mp3": 2}) == [1, 3]

    def test_stale_pending_entries_from_another_selection_do_not_block(self):
        status = {1: "completed", 2: "completed", 9: "pending"}
        tasks = [(1, None), (2, None)]
        assert _chapters_missing_output(status, tasks, {"a.mp3": 1, "b.mp3": 2}) == []


class TestTranscriptFromFile:
    def _clip(self, tmp_path):
        clip = tmp_path / "voice.wav"
        clip.write_bytes(b"RIFF")
        return str(clip)

    def test_reads_txt_next_to_clip(self, tmp_path):
        clip = self._clip(tmp_path)
        (tmp_path / "words.txt").write_text("hello there", encoding="utf-8")
        assert _transcript_from_file(str(tmp_path / "words.txt"), clip) == "hello there"

    def test_empty_txt_next_to_clip_clears_the_transcript(self, tmp_path):
        clip = self._clip(tmp_path)
        (tmp_path / "empty.txt").write_text("", encoding="utf-8")
        assert _transcript_from_file(str(tmp_path / "empty.txt"), clip) == ""

    def test_value_that_is_not_a_file_is_none(self, tmp_path):
        assert _transcript_from_file(str(tmp_path / "missing.txt"), self._clip(tmp_path)) is None

    def test_refuses_file_in_other_directory(self, tmp_path):
        clip = self._clip(tmp_path)
        other = tmp_path / "sub"
        other.mkdir()
        (other / "words.txt").write_text("secret", encoding="utf-8")
        assert _transcript_from_file(str(other / "words.txt"), clip) == ""

    def test_refuses_dotdot_escape(self, tmp_path):
        sub = tmp_path / "sub"
        sub.mkdir()
        clip = str(sub / "voice.wav")
        (tmp_path / "words.txt").write_text("secret", encoding="utf-8")
        assert _transcript_from_file(str(sub / ".." / "words.txt"), clip) == ""

    def test_refuses_non_txt_suffix(self, tmp_path):
        clip = self._clip(tmp_path)
        (tmp_path / "words.json").write_text("{}", encoding="utf-8")
        assert _transcript_from_file(str(tmp_path / "words.json"), clip) == ""

    def test_refuses_oversized_file(self, tmp_path):
        clip = self._clip(tmp_path)
        (tmp_path / "big.txt").write_text("a" * (_MAX_TRANSCRIPT_BYTES + 1), encoding="utf-8")
        assert _transcript_from_file(str(tmp_path / "big.txt"), clip) == ""

    def test_refuses_symlink_pointing_elsewhere(self, tmp_path):
        clip_dir = tmp_path / "clip"
        clip_dir.mkdir()
        target = tmp_path / "secret.txt"
        target.write_text("secret", encoding="utf-8")
        link = clip_dir / "words.txt"
        link.symlink_to(target)
        assert _transcript_from_file(str(link), str(clip_dir / "voice.wav")) == ""

    def test_refuses_without_a_voice_clip(self, tmp_path):
        (tmp_path / "words.txt").write_text("hello", encoding="utf-8")
        assert _transcript_from_file(str(tmp_path / "words.txt"), "") == ""


class TestApplyPronunciation:
    @pytest.fixture(autouse=True)
    def _short_timeout(self, monkeypatch):
        monkeypatch.setattr(chapter_text, "_PRONUNCIATION_REGEX_TIMEOUT_SEC", 0.2)

    def test_normal_regex_still_applies(self):
        assert _apply_pronunciation("Dr. Who", {r"\bDr\.": "Doctor"}) == "Doctor Who"
        assert _apply_pronunciation("colour", {"(?i)colou?r": "X"}) == "X"

    def test_backreference_replacement_works(self):
        assert _apply_pronunciation("12 km", {r"(\d+) *km": r"\1 kilometres"}) == "12 kilometres"
        assert _apply_pronunciation("12 km", {r"(?P<n>\d+) km": r"\g<n>K"}) == "12K"

    def test_catastrophic_patterns_time_out_and_leave_text_unchanged(self):
        text = "a" * 40 + "!"
        for pattern in ("(a+)+$", "(a?a?)+b", "(?x)(a+) +$", "(a|aa)+$"):
            start = time.monotonic()
            assert _apply_pronunciation(text, {pattern: "X"}) == text
            assert time.monotonic() - start < 3.0

    def test_polynomial_pattern_times_out_and_leaves_text_unchanged(self):
        text = " " * 5000 + "x"
        start = time.monotonic()
        assert _apply_pronunciation(text, {r"\s*\s*\s*\s*$": "X"}) == text
        assert time.monotonic() - start < 3.0

    def test_timed_out_pattern_is_replaced_literally(self):
        text = "a" * 40 + "! see (a|aa)+$"  # the regex backtracks exponentially; its text is replaced literally
        assert _apply_pronunciation(text, {"(a|aa)+$": "X"}) == "a" * 40 + "! see X"

    def test_overlong_pattern_is_literal(self):
        pattern = "a" * 150 + "b?" * 60  # 270 chars; as a regex it matches 150 a's
        text = "a" * 150
        assert _apply_pronunciation(text, {pattern: "X"}) == text

    def test_invalid_pattern_still_falls_back_to_literal(self):
        assert _apply_pronunciation("a(b", {"(b": "X"}) == "aX"


class TestParallelModeDefault:
    def test_dataclass_default_is_auto(self):
        assert AudiobookConfig().parallel_mode == "auto"

    def test_missing_config_uses_auto(self):
        class _Pool:
            device_count = 2

        assert _get_chapter_parallelism(_Pool(), None) == 2


class TestAlreadyCompleteDecision:
    def _setup(self, tmp_path):
        from audiobook_factory.filename_sanitizer import make_safe_filename
        from audiobook_factory.text_extractor import ExtractedChapter

        config = AudiobookConfig(output_dir=str(tmp_path), output_format="mp3")
        tasks = [(n, ExtractedChapter(num=n, title=f"Part {n}", text="x", sentences=[])) for n in (1, 2)]
        names = [make_safe_filename(ch.title, n, str(tmp_path), ".mp3") for n, ch in tasks]
        return config, tasks, names

    def test_no_chapter_files_means_book_is_complete(self, tmp_path):
        config, tasks, _names = self._setup(tmp_path)
        assert _newest_chapter_file_mtime(config, tasks) is None

    def test_leftover_chapter_file_blocks_the_early_return(self, tmp_path):
        config, tasks, names = self._setup(tmp_path)
        (tmp_path / names[1]).write_bytes(b"x")
        assert _newest_chapter_file_mtime(config, tasks) is not None


class TestSingleFileWithFailedChapter:
    """Mock provider, CPU: a failed chapter must not cost its neighbours their files."""

    def test_failed_chapter_keeps_chapter_files_and_writes_no_book(self, tmp_path):
        import queue

        import numpy as np

        from audiobook_factory.gpu_pool import GPUPoolManager, ProviderPool
        from audiobook_factory.pipeline import run_pipeline
        from audiobook_factory.text_extractor import ExtractedChapter
        from tests.fixtures.mock_provider import MockTTSProvider

        class SilentOnMarker(MockTTSProvider):
            def _generate_synthetic_waveform(self, text, sample_rate=24000):
                signal, duration = super()._generate_synthetic_waveform(text, sample_rate)
                return (np.zeros_like(signal), duration) if "SILENTMARKER" in text else (signal, duration)

        voice = os.path.join(_ROOT, "tests", "fixtures", "audio", "synthetic_voice_reference.wav")
        config = AudiobookConfig(
            book_title="FailBook", voice_file=voice, output_dir=str(tmp_path), output_format="wav",
            tts_provider_name="mock", export_lrc=False, max_chapter_retries=0, retry_failed_at_end=False,
            verify_chunks="duration", verify_max_retries=1, single_file_mode=True,
        )
        chapters = [
            ExtractedChapter(num=n, title=f"Part {n}", sentences=[],
                             text=("SILENTMARKER " if n == 2 else "") + f"This is part {n}. It has two sentences.")
            for n in (1, 2, 3)
        ]
        manager = GPUPoolManager.instance()
        manager.shutdown()
        manager._pools["mock"] = ProviderPool(lambda dev: SilentOnMarker(config, device=dev), ["cpu"], "mock")
        try:
            files = run_pipeline(config, chapters, queue.Queue(), queue.Queue())
        finally:
            manager.shutdown()

        assert len(files) == 2 and all(os.path.exists(path) for path in files)
        assert not os.path.exists(_combined_book_path(config))
