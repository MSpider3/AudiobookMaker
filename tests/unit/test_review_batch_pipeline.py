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

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from audiobook_factory.pipeline import (
    AudiobookConfig,
    _MAX_TRANSCRIPT_BYTES,
    _apply_pronunciation,
    _chapters_missing_output,
    _get_chapter_parallelism,
    _transcript_from_file,
)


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

    def test_refuses_file_in_other_directory(self, tmp_path):
        clip = self._clip(tmp_path)
        other = tmp_path / "sub"
        other.mkdir()
        (other / "words.txt").write_text("secret", encoding="utf-8")
        assert _transcript_from_file(str(other / "words.txt"), clip) is None

    def test_refuses_dotdot_escape(self, tmp_path):
        sub = tmp_path / "sub"
        sub.mkdir()
        clip = str(sub / "voice.wav")
        (tmp_path / "words.txt").write_text("secret", encoding="utf-8")
        assert _transcript_from_file(str(sub / ".." / "words.txt"), clip) is None

    def test_refuses_non_txt_suffix(self, tmp_path):
        clip = self._clip(tmp_path)
        (tmp_path / "words.json").write_text("{}", encoding="utf-8")
        assert _transcript_from_file(str(tmp_path / "words.json"), clip) is None

    def test_refuses_empty_and_oversized_files(self, tmp_path):
        clip = self._clip(tmp_path)
        (tmp_path / "empty.txt").write_text("", encoding="utf-8")
        (tmp_path / "big.txt").write_text("a" * (_MAX_TRANSCRIPT_BYTES + 1), encoding="utf-8")
        assert _transcript_from_file(str(tmp_path / "empty.txt"), clip) is None
        assert _transcript_from_file(str(tmp_path / "big.txt"), clip) is None

    def test_refuses_symlink_pointing_elsewhere(self, tmp_path):
        clip_dir = tmp_path / "clip"
        clip_dir.mkdir()
        target = tmp_path / "secret.txt"
        target.write_text("secret", encoding="utf-8")
        link = clip_dir / "words.txt"
        link.symlink_to(target)
        assert _transcript_from_file(str(link), str(clip_dir / "voice.wav")) is None

    def test_refuses_without_a_voice_clip(self, tmp_path):
        (tmp_path / "words.txt").write_text("hello", encoding="utf-8")
        assert _transcript_from_file(str(tmp_path / "words.txt"), "") is None


class TestApplyPronunciation:
    def test_normal_regex_still_applies(self):
        assert _apply_pronunciation("Dr. Who", {r"Dr\.": "Doctor"}) == "Doctor Who"

    def test_alternation_group_is_allowed_as_regex(self):
        assert _apply_pronunciation("aa b", {"(a|aa)+": "X"}) == "X b"

    def test_nested_quantifier_is_literal_and_fast(self):
        text = "a" * 40 + "!"
        start = time.monotonic()
        assert _apply_pronunciation(text, {"(a+)+$": "X"}) == text
        assert time.monotonic() - start < 1.0

    def test_nested_quantifier_pattern_text_is_replaced_literally(self):
        assert _apply_pronunciation("see (a+)+ here", {"(a+)+": "X"}) == "see X here"

    def test_overlong_pattern_is_literal(self):
        pattern = "a.*" * 100  # 300 chars
        assert _apply_pronunciation("aaa", {pattern: "X"}) == "aaa"

    def test_invalid_pattern_still_falls_back_to_literal(self):
        assert _apply_pronunciation("a(b", {"(b": "X"}) == "aX"


class TestParallelModeDefault:
    def test_dataclass_default_is_auto(self):
        assert AudiobookConfig().parallel_mode == "auto"

    def test_missing_config_uses_auto(self):
        class _Pool:
            device_count = 2

        assert _get_chapter_parallelism(_Pool(), None) == 2
