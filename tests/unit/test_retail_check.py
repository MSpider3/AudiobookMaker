"""Retail (ACX-style) check on synthetic audio; report only, never raises."""

from __future__ import annotations

import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from audiobook_factory import retail_check as rc
from audiobook_factory.config import AudiobookConfig

SR = 44100


def _db(x: float) -> float:
    return 10 ** (x / 20)


def _noise(seconds: float, level_db: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(int(seconds * SR))
    return (x / np.sqrt(np.mean(x ** 2)) * _db(level_db)).astype(np.float32)


def _speech(seconds: float, rms_db: float) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    tone = np.sin(2 * np.pi * 220 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))
    return (tone / np.sqrt(np.mean(tone ** 2)) * _db(rms_db)).astype(np.float32)


def _good(head=0.7, tail=2.0) -> np.ndarray:
    return np.concatenate([_noise(head, -70), _speech(6, -20.5), _noise(tail, -70, 1)])


def _by_name(audio) -> dict[str, rc.CheckResult]:
    return {c.name: c for c in rc.check_audio(audio, SR)}


def test_compliant_audio_passes_every_rule():
    checks = _by_name(_good())
    assert all(c.passed for c in checks.values()), {n: c.value for n, c in checks.items() if not c.passed}


def test_rms_too_loud_and_too_quiet_fail():
    assert not _by_name(np.concatenate([_noise(0.7, -70), _speech(6, -12), _noise(2, -70)]))["RMS level"].passed
    assert not _by_name(np.concatenate([_noise(0.7, -70), _speech(6, -30), _noise(2, -70)]))["RMS level"].passed


def test_peak_above_minus_three_fails():
    audio = _good()
    audio[SR] = 0.9
    assert not _by_name(audio)["Peak"].passed


def test_noisy_floor_fails():
    audio = np.concatenate([_noise(0.7, -50), _speech(6, -20.5), _noise(2, -50)])
    assert not _by_name(audio)["Noise floor"].passed


def test_room_tone_lengths():
    assert not _by_name(_good(head=0.2))["Room tone at start"].passed
    assert not _by_name(_good(head=2.5))["Room tone at start"].passed
    assert not _by_name(_good(tail=0.3))["Room tone at end"].passed
    assert not _by_name(_good(tail=8))["Room tone at end"].passed


def test_digital_silence_is_not_room_tone():
    audio = np.concatenate([np.zeros(int(0.7 * SR), np.float32), _speech(6, -20.5), _noise(2, -70)])
    assert not _by_name(audio)["Room tone at start"].passed


def test_blocks_give_same_result_as_whole_signal():
    audio = _good()
    parts = np.array_split(audio, 7)
    whole = {c.name: c.passed for c in rc.check_audio(audio, SR)}
    assert {c.name: c.passed for c in rc.check_audio(parts, SR)} == whole


def test_mp3_params():
    assert all(c.passed for c in rc.check_mp3_params(192_000, 44100, True))
    assert all(c.passed for c in rc.check_mp3_params(256_000, 44100, True))
    assert not rc.check_mp3_params(128_000, 44100, True)[0].passed
    assert not rc.check_mp3_params(192_000, 44100, False)[0].passed
    assert not rc.check_mp3_params(192_000, 22050, True)[1].passed


def test_check_files_reports_unreadable_file_and_channel_mismatch():
    fake = {
        "a.mp3": {"passed": True, "channels": 1, "checks": []},
        "b.mp3": {"passed": True, "channels": 2, "checks": []},
    }

    def check(path):
        if path.endswith("bad.mp3"):
            raise OSError("boom")
        return fake[os.path.basename(path)]

    result = rc.check_files(["/x/a.mp3", "/x/b.mp3", "/x/bad.mp3"], check)
    assert not result["passed"] and not result["channels_consistent"]
    assert result["files"]["bad.mp3"]["error"] == "boom"
    report = rc.format_report("Book", result["files"], result["channels_consistent"])
    assert "bad.mp3: COULD NOT BE CHECKED (boom)" in report and "bad.mp3: FAIL" not in report


def test_run_retail_check_is_off_by_default(tmp_path):
    cfg = AudiobookConfig(output_dir=str(tmp_path), book_title="Book")
    assert rc.run_retail_check(cfg, [str(tmp_path / "a.mp3")], lambda m: None) is None
    assert list(tmp_path.iterdir()) == []


def test_run_retail_check_writes_report_and_never_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(rc, "check_file", lambda p: {"passed": False, "channels": 1, "checks": [
        {"name": "Peak", "passed": False, "value": "-1.0 dBFS", "requirement": "at most -3 dBFS"}]})
    logs: list[str] = []
    cfg = AudiobookConfig(output_dir=str(tmp_path), book_title="Book", retail_check=True)
    result = rc.run_retail_check(cfg, [str(tmp_path / "a.mp3")], logs.append)
    assert result is not None and not result["passed"]
    report = (tmp_path / "Book - retail check.txt").read_text(encoding="utf-8")
    assert "a.mp3: FAIL" in report and "Peak" in report
    assert logs and "1 file(s) fail" in logs[0]

    cfg_bad = AudiobookConfig(output_dir=str(tmp_path / "missing" / "dir"), book_title="Book", retail_check=True)
    assert rc.run_retail_check(cfg_bad, ["x.mp3"], logs.append) is None



def test_a_file_ffmpeg_cannot_decode_is_reported_as_not_checked(tmp_path):
    bad = tmp_path / "broken.mp3"
    bad.write_bytes(b"not audio at all")
    result = rc.check_files([str(bad)])
    assert "error" in result["files"]["broken.mp3"]
    assert "COULD NOT BE CHECKED" in rc.format_report("Book", result["files"], True)


def test_files_over_120_minutes_fail_the_length_rule(monkeypatch):
    # 121 minutes at a low sample rate keeps the test fast; only the length matters here.
    monkeypatch.setattr(rc, "true_peak", lambda block, sr: float(np.max(np.abs(block))))
    rate = 1000
    blocks = (np.full(60 * rate, 0.01, np.float32) for _ in range(121))
    length = {c.name: c for c in rc.check_audio(blocks, rate)}["Length"]
    assert not length.passed and "121.0 min" in length.value
    assert _by_name(_good())["Length"].passed


def test_report_says_which_bitrate_setting_to_change(tmp_path, monkeypatch):
    monkeypatch.setattr(rc, "check_file", lambda p: {"passed": True, "channels": 1, "checks": []})
    cfg = AudiobookConfig(output_dir=str(tmp_path), book_title="Book", retail_check=True,
                          output_format="mp3", bitrate_kbps=64)
    rc.run_retail_check(cfg, [str(tmp_path / "a.mp3")], lambda m: None)
    report = (tmp_path / "Book - retail check.txt").read_text(encoding="utf-8")
    assert "64 kbps" in report and "--bitrate 192" in report


def test_short_mp3_estimate_of_191_kbps_passes_but_a_long_one_does_not():
    short = rc.check_mp3_params(191_000, 44100, True, duration_s=3.0)
    long = rc.check_mp3_params(191_000, 44100, True, duration_s=600.0)
    assert short[0].passed and not long[0].passed
    assert not rc.check_mp3_params(128_000, 44100, True, duration_s=3.0)[0].passed
