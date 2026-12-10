"""
retail_check.py
===============
An ACX / Findaway-style technical check of the finished files, as a report.

It never changes audio and never blocks or fails a run: failures are listed
in ``"<Book> - retail check.txt"`` next to the book and logged.

Limits (ACX audio submission requirements, acx.com/help; the page could not
be re-fetched when this was written, so they come from the published
requirements as last known):

* overall RMS between -23 dB and -18 dB,
* peaks no higher than -3 dB,
* noise floor no higher than -60 dB RMS,
* 0.5 to 1 second of room tone at the start and 1 to 5 seconds at the end,
* at most 120 minutes per file,
* MP3: 192 kbps or higher CBR, 44.1 kHz; mono and stereo are both accepted,
  but all files of a book should use the same one.

The room-tone and noise-floor rules are measured on 100 ms windows.
"""

from __future__ import annotations

import logging
import math
import os
import subprocess
from dataclasses import asdict, dataclass
from typing import Callable, Iterable, Iterator

import numpy as np

from audiobook_factory.loudness import true_peak

logger = logging.getLogger(__name__)

_RMS_MIN_DB: float = -23.0
_RMS_MAX_DB: float = -18.0
_PEAK_MAX_DB: float = -3.0
_NOISE_FLOOR_MAX_DB: float = -60.0
_HEAD_SECONDS: tuple[float, float] = (0.5, 1.0)
_TAIL_SECONDS: tuple[float, float] = (1.0, 5.0)
_MP3_MIN_KBPS: int = 192
_MP3_SAMPLE_RATE: int = 44100
_MAX_FILE_MINUTES: float = 120.0

_WINDOW_SECONDS: float = 0.1
# A window above this level is speech, not room tone.
_SPEECH_DB: float = -50.0
# Below this a window is digital silence, not room tone.
_DIGITAL_SILENCE_DB: float = -100.0
_ANALYSIS_RATE: int = 44100
_READ_SECONDS: int = 10
_REPORT_SUFFIX: str = " - retail check.txt"


@dataclass
class CheckResult:
    """One rule: its name, whether it passed, the measured value and the requirement."""

    name: str
    passed: bool
    value: str
    requirement: str


def _db(linear: float) -> float:
    return 20.0 * math.log10(max(float(linear), 1e-12))


def _analyze(blocks: Iterable[np.ndarray], sr: int) -> dict:
    """Streams mono blocks into overall RMS, true peak and per-window RMS (dB)."""
    window = max(1, int(round(sr * _WINDOW_SECONDS)))
    sumsq, count, peak = 0.0, 0, 0.0
    windows: list[float] = []
    carry = np.zeros(0, dtype=np.float64)
    for block in blocks:
        block = np.asarray(block, dtype=np.float32)
        if block.size == 0:
            continue
        sumsq += float(np.sum(block.astype(np.float64) ** 2))
        count += block.size
        peak = max(peak, true_peak(block, sr))
        data = np.concatenate([carry, block.astype(np.float64)])
        usable = (data.size // window) * window
        if usable:
            means = np.mean(data[:usable].reshape(-1, window) ** 2, axis=1)
            windows.extend(_db(math.sqrt(m)) for m in means)
        carry = data[usable:]
    if carry.size >= window // 2:
        windows.append(_db(math.sqrt(float(np.mean(carry ** 2)))))
    return {
        "rms_db": _db(math.sqrt(sumsq / count)) if count else -math.inf,
        "peak_db": _db(peak) if count else -math.inf,
        "windows": windows,
        "seconds": count / sr,
    }


def _edge_silence(windows: list[float], from_end: bool) -> tuple[float, float]:
    """``(seconds below the speech level, loudest level in that stretch in dB)`` at one end."""
    seq = windows[::-1] if from_end else windows
    quiet = 0
    for level in seq:
        if level > _SPEECH_DB:
            break
        quiet += 1
    level = max(seq[:quiet]) if quiet else -math.inf
    return quiet * _WINDOW_SECONDS, level


_SHORT_FILE_SECONDS: float = 10.0
_SHORT_FILE_TOLERANCE_KBPS: int = 2


def _range_check(name: str, seconds: float, level_db: float, limits: tuple[float, float]) -> CheckResult:
    low, high = limits
    digital = level_db < _DIGITAL_SILENCE_DB
    # Half a window of slack: windows are 100 ms wide.
    ok = low - _WINDOW_SECONDS / 2 <= seconds <= high + _WINDOW_SECONDS / 2 and not digital
    note = " (digital silence, not room tone)" if digital and seconds else ""
    return CheckResult(name, ok, f"{seconds:.1f} s{note}", f"{low:g}-{high:g} s of room tone")


def check_audio(blocks: Iterable[np.ndarray] | np.ndarray, sr: int) -> list[CheckResult]:
    """Runs the level, noise-floor and room-tone rules on mono audio.

    Parameters
    ----------
    blocks : np.ndarray or iterable of np.ndarray
        The signal, whole or in consecutive blocks.
    sr : int
        Sample rate in Hz.
    """
    stats = _analyze([blocks] if isinstance(blocks, np.ndarray) else blocks, sr)
    windows = stats["windows"]
    floor = min(windows) if windows else -math.inf
    head_s, head_db = _edge_silence(windows, from_end=False)
    tail_s, tail_db = _edge_silence(windows, from_end=True)
    return [
        CheckResult("RMS level", _RMS_MIN_DB <= stats["rms_db"] <= _RMS_MAX_DB,
                    f"{stats['rms_db']:.1f} dBFS", f"{_RMS_MIN_DB:g} to {_RMS_MAX_DB:g} dBFS"),
        CheckResult("Peak", stats["peak_db"] <= _PEAK_MAX_DB,
                    f"{stats['peak_db']:.1f} dBFS", f"at most {_PEAK_MAX_DB:g} dBFS"),
        CheckResult("Noise floor", floor <= _NOISE_FLOOR_MAX_DB,
                    f"{floor:.1f} dBFS", f"at most {_NOISE_FLOOR_MAX_DB:g} dBFS (quietest 100 ms)"),
        _range_check("Room tone at start", head_s, head_db, _HEAD_SECONDS),
        _range_check("Room tone at end", tail_s, tail_db, _TAIL_SECONDS),
        CheckResult("Length", stats["seconds"] <= _MAX_FILE_MINUTES * 60,
                    f"{stats['seconds'] / 60:.1f} min", f"at most {_MAX_FILE_MINUTES:g} minutes per file"),
    ]


def check_mp3_params(
    bitrate_bps: int, sample_rate: int, is_cbr: bool, duration_s: float = math.inf,
) -> list[CheckResult]:
    """The MP3 encoding rules, from values read out of the file.

    The bitrate of a file under ``_SHORT_FILE_SECONDS`` is an estimate (191 for
    a 192 kbps encode), so it gets ``_SHORT_FILE_TOLERANCE_KBPS`` of slack.
    """
    slack = _SHORT_FILE_TOLERANCE_KBPS if duration_s < _SHORT_FILE_SECONDS else 0
    return [
        CheckResult("MP3 bitrate", is_cbr and bitrate_bps >= (_MP3_MIN_KBPS - slack) * 1000,
                    f"{bitrate_bps // 1000} kbps {'CBR' if is_cbr else 'not CBR'}",
                    f"CBR, at least {_MP3_MIN_KBPS} kbps"),
        CheckResult("MP3 sample rate", sample_rate == _MP3_SAMPLE_RATE,
                    f"{sample_rate} Hz", f"{_MP3_SAMPLE_RATE} Hz"),
    ]


def _read_mp3(path: str) -> tuple[list[CheckResult], int]:
    """MP3 rule results and the channel count, read with mutagen."""
    from mutagen.mp3 import MP3, BitrateMode

    info = MP3(path).info
    results = check_mp3_params(
        int(info.bitrate), int(info.sample_rate), info.bitrate_mode == BitrateMode.CBR, float(info.length or 0),
    )
    return results, int(info.channels)


def _decoded_blocks(path: str) -> Iterator[np.ndarray]:
    """Decodes *path* to mono 44.1 kHz float blocks with ffmpeg."""
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(_ANALYSIS_RATE), "-f", "f32le", "-"]
    size = _ANALYSIS_RATE * _READ_SECONDS * 4
    decoded = 0
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        assert proc.stdout is not None
        while True:
            data = proc.stdout.read(size)
            if not data:
                break
            decoded += len(data)
            yield np.frombuffer(data[: len(data) // 4 * 4], dtype="<f4")
        code = proc.wait()
    if code != 0 or decoded == 0:
        # Reported as "could not be checked", not as a file that fails every level rule.
        raise RuntimeError(f"ffmpeg could not decode the audio (exit code {code})")


def check_file(path: str) -> dict:
    """All rules for one file: ``{"passed", "channels", "checks": [CheckResult dicts]}``."""
    checks = check_audio(_decoded_blocks(path), _ANALYSIS_RATE)
    channels = 0
    if path.lower().endswith(".mp3"):
        mp3_checks, channels = _read_mp3(path)
        checks += mp3_checks
    return {"passed": all(c.passed for c in checks), "channels": channels, "checks": [asdict(c) for c in checks]}


def format_report(
    title: str, files: dict[str, dict], channels_consistent: bool, notes: Iterable[str] = (),
) -> str:
    """Plain-text report for :func:`check_files` results; *notes* are settings advice."""
    lines = [f"Retail check: {title}", "Report only; nothing was changed. Limits follow ACX's audio requirements.", ""]
    lines += [*notes, ""] if notes else []
    for name, result in files.items():
        if "error" in result:
            lines.append(f"{name}: COULD NOT BE CHECKED ({result['error']})")
        else:
            lines.append(f"{name}: {'PASS' if result['passed'] else 'FAIL'}")
        for c in result.get("checks", []):
            lines.append(f"  [{'ok' if c['passed'] else 'FAIL'}] {c['name']}: {c['value']} (needs {c['requirement']})")
        lines.append("")
    if not channels_consistent:
        lines.append("Channel count differs between files; use all mono or all stereo.")
    return "\n".join(lines).rstrip() + "\n"


def check_files(paths: list[str], check: Callable[[str], dict] | None = None) -> dict:
    """Checks every file; a file that cannot be read is reported, not raised.

    Returns
    -------
    dict
        ``{"passed", "channels_consistent", "files": {name: result}}``.
    """
    check = check or check_file
    files: dict[str, dict] = {}
    for path in paths:
        try:
            files[os.path.basename(path)] = check(path)
        except Exception as exc:  # report-only: any failure is a line in the report
            files[os.path.basename(path)] = {"passed": False, "error": str(exc), "checks": []}
    channels = {r["channels"] for r in files.values() if r.get("channels")}
    consistent = len(channels) <= 1
    return {
        "passed": consistent and all(r["passed"] for r in files.values()),
        "channels_consistent": consistent,
        "files": files,
    }


def run_retail_check(config, files: list[str], log: Callable[[str], None]) -> dict | None:
    """Pipeline hook: checks *files* when ``config.retail_check`` is on; never raises.

    Writes ``"<Book> - retail check.txt"`` in the output folder and logs the verdict.
    Returns the result dict, or None when the check is off or nothing was written.
    """
    if not getattr(config, "retail_check", False) or not files:
        return None
    try:
        result = check_files(list(files))
        notes = []
        bitrate = int(getattr(config, "bitrate_kbps", 0) or 0)
        if str(getattr(config, "output_format", "")).lower() == "mp3" and bitrate < _MP3_MIN_KBPS:
            notes.append(
                f"Note: the MP3 bitrate setting is {bitrate} kbps; ACX needs at least {_MP3_MIN_KBPS} kbps CBR. "
                f"Set Bitrate to {_MP3_MIN_KBPS} or more (CLI: --bitrate {_MP3_MIN_KBPS}) and generate again."
            )
        report = format_report(config.book_title, result["files"], result["channels_consistent"], notes)
        from audiobook_factory.filename_sanitizer import _sanitize_base_name

        path = os.path.join(config.output_dir, _sanitize_base_name(config.book_title) + _REPORT_SUFFIX)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(report)
        unchecked = [n for n, r in result["files"].items() if "error" in r]
        failed = [n for n, r in result["files"].items() if not r["passed"] and "error" not in r]
        verdict = f"{len(failed)} file(s) fail" if failed else ("no failures" if unchecked else "all files pass")
        if unchecked:
            verdict += f", {len(unchecked)} could not be checked"
        log(f"[Pipeline] Retail check: {verdict} - see {os.path.basename(path)}")
        return result
    except Exception as exc:
        logger.warning("Retail check failed: %s", exc)
        return None
