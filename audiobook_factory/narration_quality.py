"""Screen rendered narration and prepare blind A/B listening pairs."""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from pathlib import Path
from statistics import median
from typing import TypedDict


class ClipReport(TypedDict):
    """Measurements in seconds, dBFS and hertz, with missing values set to None."""

    flags: list[str]
    duration: float | None
    rms_db: float | None
    pitch_hz: float | None


def _pitch(audio, sample_rate: int, np) -> float | None:
    # Use the loudest channel so phase cancellation cannot hide a signal.
    channel = audio[:, np.argmax(np.mean(np.square(audio, dtype="float64"), axis=0))]
    stride = max(1, sample_rate // 8000)
    channel = channel[::stride].astype("float64")
    rate = sample_rate / stride
    size = round(rate * 0.06)
    if len(channel) < size:
        return None

    min_lag = max(1, math.ceil(rate / 500))
    max_lag = min(size // 2, math.floor(rate / 65))
    if max_lag <= min_lag:
        return None

    estimates = []
    starts = np.linspace(0, len(channel) - size, min(32, len(channel) // size), dtype=int)
    for start in starts:
        window = channel[start:start + size]
        window = window - np.mean(window)
        if np.mean(window ** 2) < 1e-6:
            continue
        lags = np.arange(max_lag + 2)
        sums = np.concatenate(([0.0], np.cumsum(window ** 2)))
        overlap = np.sqrt(sums[size - lags] * (sums[size] - sums[lags]))
        corr = np.correlate(window, window, mode="full")[size - 1:size + max_lag + 1]
        corr = np.divide(corr, overlap, out=np.zeros_like(corr), where=overlap > 0)
        peaks = np.flatnonzero(
            (corr[min_lag:max_lag + 1] > corr[min_lag - 1:max_lag])
            & (corr[min_lag:max_lag + 1] >= corr[min_lag + 1:max_lag + 2])
        ) + min_lag
        if peaks.size and corr[peaks].max() >= 0.75:
            # Prefer the shortest strong period over its integer multiples.
            threshold = max(0.75, float(corr[peaks].max()) * 0.9)
            lag = peaks[corr[peaks] >= threshold][0]
            estimates.append(rate / int(lag))
    return median(estimates) if estimates else None


def inspect_clip(path: Path) -> ClipReport:
    """Read an audio clip and report signal issues and rough pitch on the CPU."""
    report: ClipReport = {"flags": [], "duration": None, "rms_db": None, "pitch_hz": None}
    flags = report["flags"]
    if not path.is_file():
        flags.append("missing_audio")
        return report
    try:
        import numpy as np
        import soundfile
    except (ImportError, OSError):
        flags.append("analysis_unavailable")
        return report

    try:
        audio, sample_rate = soundfile.read(path, dtype="float32", always_2d=True)
    except (OSError, RuntimeError, ValueError):
        flags.append("unreadable_audio")
        return report

    report["duration"] = len(audio) / sample_rate
    if not audio.size:
        flags.append("empty_audio")
        return report
    if not np.isfinite(audio).all():
        flags.append("nonfinite_audio")
        return report

    power = float(np.mean(np.square(audio, dtype="float64")))
    report["rms_db"] = 10 * math.log10(power) if power > 0 else None
    peak = float(np.max(np.abs(audio)))
    if peak <= 0.001:
        flags.append("silent")
    else:
        report["pitch_hz"] = _pitch(audio, sample_rate, np)
    # Near-full-scale peaks alone may be clean. Look for a flat top or bottom.
    pairs = (np.abs(audio[:-1]) >= 0.999) & (audio[:-1] == audio[1:])
    if peak > 1 or np.any(np.count_nonzero(pairs, axis=0) >= max(1, len(audio) * 0.005)):
        flags.append("clipping")
    return report


def continuity(reports: list[ClipReport]) -> None:
    """Append level and pitch outlier flags against a chapter's usable clips."""
    outlier_flags = {"level_outlier", "pitch_outlier"}
    for report in reports:
        report["flags"][:] = [flag for flag in report["flags"] if flag not in outlier_flags]

    usable = [report for report in reports if not report["flags"]]
    for metric, flag, tolerance in (
        ("rms_db", "level_outlier", 8.0),
        ("pitch_hz", "pitch_outlier", math.log2(1.65)),
    ):
        values = []
        for report in usable:
            value = report[metric]
            if value is not None:
                values.append((report, math.log2(value) if metric == "pitch_hz" else value))
        if len(values) < 3:
            continue
        center = median(value for _, value in values)
        for report, value in values:
            if abs(value - center) > tolerance:
                report["flags"].append(flag)


def make_blind_pair(first: Path, second: Path, output_dir: Path, key: Path) -> None:
    """Copy the sources to randomly ordered A.wav and B.wav and save the key separately."""
    if first.samefile(second):
        raise ValueError("Supply two different WAV files.")
    if key.resolve().is_relative_to(output_dir.resolve()):
        raise ValueError("Place the key outside the listening directory.")
    for source in (first, second):
        with source.open("rb") as stream:
            header = stream.read(12)
        if header[:4] not in (b"RIFF", b"RIFX", b"RF64") or header[8:12] != b"WAVE":
            raise ValueError(f"Expected a WAV file at {source}")

    sources = [first, second]
    random.SystemRandom().shuffle(sources)
    names = ("A.wav", "B.wav")
    mapping = {name: str(source.resolve()) for name, source in zip(names, sources)}
    output_dir.mkdir(parents=True)
    key_created = False
    try:
        for name, source in zip(names, sources):
            shutil.copyfile(source, output_dir / name)
        with key.open("x", encoding="utf-8") as stream:
            key_created = True
            json.dump(mapping, stream, indent=2)
            stream.write("\n")
    except OSError:
        if key_created:
            key.unlink(missing_ok=True)
        for name in names:
            (output_dir / name).unlink(missing_ok=True)
        output_dir.rmdir()
        raise


def main() -> None:
    """Run the command-line utility for preparing a blind listening pair."""
    parser = argparse.ArgumentParser(description=make_blind_pair.__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True, help="new listening directory")
    parser.add_argument("--key", type=Path, required=True, help="new JSON file outside the listening directory")
    args = parser.parse_args()
    try:
        make_blind_pair(args.first, args.second, args.output_dir, args.key)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
