"""Optional studio polish applied while a chapter's chunks are joined; the chunk files are only read.

Repair (clicks, overlong silences, level matching), room tone in the pauses and a light voice polish.
Every step is off by default. One chunk is in memory at a time.
"""
from __future__ import annotations

import math
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import soundfile as sf

from audiobook_factory.narration_quality import _pitch
from audiobook_factory.narration_studio import _ROOM_TONE_PEAK, _ROOM_TONE_RMS
from audiobook_factory.voice_levels import _runs

_FRAME_SECONDS: float = 0.01
_ACTIVE_RANGE_DB: float = 20.0     # frames this close to the loudest speech count as speech
_MIN_LEVEL_FRAMES: int = 30        # under 0.3 s of speech a chunk's loudness says little
# Clicks: a jump far above everything in the 20 ms either side of it.
_CLICK_BLOCK_SECONDS: float = 0.005
_CLICK_MIN_JUMP: float = 0.05
_CLICK_BLOCK_RATIO: float = 6.0
_CLICK_MAX_SPAN: int = 24          # second-difference span of a click of about 20 samples
# Silence: longer than the limit is cut to the target; the level is relative to the chunk's speech.
_SILENCE_LIMIT_SECONDS: float = 2.0
_SILENCE_KEEP_SECONDS: float = 1.0
_SILENCE_BELOW_SPEECH_DB: float = 45.0
_SILENCE_CROSSFADE_SECONDS: float = 0.02
# Level matching
_NEIGHBOURS: int = 3
_LEVEL_TOLERANCE_DB: float = 4.0
_LEVEL_MAX_MOVE_DB: float = 3.0
_PEAK_CEILING: float = 0.98
# Room tone
_TONE_AUDIBLE_DB: float = -75.0    # quieter than this is as good as digital silence
_TONE_BELOW_SPEECH_DB: float = 30.0
_TONE_MIN_FRAMES: int = 30
_TONE_MAX_FRAMES: int = 200
_TONE_STEADY_DB: float = 6.0
_TONE_CROSSFADE_SECONDS: float = 0.05
# Voice polish
_MAX_HIGHPASS_HZ: float = 70.0
_DEESS_HZ: float = 5000.0
_DEESS_SHARE: float = 0.7          # part of a frame's level above _DEESS_HZ that makes it an s-sound
_DEESS_BELOW_SPEECH_DB: float = 10.0
_DEESS_MAX_DB: float = 5.0
_COMPRESS_SLOPE: float = 0.5       # 2:1 above the chapter's usual speech level
_COMPRESS_MAX_DB: float = 3.0
_ATTACK_SECONDS: float = 0.1
_RELEASE_SECONDS: float = 0.6


def enabled(config: Any) -> bool:
    """True when any studio step is on."""
    return (getattr(config, "audio_repair", False) is True
            or getattr(config, "room_tone", "off") == "auto"
            or getattr(config, "voice_polish", "off") == "light")


def micro_fade(data: np.ndarray, sr: int) -> np.ndarray:
    """A 5 ms fade at both ends, so joins do not click."""
    length = min(int(0.005 * sr), 120)
    if len(data) <= 2 * length or length <= 0:
        return data
    data = data.copy()
    data[:length] *= np.linspace(0.0, 1.0, length, dtype=np.float32)
    data[-length:] *= np.linspace(1.0, 0.0, length, dtype=np.float32)
    return data


def _frame_rms(x: np.ndarray, hop: int) -> np.ndarray:
    count = len(x) // hop
    frames = x[:count * hop].reshape(count, hop)
    return np.sqrt(np.einsum("ij,ij->i", frames, frames, dtype=np.float64) / hop)


def _db(values: Any) -> Any:
    return 20.0 * np.log10(np.maximum(values, 1e-10))


def repair_clicks(x: np.ndarray, sr: int) -> np.ndarray:
    """Replaces isolated jumps of up to about 20 samples by a straight line.

    A jump counts only when nothing within 20 ms either side comes near it, so
    glottal pulses, plosives and hiss are left alone.
    """
    block = max(_CLICK_MAX_SPAN, int(sr * _CLICK_BLOCK_SECONDS))
    if len(x) < 3 * block:
        return x
    jump = np.abs(np.diff(x, 2))                       # jump[i] belongs to sample i + 1
    peaks = np.maximum.reduceat(jump, np.arange(0, len(jump), block))
    padded = np.pad(peaks, 4, mode="edge")
    around = np.max([padded[4 + k:4 + k + len(peaks)] for k in (-4, -3, -2, 2, 3, 4)], axis=0)
    out = x
    done = -1
    for k in np.flatnonzero((peaks > _CLICK_MIN_JUMP) & (peaks > _CLICK_BLOCK_RATIO * around)):
        low = max(0, (k - 1) * block)
        threshold = max(_CLICK_MIN_JUMP / 2, 3.0 * float(around[k]))
        found = low + np.flatnonzero(jump[low:(k + 2) * block] > threshold)
        if not found.size or found[-1] - found[0] > _CLICK_MAX_SPAN or found[0] <= done:
            continue
        done = int(found[-1])
        first, last = int(found[0]) + 1, min(done + 1, len(x) - 2)
        if first < 1 or last < first:
            continue
        if out is x:
            out = x.copy()
        out[first:last + 1] = np.linspace(out[first - 1], out[last + 1], last - first + 3)[1:-1]
    return out


def speech_level(x: np.ndarray, sr: int) -> tuple[float | None, int]:
    """Level in dBFS of the speaking frames and how many there are; (None, 0) for silence."""
    rms = _frame_rms(x, max(1, int(sr * _FRAME_SECONDS)))
    if not rms.size or float(rms.max()) < 1e-4:
        return None, 0
    active = rms[_db(rms) > _db(np.percentile(rms, 95)) - _ACTIVE_RANGE_DB]
    return float(_db(np.sqrt(np.mean(active ** 2)))), int(active.size)


def shorten_silences(x: np.ndarray, sr: int) -> np.ndarray:
    """Cuts near-silence longer than 2 s inside a chunk to 1 s; its two edges are never touched."""
    level, _ = speech_level(x, sr)
    if level is None:
        return x
    hop = max(1, int(sr * _FRAME_SECONDS))
    quiet = _db(_frame_rms(x, hop)) < level - _SILENCE_BELOW_SPEECH_DB
    keep, fade = int(_SILENCE_KEEP_SECONDS * sr), int(_SILENCE_CROSSFADE_SECONDS * sr)
    pieces: list[np.ndarray] = []
    position = 0
    for start, end in _runs(quiet):
        if start == 0 or end >= len(quiet) or (end - start) * hop <= _SILENCE_LIMIT_SECONDS * sr:
            continue
        first, last = start * hop, end * hop
        head = (keep + fade) // 2
        tail = last - (keep + fade - head)
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        joint = x[first + head - fade:first + head] * (1 - ramp) + x[tail:tail + fade] * ramp
        pieces += [x[position:first + head - fade], joint]
        position = tail + fade
    return np.concatenate([*pieces, x[position:]]) if pieces else x


def level_gains(levels: list[float | None], peaks: list[float], neutral: list[bool]) -> list[float]:
    """Gain in dB per chunk: a neutral chunk far from its neighbours moves part of the way to them."""
    gains = [0.0] * len(levels)
    for i, level in enumerate(levels):
        if level is None or not neutral[i]:
            continue
        near = [levels[j] for j in range(max(0, i - _NEIGHBOURS), min(len(levels), i + _NEIGHBOURS + 1))
                if j != i and neutral[j] and levels[j] is not None]
        if len(near) < 2:
            continue
        difference = median(near) - level
        if abs(difference) <= _LEVEL_TOLERANCE_DB:
            continue
        gain = math.copysign(min(_LEVEL_MAX_MOVE_DB, abs(difference) / 2), difference)
        if gain > 0:
            gain = max(0.0, min(gain, float(_db(_PEAK_CEILING / max(peaks[i], 1e-6)))))
        gains[i] = gain
    return gains


def _floor_stretch(x: np.ndarray, sr: int, level: float) -> tuple[float, np.ndarray | None, int, int]:
    """This chunk's quietest steady stretch that is not digital silence.

    Returns ``(its level in dB, its samples, quiet frames, digitally silent frames)``.
    """
    hop = max(1, int(sr * _FRAME_SECONDS))
    db = _db(_frame_rms(x, hop))
    quiet = db < level - _TONE_BELOW_SPEECH_DB
    silent = int(np.count_nonzero(db <= _TONE_AUDIBLE_DB))
    counts = (int(np.count_nonzero(quiet | (db <= _TONE_AUDIBLE_DB))), silent)
    if len(db) < _TONE_MIN_FRAMES:
        return math.inf, None, *counts
    windows = np.lib.stride_tricks.sliding_window_view(db, _TONE_MIN_FRAMES)
    usable = ((windows.min(axis=1) > _TONE_AUDIBLE_DB) & (windows.max(axis=1) < level - _TONE_BELOW_SPEECH_DB)
              & (np.ptp(windows, axis=1) < _TONE_STEADY_DB))
    if not usable.any():
        return math.inf, None, *counts
    mean = np.where(usable, windows.mean(axis=1), np.inf)
    start = int(np.argmin(mean))
    end = start + _TONE_MIN_FRAMES
    while end < len(db) and end - start < _TONE_MAX_FRAMES and abs(db[end] - mean[start]) < _TONE_STEADY_DB / 2:
        end += 1
    return float(mean[start]), x[start * hop:end * hop].copy(), *counts


class _RoomTone:
    """The floor stretch as an endless loop at its own level, never above the studio cap."""

    def __init__(self, stretch: np.ndarray, sr: int) -> None:
        fade = min(int(_TONE_CROSSFADE_SECONDS * sr), len(stretch) // 3)
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        # The end fades into the start (equal power, it is noise), so the loop has no seam.
        joint = stretch[-fade:] * np.sqrt(1 - ramp) + stretch[:fade] * np.sqrt(ramp)
        loop = np.concatenate((joint, stretch[fade:-fade]))
        rms = float(np.sqrt(np.mean(np.square(loop, dtype=np.float64))))
        gain = min(1.0, _ROOM_TONE_RMS / max(rms, 1e-10), _ROOM_TONE_PEAK / max(float(np.abs(loop).max()), 1e-10))
        self._loop = loop * np.float32(gain)
        self._position = 0

    def take(self, frames: int) -> np.ndarray:
        out = self._loop.take(np.arange(self._position, self._position + frames), mode="wrap")
        self._position = (self._position + frames) % len(self._loop)
        return out


class _Polish:
    """High-pass below the narrator's voice, de-esser and gentle compression, chunk by chunk."""

    def __init__(self, sr: int, pitch: float | None, speech_db: float) -> None:
        from scipy.signal import butter

        self.sr = sr
        self.speech_db = speech_db
        # Half the voice pitch stays clear of a deep voice; 40 Hz when no pitch was found.
        corner = min(_MAX_HIGHPASS_HZ, max(30.0, pitch / 2)) if pitch else 40.0
        self._highpass = butter(1, corner, "highpass", fs=sr, output="sos")
        self._sibilance = butter(2, _DEESS_HZ, "highpass", fs=sr, output="sos") if sr > 2.2 * _DEESS_HZ else None
        self._envelope = speech_db      # carried over chunks, so the gain never jumps at a join
        self._gain = 0.0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        from scipy.signal import sosfiltfilt

        if len(x) < self.sr // 20:
            return x
        x = sosfiltfilt(self._highpass, x).astype(np.float32)
        if self._sibilance is not None:
            x = self._deess(x, sosfiltfilt(self._sibilance, x).astype(np.float32))
        return self._compress(x)

    def _deess(self, x: np.ndarray, high: np.ndarray) -> np.ndarray:
        hop = max(1, int(self.sr * _FRAME_SECONDS / 2))
        high_rms, rms = _frame_rms(high, hop), _frame_rms(x, hop)
        over = np.clip(_db(high_rms) - (self.speech_db - _DEESS_BELOW_SPEECH_DB), 0.0, _DEESS_MAX_DB)
        cut = np.where(high_rms > _DEESS_SHARE * rms, over, 0.0)
        if not cut.any():
            return x
        gain = 10.0 ** (-cut / 20.0)
        curve = np.interp(np.arange(len(x)), (np.arange(len(gain)) + 0.5) * hop, gain)
        return (x - (1.0 - curve) * high).astype(np.float32)

    def _compress(self, x: np.ndarray) -> np.ndarray:
        hop = max(1, int(self.sr * _FRAME_SECONDS))
        levels = _db(_frame_rms(x, hop)).tolist()
        rise = 1.0 - math.exp(-_FRAME_SECONDS / _ATTACK_SECONDS)
        fall = 1.0 - math.exp(-_FRAME_SECONDS / _RELEASE_SECONDS)
        envelope, gains = self._envelope, [self._gain]
        for level in levels:
            envelope += (rise if level > envelope else fall) * (level - envelope)
            gains.append(-min(_COMPRESS_MAX_DB, max(0.0, envelope - self.speech_db) * _COMPRESS_SLOPE))
        self._envelope, self._gain = envelope, gains[-1]
        points = np.concatenate(([0.0], (np.arange(len(levels)) + 0.5) * hop))
        curve = np.interp(np.arange(len(x)), points, gains)
        return (x * 10.0 ** (curve / 20.0)).astype(np.float32)


def _load(path: str, config: Any) -> tuple[np.ndarray, int]:
    """One chunk as mono float32, repaired when that is on."""
    data, sr = sf.read(path, dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if config.audio_repair and len(data):
        data = shorten_silences(repair_clicks(data, sr), sr)
    return data, int(sr)


def _survey(paths: list[str], config: Any) -> dict[str, Any]:
    """First pass over the chunks: levels, peaks, the narrator's pitch and the floor of the recording."""
    found: dict[str, Any] = {"sr": 0, "levels": [], "peaks": [], "pitches": []}
    tone: tuple[float, np.ndarray | None] = (math.inf, None)
    quiet = silent = 0
    for path in paths:
        data, sr = _load(path, config)
        found["sr"] = found["sr"] or (sr if len(data) else 0)
        level, frames = speech_level(data, sr)
        found["levels"].append(level if frames >= _MIN_LEVEL_FRAMES else None)
        found["peaks"].append(float(np.abs(data).max()) if len(data) else 0.0)
        if level is None:
            continue
        if config.voice_polish == "light" and len(found["pitches"]) < 8:
            pitch = _pitch(data[:, None], sr, np)
            found["pitches"] += [pitch] if pitch else []
        if config.room_tone == "auto":
            floor, stretch, chunk_quiet, chunk_silent = _floor_stretch(data, sr, level)
            quiet, silent = quiet + chunk_quiet, silent + chunk_silent
            if floor < tone[0]:
                tone = floor, stretch
    # Mostly digital silence between words: keep the pauses that way too.
    found["tone"] = tone[1] if silent * 2 <= quiet else None
    return found


def join(
    paths: list[str], out_path: str, config: Any, pauses: list[float], neutral: list[bool] | None = None,
) -> list[float]:
    """Writes the chapter's chunks and pauses as one WAV with the studio steps applied.

    Returns the seconds of audio each chunk takes in the result (pauses not
    included), which is what subtitles and durations must be counted from.
    """
    survey = _survey(paths, config)
    sr = survey["sr"]
    if not sr:
        return [0.0] * len(paths)
    levels = survey["levels"]
    gains = level_gains(levels, survey["peaks"], neutral or [True] * len(paths)) if config.audio_repair \
        else [0.0] * len(paths)
    known = [level for level in levels if level is not None]
    polish = None
    if config.voice_polish == "light" and known:
        polish = _Polish(sr, median(survey["pitches"]) if survey["pitches"] else None, median(known))
    stretch = survey["tone"]
    if stretch is not None and polish is not None:
        from scipy.signal import sosfiltfilt
        stretch = sosfiltfilt(polish._highpass, stretch).astype(np.float32)
    tone = _RoomTone(stretch, sr) if stretch is not None else None

    durations: list[float] = []
    with sf.SoundFile(str(Path(out_path)), "w", samplerate=sr, channels=1) as out:
        for path, pause, gain in zip(paths, pauses, gains):
            data = _load(path, config)[0]
            if gain:
                data = data * np.float32(10.0 ** (gain / 20.0))
            data = micro_fade(data, sr)
            out.write(polish(data) if polish is not None else data)
            gap = int(max(0.0, pause) * sr)
            out.write(tone.take(gap) if tone is not None else np.zeros(gap, dtype=np.float32))
            durations.append(len(data) / sr)
    return durations
