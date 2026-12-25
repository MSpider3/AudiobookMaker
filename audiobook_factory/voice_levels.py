"""Level, speech and loudness measurements of a voice clip, used by the cleaning pipeline."""
from __future__ import annotations

import logging
import math
import warnings
from dataclasses import dataclass

import numpy as np

from audiobook_factory.loudness import true_peak


logger = logging.getLogger(__name__)

_FRAME_MS: float = 10.0
_DEFAULT_SILENCE_THRESHOLD_DB: float = -40.0
_DEFAULT_MIN_SEGMENT_MS: int = 100
_SILENCE_DB: float = -120.0
_MAX_SNR_DB: float = 99.0
_ROBUST_PEAK_PERCENTILE: float = 99.0
_NOISE_FLOOR_FRACTION: float = 0.05
_NOISE_MARGIN_DB: float = 8.0
_MAX_ADAPTIVE_THRESHOLD_DB: float = -25.0
_MERGE_GAP_MS: float = 200.0
_CLIP_RELATIVE_TOLERANCE: float = 2.0 ** -14
_CLIP_ABSOLUTE_TOLERANCE: float = 1.0 / 32768.0
_CLIP_MIN_RAIL_RATIO: float = 0.25
_CLIP_MIN_RUN: int = 3
_LOUDNESS_BLOCK_SECONDS: float = 0.4
_LOUDNESS_BLOCK_OVERLAP: float = 0.75
_LOUDNESS_ABSOLUTE_GATE_LUFS: float = -70.0
_LOUDNESS_RELATIVE_GATE_LU: float = -10.0
_LOUDNESS_OFFSET: float = -0.691
_TRUE_PEAK_OVERLAP: int = 256


@dataclass
class _LevelStats:
    """Frame-level measurements shared by the detection steps."""

    hop:            int
    frame_rms:      np.ndarray
    frame_db:       np.ndarray
    noise_floor_db: float
    speech_db:      float
    snr_db:         float
    voiced:         np.ndarray


def _db(value: float) -> float:
    """Amplitude to dB, floored at ``_SILENCE_DB``."""
    if not value > 0.0:
        return _SILENCE_DB
    return max(_SILENCE_DB, 20.0 * math.log10(value))


def _frame_levels(audio: np.ndarray, hop: int) -> tuple[np.ndarray, np.ndarray]:
    """RMS and peak of consecutive ``hop``-sample frames (last one may be short)."""
    n = len(audio)
    n_frames = max(1, -(-n // hop))
    padded = np.zeros(n_frames * hop, dtype=np.float64)
    padded[:n] = audio
    blocks = padded.reshape(n_frames, hop)
    counts = np.full(n_frames, hop, dtype=np.float64)
    counts[-1] = max(1, n - (n_frames - 1) * hop)
    rms = np.sqrt((blocks ** 2).sum(axis=1) / counts)
    return rms, np.abs(blocks).max(axis=1)


def _frame_hop(sr: int) -> int:
    """Samples per analysis frame."""
    return max(1, int(round(sr * _FRAME_MS / 1000.0)))


def _robust_peak(frame_peaks: np.ndarray) -> float:
    """Peak level that ignores a stray click (99th percentile of frame peaks)."""
    ref = float(np.percentile(frame_peaks, _ROBUST_PEAK_PERCENTILE))
    return ref if ref > 0.0 else float(frame_peaks.max())


def _level_stats(audio: np.ndarray, sr: int, threshold_db: float) -> _LevelStats:
    """Frame levels, noise floor and a speech / silence decision per frame.

    Levels are judged relative to a robust peak (99th percentile of the
    per-frame peaks) so a single click cannot shift every threshold. The
    speech threshold is ``threshold_db`` below that peak, raised to sit above
    the noise floor when the recording is noisy, but never higher than
    25 dB below the peak.
    """
    hop = _frame_hop(sr)
    rms, peaks = _frame_levels(audio, hop)
    ref = _robust_peak(peaks)
    frame_db = 20.0 * np.log10(np.maximum(rms, 10.0 ** (_SILENCE_DB / 20.0)))

    n_quiet = min(len(rms), max(3, int(len(rms) * _NOISE_FLOOR_FRACTION)))
    quiet = np.sort(rms)[:n_quiet]
    noise_floor_db = _db(float(np.sqrt(np.mean(quiet ** 2))))

    ref_db = _db(ref)
    threshold = max(
        ref_db + threshold_db,
        min(noise_floor_db + _NOISE_MARGIN_DB, ref_db + _MAX_ADAPTIVE_THRESHOLD_DB),
    )
    voiced = (frame_db > threshold) if ref > 0.0 else np.zeros(len(rms), dtype=bool)

    if voiced.any():
        speech_db = _db(float(np.sqrt(np.mean(rms[voiced] ** 2))))
        snr_db = float(np.clip(speech_db - noise_floor_db, 0.0, _MAX_SNR_DB))
    else:
        speech_db, snr_db = _SILENCE_DB, 0.0

    return _LevelStats(
        hop=hop, frame_rms=rms, frame_db=frame_db, noise_floor_db=noise_floor_db,
        speech_db=speech_db, snr_db=snr_db, voiced=voiced,
    )


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """``[start, end)`` index ranges of consecutive True values."""
    if mask.size == 0:
        return []
    edges = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def _min_segment_frames(min_segment_ms: float) -> int:
    """``min_segment_ms`` in analysis frames, at least one."""
    return max(1, int(math.ceil(float(min_segment_ms) / _FRAME_MS)))


def _speech_segments(voiced: np.ndarray, min_frames: int) -> list[tuple[int, int]]:
    """Speech segments as ``[start, end)`` frame ranges.

    Voiced runs separated by less than 200 ms belong to one phrase (stop
    closures, short breaths). A phrase whose own span is shorter than
    ``min_frames`` is a click, not speech, and is dropped. The span is
    measured on the sound itself, never on the silence around it.
    """
    merge_gap = max(1, int(round(_MERGE_GAP_MS / _FRAME_MS)))
    merged: list[list[int]] = []
    for start, end in _runs(voiced):
        if merged and start - merged[-1][1] < merge_gap:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return [(s, e) for s, e in merged if e - s >= min_frames]


def _find_speech(
    audio: np.ndarray, sr: int, threshold_db: float, min_segment_ms: float
) -> list[tuple[int, int]]:
    """Speech segments as ``[start, end)`` sample ranges."""
    stats = _level_stats(audio, sr, threshold_db)
    frames = _speech_segments(stats.voiced, _min_segment_frames(min_segment_ms))
    return [(s * stats.hop, min(e * stats.hop, len(audio))) for s, e in frames]


def _clipped_mask(data: np.ndarray) -> np.ndarray:
    """Per-sample mask of flat-topped runs at either rail, any channel.

    A run of three or more consecutive samples within one 16-bit step of the
    channel's extreme is a clipped crest; a clean waveform touches its
    extreme for a single sample. The two rails are judged separately because
    converters, and DC removal after the fact, leave them at different
    levels. A rail far below the other is not a rail at all (a one-sided
    signal resting at zero) and is skipped.
    """
    if data.ndim == 1:
        data = data[:, None]
    mask = np.zeros(data.shape[0], dtype=bool)
    for ch in range(data.shape[1]):
        x = data[:, ch]
        if x.size == 0:
            continue
        top, bottom = float(x.max()), float(x.min())
        peak = max(abs(top), abs(bottom))
        if peak <= 0.0:
            continue
        tolerance = max(peak * _CLIP_RELATIVE_TOLERANCE, _CLIP_ABSOLUTE_TOLERANCE)
        rails = []
        if top >= _CLIP_MIN_RAIL_RATIO * peak:
            rails.append(x >= top - tolerance)
        if -bottom >= _CLIP_MIN_RAIL_RATIO * peak:
            rails.append(x <= bottom + tolerance)
        for near in rails:
            for start, end in _runs(near):
                if end - start >= _CLIP_MIN_RUN:
                    mask[start:end] = True
    return mask


def _k_weighting_response(freqs: np.ndarray, sr: int) -> np.ndarray:
    """Frequency response of the BS.1770 K-weighting pre-filter at ``freqs``."""
    z = np.exp(-2j * np.pi * freqs / sr)

    def biquad(b: tuple[float, float, float], a: tuple[float, float, float]) -> np.ndarray:
        return (b[0] + b[1] * z + b[2] * z * z) / (a[0] + a[1] * z + a[2] * z * z)

    # High shelf: +4 dB above 1.5 kHz, Q = 1/sqrt(2)
    amp = 10.0 ** (4.0 / 40.0)
    w0 = 2.0 * math.pi * 1500.0 / sr
    alpha = math.sin(w0) / (2.0 / math.sqrt(2.0))
    cos_w0, root = math.cos(w0), 2.0 * math.sqrt(amp) * alpha
    shelf = biquad(
        (amp * ((amp + 1) + (amp - 1) * cos_w0 + root),
         -2 * amp * ((amp - 1) + (amp + 1) * cos_w0),
         amp * ((amp + 1) + (amp - 1) * cos_w0 - root)),
        ((amp + 1) - (amp - 1) * cos_w0 + root,
         2 * ((amp - 1) - (amp + 1) * cos_w0),
         (amp + 1) - (amp - 1) * cos_w0 - root),
    )
    # High-pass: 38 Hz, Q = 0.5
    w0 = 2.0 * math.pi * 38.0 / sr
    alpha = math.sin(w0) / (2.0 * 0.5)
    cos_w0 = math.cos(w0)
    highpass = biquad(
        ((1 + cos_w0) / 2, -(1 + cos_w0), (1 + cos_w0) / 2),
        (1 + alpha, -2 * cos_w0, 1 - alpha),
    )
    return shelf * highpass


def _loudness_numpy(audio: np.ndarray, sr: int) -> float:
    """ITU-R BS.1770 integrated loudness using numpy only.

    The K-weighting is applied in the frequency domain, then 400 ms blocks
    with 75 % overlap are gated at -70 LUFS absolute and -10 LU relative.
    Clips shorter than one block are measured ungated.
    """
    n = len(audio)
    if n == 0:
        return -math.inf
    size = 1 << int(math.ceil(math.log2(max(n, 2))))
    spectrum = np.fft.rfft(audio, size)
    spectrum *= _k_weighting_response(np.fft.rfftfreq(size, 1.0 / sr), sr)
    weighted = np.fft.irfft(spectrum, size)[:n]

    block = int(round(_LOUDNESS_BLOCK_SECONDS * sr))
    if n < block:
        mean_square = np.array([float(np.mean(weighted ** 2))])
    else:
        step = max(1, int(round(block * (1.0 - _LOUDNESS_BLOCK_OVERLAP))))
        cum = np.concatenate(([0.0], np.cumsum(weighted ** 2)))
        starts = np.arange(0, n - block + 1, step)
        mean_square = (cum[starts + block] - cum[starts]) / block

    with np.errstate(divide="ignore"):
        block_lufs = _LOUDNESS_OFFSET + 10.0 * np.log10(mean_square)
    gated = mean_square[block_lufs > _LOUDNESS_ABSOLUTE_GATE_LUFS]
    if gated.size == 0:
        return -math.inf
    relative = _LOUDNESS_OFFSET + 10.0 * math.log10(float(gated.mean())) + _LOUDNESS_RELATIVE_GATE_LU
    gated = mean_square[(block_lufs > _LOUDNESS_ABSOLUTE_GATE_LUFS) & (block_lufs > relative)]
    if gated.size == 0:
        return -math.inf
    return _LOUDNESS_OFFSET + 10.0 * math.log10(float(gated.mean()))


def _integrated_loudness(audio: np.ndarray, sr: int) -> float:
    """Integrated loudness in LUFS; ``-inf`` for silence.

    Uses pyloudnorm when it is installed and the clip is at least one
    400 ms block long, otherwise the numpy implementation above.
    """
    if audio.size == 0 or not np.any(audio):
        return -math.inf
    if len(audio) >= int(round(_LOUDNESS_BLOCK_SECONDS * sr)) + 1:
        try:
            import pyloudnorm

            with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
                warnings.simplefilter("ignore")
                value = float(pyloudnorm.Meter(sr).integrated_loudness(audio))
            return value if not math.isnan(value) else -math.inf
        except ImportError:
            pass
        except Exception as exc:   # fall back rather than lose the level step
            logger.debug("[Preprocess] pyloudnorm failed (%s); using numpy loudness.", exc)
    return _loudness_numpy(audio, sr)


def _normalize_loudness(
    audio: np.ndarray, sr: int, target_lufs: float, ceiling_dbfs: float
) -> tuple[np.ndarray, float | None, bool]:
    """Apply one static gain to reach ``target_lufs`` under a true-peak ceiling.

    The dynamics are never altered: when the target would push the true peak
    above ``ceiling_dbfs`` the gain is lowered instead of limiting.

    Returns
    -------
    tuple[np.ndarray, float | None, bool]
        The scaled signal, the gain applied in dB (None for silence, signal
        unchanged) and whether the ceiling reduced the gain.
    """
    loudness = _integrated_loudness(audio, sr)
    if not math.isfinite(loudness):
        return audio, None, False
    gain_db = float(target_lufs) - loudness
    headroom_db = float(ceiling_dbfs) - _db(true_peak(audio, sr, overlap=_TRUE_PEAK_OVERLAP))
    limited = gain_db > headroom_db
    if limited:
        gain_db = headroom_db
    return audio * 10.0 ** (gain_db / 20.0), gain_db, limited


def _normalize_peak(audio: np.ndarray, target_dbfs: float) -> np.ndarray:
    """Scale so the sample peak sits at ``target_dbfs`` (legacy "peak" mode)."""
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak == 0.0:
        return audio
    return audio * (10.0 ** (target_dbfs / 20.0) / peak)
