"""The cleaning steps for a voice clip: high-pass, noise, gate, silence, best window and resampling."""
from __future__ import annotations

import math
import warnings

import numpy as np

from audiobook_factory.voice_levels import (
    _FRAME_MS, _LevelStats, _NOISE_MARGIN_DB, _find_speech, _frame_hop, _frame_levels, _robust_peak, _runs,
    _speech_segments,
)

_HIGHPASS_ORDER: int = 5
_HIGHPASS_PAD_SECONDS: float = 0.1
_NOISE_REDUCE_SKIP_SNR_DB: float = 45.0
_NOISE_PROFILE_MIN_SECONDS: float = 0.3
_NOISE_PROFILE_GUARD_FRAMES: int = 5
_NOISE_PROFILE_MIN_RUN_FRAMES: int = 10
_NOISE_FFT_SECONDS: float = 0.02
_NOISE_FREQ_SMOOTH_HZ: float = 200.0
_GATE_CONTROL_MS: float = 1.0
_GATE_DETECTOR_MS: float = 10.0
_GATE_LOOKAHEAD_MS: float = 10.0
_GATE_HOLD_MS: float = 80.0
_GATE_ATTACK_MS: float = 3.0
_GATE_RELEASE_MS: float = 150.0
_MIN_PAUSE_KEPT_MS: float = 80.0
_CROSSFADE_MS: float = 10.0
_WINDOW_CUT_SEARCH_SECONDS: float = 2.0
_WINDOW_CLIP_PENALTY: float = 50.0
_WINDOW_LEVEL_WEIGHT: float = 0.005
_RESAMPLE_HALF_TAPS: int = 64
_RESAMPLE_PASSBAND: float = 0.95
_RESAMPLE_KAISER_BETA: float = 12.0


def _highpass(audio: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    """Zero-phase Butterworth high-pass.

    Second-order sections keep the filter stable at high sample rates, where
    the transfer-function form loses precision for an 80 Hz cutoff, and the
    padding is sized to the filter's settling time rather than its tap count
    so the first and last milliseconds are not disturbed.
    """
    from scipy.signal import butter, sosfiltfilt

    sos = butter(_HIGHPASS_ORDER, cutoff_hz / (sr / 2.0), btype="high", output="sos")
    padlen = min(len(audio) - 1, int(sr * _HIGHPASS_PAD_SECONDS))
    return sosfiltfilt(sos, audio, padlen=padlen)


def _noise_fft_size(sr: int) -> int:
    """Power-of-two FFT size of about 20-40 ms at any sample rate."""
    return 1 << max(8, int(math.ceil(math.log2(sr * _NOISE_FFT_SECONDS))))


def _noise_profile(audio: np.ndarray, sr: int, stats: _LevelStats) -> np.ndarray | None:
    """Collect the clip's noise-only samples, or None if there are too few.

    Only stretches of at least 100 ms that sit at the noise floor count, and
    50 ms next to speech is left out, so breaths, word tails and reverb do
    not end up in the profile and get treated as noise.
    """
    near_speech = _dilate(stats.voiced, _NOISE_PROFILE_GUARD_FRAMES, _NOISE_PROFILE_GUARD_FRAMES)
    at_floor = stats.frame_db <= stats.noise_floor_db + _NOISE_MARGIN_DB
    hop = stats.hop
    parts = [
        audio[start * hop:min(end * hop, len(audio))]
        for start, end in _runs(at_floor & ~near_speech)
        if end - start >= _NOISE_PROFILE_MIN_RUN_FRAMES
    ]
    if not parts:
        return None
    noise = np.concatenate(parts)
    if len(noise) < _NOISE_PROFILE_MIN_SECONDS * sr or not np.any(noise):
        return None
    return noise


def _reduce_noise(
    audio: np.ndarray, sr: int, noise: np.ndarray, strength: float, n_fft: int
) -> np.ndarray:
    """Stationary spectral gating against a measured noise profile.

    Letting noisereduce estimate the noise from the whole clip (its default)
    sets the threshold from the speech itself and attenuates quiet speech;
    with a profile taken from the pauses only sound at the noise level is
    touched. The mask is smoothed over 200 Hz rather than the library's
    500 Hz: the wider smoothing averages each harmonic with the noise bins
    next to it and turns the voice itself down by 0.5-1 dB, while 200 Hz
    is still wide enough to keep the residue free of musical noise at the
    strengths this pipeline uses.
    """
    import noisereduce as nr

    # noisereduce rejects a smoothing width below one of its frequency steps.
    smooth_hz = max(_NOISE_FREQ_SMOOTH_HZ, 2.0 * sr / n_fft)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cleaned = nr.reduce_noise(
            y=audio, sr=sr, y_noise=noise,
            stationary=True, prop_decrease=strength, n_fft=n_fft,
            freq_mask_smooth_hz=smooth_hz,
        )
    cleaned = np.asarray(cleaned, dtype=np.float64)
    if cleaned.shape != audio.shape or not np.all(np.isfinite(cleaned)):
        raise RuntimeError("noise reduction returned invalid audio")
    return cleaned


def _dilate(mask: np.ndarray, before: int, after: int) -> np.ndarray:
    """Extend every True by ``before`` positions earlier and ``after`` later."""
    n = len(mask)
    cum = np.concatenate(([0], np.cumsum(mask.astype(np.int64))))
    idx = np.arange(n)
    lo = np.clip(idx - after, 0, n)
    hi = np.clip(idx + before + 1, 0, n)
    return (cum[hi] - cum[lo]) > 0


def _noise_gate(
    audio: np.ndarray, sr: int, threshold_db: float, range_db: float
) -> np.ndarray:
    """Downward expander with look-ahead, hold and attack / release smoothing.

    The level detector is a 10 ms RMS measured relative to the clip's robust
    peak, so a quiet take and a loud take of the same performance are gated
    identically. Below the threshold the signal is turned down by at most
    ``range_db``; it is never muted, so the room tone between words stays
    continuous and soft consonants keep their place.
    """
    n = len(audio)
    if n == 0 or range_db <= 0.0:
        return audio
    ref = _robust_peak(_frame_levels(audio, _frame_hop(sr))[1])
    if ref <= 0.0:
        return audio

    hop = max(1, int(round(sr * _GATE_CONTROL_MS / 1000.0)))
    win = max(hop, int(round(sr * _GATE_DETECTOR_MS / 1000.0)))
    cum = np.concatenate(([0.0], np.cumsum(audio ** 2)))
    centres = np.arange(0, n, hop)
    lo = np.clip(centres - win // 2, 0, n)
    hi = np.clip(centres + win // 2 + 1, 0, n)
    power = (cum[hi] - cum[lo]) / np.maximum(hi - lo, 1)
    level_db = 10.0 * np.log10(np.maximum(power, 1e-30) / (ref * ref))

    per_ms = 1000.0 / sr * hop   # milliseconds per control step
    is_open = _dilate(
        level_db > threshold_db,
        before=int(round(_GATE_LOOKAHEAD_MS / per_ms)),
        after=int(round(_GATE_HOLD_MS / per_ms)),
    )
    target = np.where(is_open, 0.0, -abs(range_db))

    attack = math.exp(-per_ms / _GATE_ATTACK_MS)
    release = math.exp(-per_ms / _GATE_RELEASE_MS)
    gain_db = np.empty(len(target))
    current = float(target[0])
    for i, goal in enumerate(target.tolist()):
        coeff = attack if goal > current else release
        current = goal + (current - goal) * coeff
        gain_db[i] = current

    gain = 10.0 ** (np.interp(np.arange(n), centres, gain_db) / 20.0)
    return audio * gain


def _fade_edges(audio: np.ndarray, fade: int) -> np.ndarray:
    """Raised-cosine fade in and out so the clip starts and ends at zero."""
    fade = min(fade, len(audio) // 2)
    if fade < 1:
        return audio
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(fade) / fade)
    out = audio.copy()
    out[:fade] *= ramp
    out[-fade:] *= ramp[::-1]
    return out


def _remove_silence(
    audio: np.ndarray,
    sr: int,
    threshold_db: float,
    min_segment_ms: int,
    max_silence_kept_ms: int,
    *,
    trim_edges: bool = True,
    shorten_pauses: bool = True,
    edge_silence_ms: float | None = None,
    segments: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Trim the ends and / or shorten long pauses without touching speech.

    Parameters
    ----------
    audio : np.ndarray
        Mono signal.
    sr : int
        Sample rate in Hz.
    threshold_db : float
        Speech threshold in dB relative to the clip's peak.
    min_segment_ms : int
        Isolated bursts shorter than this are clicks and count as silence.
    max_silence_kept_ms : int
        Pauses longer than this are shortened to it (floor: 80 ms). The
        first half is kept after the preceding word and the second half
        before the next one, joined by a 10 ms crossfade inside the silence.
    trim_edges : bool
        Cut leading and trailing silence down to ``edge_silence_ms``.
    shorten_pauses : bool
        Shorten internal pauses.
    edge_silence_ms : float, optional
        Silence kept at each end; half of the kept pause when None.
    segments : list[tuple[int, int]], optional
        Speech sample ranges from ``_find_speech`` when already computed.

    Returns
    -------
    np.ndarray
        The edited signal; the input itself when no speech was found.
    """
    if segments is None:
        segments = _find_speech(audio, sr, threshold_db, min_segment_ms)
    if not segments:
        return audio

    n = len(audio)
    keep = int(sr * max(float(max_silence_kept_ms), _MIN_PAUSE_KEPT_MS) / 1000.0)
    if edge_silence_ms is None:
        edge = keep // 2
    else:
        edge = int(sr * max(0.0, float(edge_silence_ms)) / 1000.0)
    start = max(0, segments[0][0] - edge) if trim_edges else 0
    end = min(n, segments[-1][1] + edge) if trim_edges else n

    if not shorten_pauses or len(segments) < 2:
        return audio[start:end]

    xfade = min(int(sr * _CROSSFADE_MS / 1000.0), keep // 2)
    pieces: list[np.ndarray] = []
    overlaps: list[int] = []
    cursor = start
    for (_, prev_end), (next_start, _) in zip(segments[:-1], segments[1:]):
        gap = next_start - prev_end
        if gap <= keep:
            continue
        # Keep ``keep`` samples of the pause in total: half after the word
        # that ends, half before the word that starts. The crossfade lies in
        # the middle of what is kept, so it never reaches speech.
        overlap = max(0, min(xfade, gap - keep))
        half = (keep + overlap) // 2
        pieces.append(audio[cursor:prev_end + half])
        overlaps.append(overlap)
        cursor = next_start - half
    pieces.append(audio[cursor:end])
    return _crossfade_concat(pieces, overlaps)


def _crossfade_concat(pieces: list[np.ndarray], overlaps: list[int]) -> np.ndarray:
    """Join ``pieces``, overlapping each joint by ``overlaps[i]`` samples."""
    out = pieces[0].astype(np.float64, copy=True)
    for piece, overlap in zip(pieces[1:], overlaps):
        overlap = min(overlap, len(out), len(piece))
        if overlap > 0:
            ramp = (np.arange(overlap) + 0.5) / overlap
            mixed = out[-overlap:] * (1.0 - ramp) + piece[:overlap] * ramp
            out = np.concatenate((out[:-overlap], mixed, piece[overlap:]))
        else:
            out = np.concatenate((out, piece))
    return out


def _best_window(
    stats: _LevelStats,
    n_samples: int,
    window: int,
    pad: int,
    min_frames: int,
    clipped_mask: np.ndarray | None,
) -> tuple[int, int] | None:
    """Pick the ``window``-sample stretch with the most clean speech.

    Candidate windows start just before a phrase begins and end after the
    last phrase that fits, so neither edge lands inside a word. Each is
    scored by how much of it is speech, with a heavy penalty for clipped
    samples and a small bonus for louder (closer, cleaner) speech.

    Returns
    -------
    tuple[int, int] or None
        ``(start, end)`` in samples, or None when the clip is not longer than
        the window or holds no speech.
    """
    if window <= 0 or n_samples <= window:
        return None
    segments = _speech_segments(stats.voiced, min_frames)
    if not segments:
        return None

    hop = stats.hop
    n_frames = len(stats.voiced)
    voiced_cum = np.concatenate(([0], np.cumsum(stats.voiced.astype(np.int64))))
    power_cum = np.concatenate(([0.0], np.cumsum(np.where(stats.voiced, stats.frame_rms ** 2, 0.0))))
    clip_cum = None
    if clipped_mask is not None and len(clipped_mask) == n_samples and clipped_mask.any():
        clip_cum = np.concatenate(([0], np.cumsum(clipped_mask.astype(np.int64))))

    ends = [min(n_samples, e * hop + pad) for _, e in segments]
    best: tuple[int, int] | None = None
    best_score = -math.inf
    for index, (seg_start, _) in enumerate(segments):
        start = max(0, seg_start * hop - pad)
        limit = min(n_samples, start + window)
        fitting = [e for e in ends[index:] if e <= limit]
        if fitting:
            end = fitting[-1]
        else:
            # One phrase is longer than the window: cut at its quietest
            # moment near the end rather than at an arbitrary sample.
            f_hi = min(n_frames, limit // hop)
            f_lo = max(seg_start + 1, f_hi - int(_WINDOW_CUT_SEARCH_SECONDS * 1000.0 / _FRAME_MS))
            if f_hi > f_lo:
                end = (f_lo + int(np.argmin(stats.frame_db[f_lo:f_hi])) + 1) * hop
            else:
                end = limit
            end = min(end, n_samples)
        if end <= start:
            continue

        f0, f1 = start // hop, min(n_frames, -(-end // hop))
        speech_frames = int(voiced_cum[f1] - voiced_cum[f0])
        if speech_frames == 0:
            continue
        score = speech_frames * hop / float(window)
        level_db = 10.0 * math.log10(
            max(float(power_cum[f1] - power_cum[f0]) / speech_frames, 1e-30)
        )
        score += _WINDOW_LEVEL_WEIGHT * float(np.clip(level_db - stats.speech_db, -12.0, 12.0))
        if clip_cum is not None:
            score -= _WINDOW_CLIP_PENALTY * float(clip_cum[end] - clip_cum[start]) / (end - start)
        if score > best_score + 1e-9:
            best_score, best = score, (start, end)
    return best


def _resample(audio: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    """High-quality band-limited resampling (soxr VHQ, else scipy polyphase).

    The scipy path designs its own anti-alias filter: ``resample_poly``'s
    default is only 20 taps per phase and lets content just above the new
    Nyquist fold back at about -10 dB.
    """
    try:
        import soxr
        return np.asarray(soxr.resample(audio, sr, target_sr, quality="VHQ"), dtype=np.float64)
    except ImportError:
        from scipy.signal import firwin, resample_poly

        divisor = math.gcd(int(sr), int(target_sr))
        up, down = int(target_sr) // divisor, int(sr) // divisor
        rate = max(up, down)
        taps = firwin(
            2 * _RESAMPLE_HALF_TAPS * rate + 1,
            _RESAMPLE_PASSBAND / rate,
            window=("kaiser", _RESAMPLE_KAISER_BETA),
        )
        return resample_poly(audio, up, down, window=taps)
