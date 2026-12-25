"""
audiobook_factory/voice_preprocessor.py
========================================
Cleaning pipeline for the narrator's reference clip before zero-shot cloning.

The clip decides how the whole book sounds: a cloning model copies whatever
it hears, including clipped word onsets, gated consonants, level jumps and
edits inside a sentence. Every step here is therefore written to change the
voice as little as possible, and anything that could not run is reported
instead of being silently skipped.

Processing order (each step individually toggleable through
``PreprocessConfig``; the numbers in brackets are the historical step numbers
still shown by the UI):

  1. Decode, repair NaN/inf, fold to mono, remove DC offset
  2. High-pass filter [3]     - zero-phase Butterworth, removes rumble
  3. Noise reduction [1]      - spectral gate with a noise profile learned
                                from the clip's own pauses
  4. Noise gate [2]           - downward expander, threshold relative to the
                                clip's peak, attack / hold / release smoothing
  5. Best-window selection    - optional; pick the densest N seconds
  6. Silence handling [4]     - trim leading / trailing silence (default) and
                                optionally shorten long internal pauses
  7. Resample [7]             - down to the cloning rate, never up by default
  8. Level [5]                - integrated-loudness normalisation with a
                                true-peak ceiling, always last

Formant shifting [6] is accepted in the config for compatibility but is no
longer applied: it rewrote the timbre the clone is supposed to copy.

Public API
----------
``preprocess``              -> WAV bytes (unchanged contract)
``preprocess_with_report``  -> ``(WAV bytes, VoiceReport)``
``analyze_voice``           -> ``VoiceReport`` for any clip, no processing
``clear_cache``             -> remove cached results
"""
from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import logging
import math
import os
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import soundfile as sf

from audiobook_factory.loudness import true_peak
from audiobook_factory.voice_filters import (
    _NOISE_REDUCE_SKIP_SNR_DB, _best_window, _fade_edges, _highpass, _noise_fft_size, _noise_gate,
    _noise_profile, _reduce_noise, _remove_silence, _resample,
)
from audiobook_factory.voice_levels import (
    _DEFAULT_MIN_SEGMENT_MS, _DEFAULT_SILENCE_THRESHOLD_DB, _SILENCE_DB, _TRUE_PEAK_OVERLAP, _clipped_mask,
    _db, _find_speech, _integrated_loudness, _level_stats, _min_segment_frames, _normalize_loudness,
    _normalize_peak, _speech_segments,
)

logger = logging.getLogger(__name__)

_LogFn = Callable[[str], None]

_CACHE_DIR_NAME: str = ".voice_cache"
_CACHE_DIR_ENV: str = "ABM_VOICE_CACHE_DIR"
_CACHE_ENTRY_SUFFIX: str = "_preprocessed.wav"
_CACHE_TMP_SUFFIX: str = ".tmp"
_CACHE_HASH_LENGTH: int = 16
_CACHE_MAX_ENTRIES: int = 64
_CACHE_MAX_BYTES: int = 256 * 1024 * 1024
_CACHE_STALE_TMP_SECONDS: float = 3600.0

# Bump whenever the DSP changes so results of an older pipeline are never served.
_PIPELINE_VERSION: int = 2
_CACHE_LOCK: threading.Lock = threading.Lock()

# A reference clip is seconds long. Ten minutes leaves room for best-window
# selection on a long recording while keeping a mistaken upload (a whole
# audiobook) from exhausting memory.
_MAX_INPUT_SECONDS: float = 600.0
_SAFE_PEAK: float = 10.0 ** (-0.1 / 20.0)
_NORMALIZE_MODES: tuple[str, ...] = ("loudness", "peak")
_WARN_MIN_DURATION_S: float = 5.0
_WARN_MAX_DURATION_S: float = 30.0
_WARN_CLIPPED_RATIO: float = 1e-4
_WARN_LOW_SNR_DB: float = 20.0
_WARN_MIN_SPEECH_RATIO: float = 0.5
_WARN_QUIET_LUFS: float = -45.0


@dataclass
class PreprocessConfig:
    """Settings for the reference-clip cleaning pipeline.

    The defaults are the recommended settings for cloning: they repair what
    is safe to repair (rumble, a little hiss, leading / trailing silence,
    level, sample rate) and leave the performance itself untouched.

    Attributes
    ----------
    noise_reduce : bool
        Spectral noise reduction using a profile learned from the clip's own
        pauses. Skipped automatically when the clip is already clean or has no
        pause to learn from.
    noise_reduce_strength : float
        0.0 - 1.0; fraction of the detected noise removed. 0.25 is about
        2.5 dB, 0.5 about 6 dB. Higher values start to dull fricatives.
    noise_gate : bool
        Downward expander for the gaps between words. Off by default: with a
        clean recording it does nothing useful, with a noisy one it makes the
        noise pump.
    noise_gate_threshold_db : float
        Gate threshold in dB **relative to the clip's peak**, so the result
        does not depend on the recording level.
    highpass_filter : bool
        Zero-phase high-pass that removes rumble and plosive thumps.
    highpass_cutoff_hz : int
        Cutoff in Hz (-6 dB point of the zero-phase response).
    silence_removal : bool
        Opt-in: shorten internal pauses longer than ``max_silence_kept_ms``.
        Speech is never cut; only the middle of a pause is removed.
    silence_threshold_db : float
        Speech / silence threshold in dB relative to the clip's peak.
    min_segment_ms : int
        Sound bursts shorter than this, isolated by silence on both sides
        (clicks, key presses), are treated as silence.
    max_silence_kept_ms : int
        Length a long pause is shortened to when ``silence_removal`` is on.
        Never less than 80 ms so word onsets and tails keep their margin.
    normalize_volume : bool
        Normalise the level as the last step.
    normalize_target_dbfs : float
        Peak target in dBFS; only used when ``normalize_mode == "peak"``.
    formant_shift, formant_quefrency, formant_timbre
        Accepted for compatibility and ignored (see module docstring).
    resample : bool
        Bring the clip to ``target_sample_rate``.
    target_sample_rate : int
        Rate handed to the cloning model. 24 kHz covers the conditioning
        encoders of the supported models.
    noise_gate_range_db : float
        Maximum attenuation of the gate in dB. The gate attenuates; it never
        mutes to digital silence.
    trim_silence : bool
        Trim leading and trailing silence, keeping ``edge_silence_ms``.
    edge_silence_ms : int
        Silence kept before the first and after the last word.
    edge_fade_ms : int
        Raised-cosine fade applied at both ends of the clip; 0 disables it.
    normalize_mode : str
        ``"loudness"`` (integrated LUFS, default) or ``"peak"``.
    loudness_target_lufs : float
        Integrated-loudness target for ``normalize_mode == "loudness"``.
    true_peak_ceiling_dbfs : float
        True-peak ceiling. When the target would exceed it the gain is
        reduced; the clip is never limited or compressed.
    allow_upsample : bool
        Allow ``resample`` to raise the sample rate. Off by default because
        upsampling adds no information.
    select_best_window : bool
        Opt-in: cut a long recording down to its best
        ``best_window_seconds`` (most speech, no clipping).
    best_window_seconds : float
        Length of the window chosen by ``select_best_window``.
    """

    # Step 1: Noise reduction (gentle; profile learned from the clip's pauses)
    noise_reduce:           bool  = True
    noise_reduce_strength:  float = 0.25   # 0.0 – 1.0

    # Step 2: Noise gate (off by default: a gate cannot improve a clean take)
    noise_gate:             bool  = False
    noise_gate_threshold_db: float = -45.0  # dB relative to the clip's peak

    # Step 3: High-pass filter (removes sub-bass rumble / plosive thumps)
    highpass_filter:        bool  = True
    highpass_cutoff_hz:     int   = 80      # Hz

    # Step 4: Pause shortening (off by default: internal edits hurt prosody)
    silence_removal:        bool  = False
    silence_threshold_db:   float = _DEFAULT_SILENCE_THRESHOLD_DB   # dB re peak
    min_segment_ms:         int   = _DEFAULT_MIN_SEGMENT_MS   # ms — shorter bursts are clicks
    max_silence_kept_ms:    int   = 500     # ms a long pause is shortened to

    # Step 5: Level (always applied last)
    normalize_volume:       bool  = True
    normalize_target_dbfs:  float = -3.0    # dBFS, normalize_mode="peak" only

    # Step 6: Formant shifting (accepted, ignored)
    formant_shift:          bool  = False
    formant_quefrency:      float = 1.0
    formant_timbre:         float = 1.0

    # Step 7: Resample (downsample only unless allow_upsample)
    resample:               bool  = True
    target_sample_rate:     int   = 24000

    # ── Fields added after the original seven steps ──────────────────────────
    noise_gate_range_db:    float = 12.0    # dB of attenuation when closed
    trim_silence:           bool  = True
    edge_silence_ms:        int   = 150     # ms kept at each end
    edge_fade_ms:           int   = 10      # ms raised-cosine fade at each end
    normalize_mode:         str   = "loudness"
    loudness_target_lufs:   float = -20.0   # LUFS
    true_peak_ceiling_dbfs: float = -1.0    # dBTP
    allow_upsample:         bool  = False
    select_best_window:     bool  = False
    best_window_seconds:    float = 15.0


@dataclass
class VoiceReport:
    """Measurements of one clip plus human-readable warnings.

    Attributes
    ----------
    duration_s : float
        Length in seconds.
    sample_rate : int
        Sample rate in Hz.
    channels : int
        Channel count of the file that was measured.
    peak_dbfs : float
        Sample peak.
    true_peak_dbfs : float
        Inter-sample (4x oversampled) peak.
    loudness_lufs : float
        Integrated loudness (ITU-R BS.1770); -120 for silence.
    noise_floor_dbfs : float
        RMS level of the quietest 5 % of 10 ms frames.
    snr_db : float
        Speech level minus noise floor. An estimate: a clip with no pause at
        all reads low.
    clipped_ratio : float
        Fraction of samples sitting in flat-topped runs at the clip's peak.
    speech_ratio : float
        Fraction of the clip that is speech (pauses under 200 ms count as
        speech).
    warnings : list[str]
        Problems the user should act on.
    steps_applied : list[str]
        Pipeline steps that ran. Empty for ``analyze_voice`` and cache hits.
    steps_skipped : list[str]
        ``"step: reason"`` for every requested step that did not run.
    from_cache : bool
        The audio came from the disk cache, so the step lists are unknown.
    source : VoiceReport | None
        Measurements of the clip as uploaded, when this report describes a
        processed clip.
    """

    duration_s:       float
    sample_rate:      int
    channels:         int
    peak_dbfs:        float
    true_peak_dbfs:   float
    loudness_lufs:    float
    noise_floor_dbfs: float
    snr_db:           float
    clipped_ratio:    float
    speech_ratio:     float
    warnings:         list[str] = field(default_factory=list)
    steps_applied:    list[str] = field(default_factory=list)
    steps_skipped:    list[str] = field(default_factory=list)
    from_cache:       bool = False
    source:           VoiceReport | None = None

    def to_dict(self) -> dict:
        """Return a JSON-serialisable dict (nested ``source`` included)."""
        return dataclasses.asdict(self)


@dataclass
class _PipelineResult:
    """Outcome of one pipeline run."""

    wav_bytes: bytes
    report:    VoiceReport
    degraded:  bool   # a requested step could not run; must not be cached


def _get_cache_dir() -> str:
    """Return the cache directory, creating it if needed.

    ``ABM_VOICE_CACHE_DIR`` overrides the default location next to this
    module (useful when the package directory is read-only).
    """
    override = os.environ.get(_CACHE_DIR_ENV, "").strip()
    if override:
        cache_dir = os.path.abspath(os.path.expanduser(override))
    else:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        cache_dir = os.path.join(base_dir, _CACHE_DIR_NAME)
    os.makedirs(cache_dir, exist_ok=True)
    return cache_dir


def _read_input_bytes(input_audio: bytes | str | os.PathLike) -> bytes:
    """Return the raw file bytes for a path or pass bytes through."""
    if isinstance(input_audio, (bytes, bytearray, memoryview)):
        return bytes(input_audio)
    if isinstance(input_audio, (str, os.PathLike)):
        path = os.fspath(input_audio)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Voice sample not found: {path}")
        with open(path, "rb") as f:
            return f.read()
    raise TypeError(f"input_audio must be bytes or str/path, got {type(input_audio)}")


def _config_fingerprint(config: PreprocessConfig) -> str:
    """Canonical JSON of the config; ``80`` and ``80.0`` hash the same."""
    canonical: dict = {"_pipeline_version": _PIPELINE_VERSION}
    for key, value in dataclasses.asdict(config).items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            value = float(value)
        canonical[key] = value
    return json.dumps(canonical, sort_keys=True)


def _get_cache_path(input_audio: bytes | str | os.PathLike, config: PreprocessConfig) -> str:
    """Cache filename from SHA-256 of the audio, the config and the pipeline version."""
    if isinstance(input_audio, (str, os.PathLike)) and not os.path.isfile(os.fspath(input_audio)):
        input_bytes = os.fspath(input_audio).encode("utf-8")
    else:
        input_bytes = _read_input_bytes(input_audio)

    audio_hash = hashlib.sha256(input_bytes).hexdigest()[:_CACHE_HASH_LENGTH]
    config_hash = hashlib.sha256(
        _config_fingerprint(config).encode("utf-8")
    ).hexdigest()[:_CACHE_HASH_LENGTH]
    filename = f"voice_{audio_hash}_{config_hash}{_CACHE_ENTRY_SUFFIX}"
    return os.path.join(_get_cache_dir(), filename)


def _read_cache(cache_path: str) -> bytes | None:
    """Return cached WAV bytes, or None on a miss / unreadable / corrupt entry."""
    try:
        with open(cache_path, "rb") as f:
            data = f.read()
    except FileNotFoundError:
        return None
    except OSError as exc:
        logger.warning("[Preprocess Cache] Failed to read cache entry: %s", exc)
        return None

    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        logger.warning(
            "[Preprocess Cache] Ignoring corrupt entry: %s", os.path.basename(cache_path)
        )
        try:
            os.remove(cache_path)
        except OSError:
            pass
        return None

    try:
        os.utime(cache_path, None)   # mark as recently used for eviction
    except OSError:
        pass
    logger.info("[Preprocess Cache] Cache HIT: %s", os.path.basename(cache_path))
    return data


def _write_cache(cache_path: str, data: bytes) -> None:
    """Write a cache entry atomically, then evict old entries.

    Each writer uses its own temp file, so the UI and the API can store the
    same key at the same time without corrupting it.
    """
    cache_dir = os.path.dirname(cache_path)
    tmp_path = ""
    try:
        with _CACHE_LOCK:
            fd, tmp_path = tempfile.mkstemp(dir=cache_dir, suffix=_CACHE_TMP_SUFFIX)
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.replace(tmp_path, cache_path)
            tmp_path = ""
            _evict_cache(cache_dir, keep=cache_path)
        logger.info("[Preprocess Cache] Saved cache entry: %s", os.path.basename(cache_path))
    except OSError as exc:
        logger.warning("[Preprocess Cache] Failed to write cache entry: %s", exc)
        if tmp_path:
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _evict_cache(cache_dir: str, keep: str = "") -> None:
    """Drop least-recently-used entries beyond the size limits and stale temp files."""
    now = time.time()
    entries: list[tuple[float, int, str]] = []
    try:
        names = os.listdir(cache_dir)
    except OSError:
        return
    for name in names:
        path = os.path.join(cache_dir, name)
        try:
            st = os.stat(path)
        except OSError:
            continue
        if name.endswith(_CACHE_TMP_SUFFIX):
            if now - st.st_mtime > _CACHE_STALE_TMP_SECONDS:
                try:
                    os.remove(path)
                except OSError:
                    pass
        elif name.endswith(_CACHE_ENTRY_SUFFIX):
            entries.append((st.st_mtime, st.st_size, path))

    entries.sort(reverse=True)   # newest first
    total = 0
    for index, (_, size, path) in enumerate(entries):
        total += size
        over_limit = index >= _CACHE_MAX_ENTRIES or total > _CACHE_MAX_BYTES
        if over_limit and path != keep:
            try:
                os.remove(path)
            except OSError:
                pass


def clear_cache() -> int:
    """Delete every cached result and leftover temp file.

    Returns
    -------
    int
        Number of files removed.
    """
    try:
        cache_dir = _get_cache_dir()
        names = os.listdir(cache_dir)
    except OSError:
        return 0
    removed = 0
    with _CACHE_LOCK:
        for name in names:
            if name.endswith((_CACHE_ENTRY_SUFFIX, _CACHE_TMP_SUFFIX)):
                try:
                    os.remove(os.path.join(cache_dir, name))
                    removed += 1
                except OSError:
                    pass
    return removed


def preprocess(
    input_audio: bytes | str | os.PathLike,
    config: PreprocessConfig | None = None,
    log_fn: _LogFn | None = None,
    use_cache: bool = True,
) -> bytes:
    """Clean a reference clip and return it as 16-bit mono WAV bytes.

    Parameters
    ----------
    input_audio : bytes | str | os.PathLike
        Audio file bytes (WAV, FLAC, OGG or MP3) or a path to such a file.
    config : PreprocessConfig, optional
        Pipeline settings; the cloning defaults are used when None.
    log_fn : callable, optional
        ``callable(str)`` receiving progress lines.
    use_cache : bool, default True
        Reuse / store results in the disk cache. A run in which a requested
        step could not be applied (missing library, error) is never cached.

    Returns
    -------
    bytes
        Processed WAV audio.

    Raises
    ------
    FileNotFoundError
        ``input_audio`` is a path that does not exist.
    ValueError
        The audio cannot be decoded or contains no samples.
    """
    input_bytes = _read_input_bytes(input_audio)
    if config is None:
        config = PreprocessConfig()
    cache_path, cached = _cache_lookup(input_bytes, config, use_cache, log_fn)
    if cached is not None:
        return cached
    result = _run_pipeline(input_bytes, config, log_fn)
    _cache_store(cache_path, result)
    return result.wav_bytes


def preprocess_with_report(
    input_audio: bytes | str | os.PathLike,
    config: PreprocessConfig | None = None,
    log_fn: _LogFn | None = None,
    use_cache: bool = True,
) -> tuple[bytes, VoiceReport]:
    """Clean a reference clip and describe the result.

    Same processing, cache and errors as :func:`preprocess`. The report
    measures the processed clip (what the cloning model will hear),
    ``report.source`` measures the upload, and ``report.warnings`` covers
    both.

    Parameters
    ----------
    input_audio, config, log_fn, use_cache
        See :func:`preprocess`.

    Returns
    -------
    tuple[bytes, VoiceReport]
        Processed WAV bytes and the analysis report.
    """
    input_bytes = _read_input_bytes(input_audio)
    if config is None:
        config = PreprocessConfig()
    cache_path, cached = _cache_lookup(input_bytes, config, use_cache, log_fn)
    if cached is not None:
        return cached, _report_for_cached(input_bytes, cached)
    result = _run_pipeline(input_bytes, config, log_fn)
    _cache_store(cache_path, result)
    return result.wav_bytes, result.report


def analyze_voice(input_audio: bytes | str | os.PathLike) -> VoiceReport:
    """Measure a clip without processing it.

    Parameters
    ----------
    input_audio : bytes | str | os.PathLike
        Audio file bytes or a path to an audio file.

    Returns
    -------
    VoiceReport
        Duration, levels, noise floor, clipping and speech ratio, with
        warnings for anything that will hurt cloning.
    """
    report, notes = _analyze(_read_input_bytes(input_audio))
    report.warnings = notes + _source_warnings(report) + _quality_warnings(report)
    return report


def _analyze(input_bytes: bytes) -> tuple[VoiceReport, list[str]]:
    """Measure file bytes; also return decode-time notes (repaired samples)."""
    data, sr = _decode(input_bytes)
    data, n_bad = _sanitize(data)
    audio = _remove_dc(_to_mono(data)[0])
    report = _measure(audio, sr, data.shape[1], float(_clipped_mask(data).mean()))
    return report, ([_nonfinite_warning(n_bad)] if n_bad else [])


def _report_for_cached(input_bytes: bytes, cached: bytes) -> VoiceReport:
    """Rebuild the report for a cache hit by measuring both clips again."""
    source, notes = _analyze(input_bytes)
    report, _ = _analyze(cached)
    report.warnings = notes + _source_warnings(source) + _quality_warnings(report)
    report.source = source
    report.from_cache = True
    return report


def _cache_lookup(
    input_bytes: bytes,
    config: PreprocessConfig,
    use_cache: bool,
    log_fn: _LogFn | None,
) -> tuple[str | None, bytes | None]:
    """Return ``(cache path or None, cached bytes or None)``.

    The cache is an optimisation: an unwritable cache directory disables it
    for this call instead of failing the preprocessing.
    """
    if not use_cache:
        return None, None
    try:
        cache_path = _get_cache_path(input_bytes, config)
    except OSError as exc:
        logger.warning("[Preprocess Cache] Cache unavailable: %s", exc)
        return None, None
    cached = _read_cache(cache_path)
    if cached is not None and log_fn:
        log_fn(f"[Preprocess] Loaded from cache ({len(cached)} bytes)")
    return cache_path, cached


def _cache_store(cache_path: str | None, result: _PipelineResult) -> None:
    """Cache a result unless a requested step failed to run.

    A result produced without a requested step is not what the config hash
    promises; caching it would keep serving the unprocessed audio after the
    missing library has been installed.
    """
    if cache_path is None:
        return
    if result.degraded:
        logger.warning(
            "[Preprocess Cache] Result not cached, a step did not run: %s",
            "; ".join(result.report.steps_skipped),
        )
        return
    _write_cache(cache_path, result.wav_bytes)


def _run_pipeline(
    input_bytes: bytes,
    config: PreprocessConfig,
    log_fn: _LogFn | None = None,
) -> _PipelineResult:
    """Decode, clean, measure and encode one clip."""
    if config.normalize_mode not in _NORMALIZE_MODES:
        raise ValueError(
            f"normalize_mode must be one of {_NORMALIZE_MODES}, got {config.normalize_mode!r}"
        )

    applied: list[str] = []
    skipped: list[str] = []
    notes: list[str] = []          # warnings raised by the pipeline itself
    degraded = False

    def log(msg: str) -> None:
        if log_fn:
            log_fn(msg)
        else:
            logger.info(msg)

    def skip(step: str, reason: str, *, failure: bool = False) -> None:
        """Record a step that did not run; ``failure`` also blocks caching."""
        nonlocal degraded
        skipped.append(f"{step}: {reason}")
        if failure:
            degraded = True
            notes.append(f"{step} was requested but could not run: {reason}.")
        else:
            log(f"[Preprocess] {step} skipped: {reason}.")

    # ── Decode, repair, fold to mono ─────────────────────────────────────────
    data, sr = _decode(input_bytes)
    data, n_bad = _sanitize(data)
    if n_bad:
        notes.append(_nonfinite_warning(n_bad))
    channels = data.shape[1]
    clipped_mask = _clipped_mask(data)
    audio, mono_note = _to_mono(data)
    if mono_note:
        notes.append(mono_note)
    audio = _remove_dc(audio)
    source = _measure(audio, sr, channels, float(clipped_mask.mean()))
    log(f"[Preprocess] Loaded audio: {source.duration_s:.1f}s @ {sr}Hz, {channels} channel(s)")

    # ── High-pass filter ─────────────────────────────────────────────────────
    if config.highpass_filter:
        cutoff = float(config.highpass_cutoff_hz)
        if not 0.0 < cutoff < sr / 2.0:
            skip("highpass_filter", f"cutoff {cutoff:g} Hz is outside 0..{sr / 2:g} Hz")
        elif len(audio) < 16:
            skip("highpass_filter", "clip is too short")
        else:
            try:
                log(f"[Preprocess] High-pass filter @ {cutoff:g}Hz...")
                audio = _highpass(audio, sr, cutoff)
                applied.append("highpass_filter")
            except ImportError:
                skip("highpass_filter", "scipy is not installed", failure=True)

    # ── Noise reduction ──────────────────────────────────────────────────────
    if config.noise_reduce:
        strength = float(np.clip(config.noise_reduce_strength, 0.0, 1.0))
        # Always the built-in threshold here: a user threshold set high for
        # trimming would put quiet speech into the noise profile.
        stats = _level_stats(audio, sr, _DEFAULT_SILENCE_THRESHOLD_DB)
        noise = _noise_profile(audio, sr, stats)
        n_fft = _noise_fft_size(sr)
        if strength <= 0.0:
            skip("noise_reduce", "strength is 0")
        elif stats.snr_db >= _NOISE_REDUCE_SKIP_SNR_DB:
            skip("noise_reduce", f"clip is already clean (SNR {stats.snr_db:.0f} dB)")
        elif noise is None or len(noise) < 2 * n_fft or len(audio) < 4 * n_fft:
            skip("noise_reduce", "no pause long enough to learn the noise from")
        else:
            try:
                log(f"[Preprocess] Noise reduction (strength {strength:.2f})...")
                audio = _reduce_noise(audio, sr, noise, strength, n_fft)
                applied.append("noise_reduce")
            except ImportError:
                skip("noise_reduce", "noisereduce is not installed", failure=True)
            except Exception as exc:   # third-party DSP: report it, keep the audio
                skip("noise_reduce", f"failed ({exc})", failure=True)

    # ── Noise gate ───────────────────────────────────────────────────────────
    if config.noise_gate:
        if config.noise_gate_range_db <= 0.0:
            skip("noise_gate", "range is 0 dB")
        else:
            log(f"[Preprocess] Noise gate @ {config.noise_gate_threshold_db:g} dB re peak...")
            audio = _noise_gate(
                audio, sr, config.noise_gate_threshold_db, config.noise_gate_range_db
            )
            applied.append("noise_gate")

    # ── Best window ──────────────────────────────────────────────────────────
    if config.select_best_window:
        window = _best_window(
            _level_stats(audio, sr, config.silence_threshold_db),
            n_samples=len(audio),
            window=int(sr * max(0.0, config.best_window_seconds)),
            pad=int(sr * max(0, config.edge_silence_ms) / 1000.0),
            min_frames=_min_segment_frames(config.min_segment_ms),
            clipped_mask=clipped_mask,
        )
        if window is None:
            skip("select_best_window", "clip is not longer than the window")
        else:
            start, end = window
            log(f"[Preprocess] Best window: {start / sr:.1f}s - {end / sr:.1f}s")
            audio = audio[start:end]
            applied.append("select_best_window")

    # ── Silence: trim the ends, optionally shorten internal pauses ───────────
    silence_steps = [
        name for name, enabled in (
            ("trim_silence", config.trim_silence),
            ("silence_removal", config.silence_removal),
        ) if enabled
    ]
    if silence_steps:
        segments = _find_speech(audio, sr, config.silence_threshold_db, config.min_segment_ms)
        if not segments:
            for name in silence_steps:
                skip(name, "no speech detected")
        else:
            before = len(audio)
            audio = _remove_silence(
                audio, sr,
                threshold_db=config.silence_threshold_db,
                min_segment_ms=config.min_segment_ms,
                max_silence_kept_ms=config.max_silence_kept_ms,
                trim_edges=config.trim_silence,
                shorten_pauses=config.silence_removal,
                edge_silence_ms=config.edge_silence_ms,
                segments=segments,
            )
            applied.extend(silence_steps)
            log(f"[Preprocess] Silence: {before / sr:.2f}s -> {len(audio) / sr:.2f}s")

    # ── Formant shift: deliberately not applied ──────────────────────────────
    if config.formant_shift:
        skipped.append("formant_shift: no longer applied")
        notes.append(
            "Formant shift is ignored: it changes the timbre the clone is meant "
            "to copy and used to produce silent or clipped audio."
        )

    # Fade before resampling so the resampler never sees a hard edge.
    audio = _fade_edges(audio, int(sr * max(0, config.edge_fade_ms) / 1000.0))

    # ── Resample ─────────────────────────────────────────────────────────────
    target_sr = int(config.target_sample_rate)
    if config.resample and target_sr != sr:
        if target_sr <= 0:
            skip("resample", f"invalid target rate {target_sr}")
        elif target_sr > sr and not config.allow_upsample:
            skip("resample", f"source is {sr} Hz; upsampling to {target_sr} Hz adds nothing")
        elif len(audio) < 2:
            skip("resample", "clip is too short")
        else:
            try:
                log(f"[Preprocess] Resample {sr}->{target_sr}Hz...")
                audio = _resample(audio, sr, target_sr)
                sr = target_sr
                applied.append("resample")
            except ImportError:
                skip("resample", "neither soxr nor scipy is installed", failure=True)

    # ── Level: always last ───────────────────────────────────────────────────
    if config.normalize_volume:
        if config.normalize_mode == "peak":
            log(f"[Preprocess] Normalize peak to {config.normalize_target_dbfs:g} dBFS...")
            audio = _normalize_peak(audio, config.normalize_target_dbfs)
            applied.append("normalize_volume")
        else:
            log(
                f"[Preprocess] Normalize loudness to {config.loudness_target_lufs:g} LUFS "
                f"(ceiling {config.true_peak_ceiling_dbfs:g} dBTP)..."
            )
            audio, gain_db, limited = _normalize_loudness(
                audio, sr, config.loudness_target_lufs, config.true_peak_ceiling_dbfs
            )
            if gain_db is None:
                skip("normalize_volume", "clip is silent")
            else:
                applied.append("normalize_volume")
                if limited:
                    log(
                        "[Preprocess] Peak ceiling reached; loudness stays below the "
                        f"target (gain {gain_db:+.1f} dB)."
                    )

    # Whatever the settings, never hand libsndfile samples it would clip.
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > _SAFE_PEAK:
        audio = audio * (_SAFE_PEAK / peak)
        log("[Preprocess] Level reduced to avoid clipping in the 16-bit output.")

    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")

    report = _measure(audio, sr, 1, 0.0)
    report.source = source
    report.steps_applied = applied
    report.steps_skipped = skipped
    report.warnings = notes + _source_warnings(source) + _quality_warnings(report)
    for message in report.warnings:
        logger.warning("[Preprocess] %s", message)
        if log_fn:
            log_fn(f"[Preprocess] WARNING: {message}")
    log("[Preprocess] Done.")
    return _PipelineResult(wav_bytes=buf.getvalue(), report=report, degraded=degraded)


def _decode(input_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode file bytes to a ``(frames, channels)`` float64 array and its rate.

    Raises
    ------
    ValueError
        The bytes are not a decodable audio file, the file is empty, or it
        is longer than ``_MAX_INPUT_SECONDS``.
    """
    try:
        info = sf.info(io.BytesIO(input_bytes))
        too_long = info.samplerate > 0 and info.frames / info.samplerate > _MAX_INPUT_SECONDS
        if not too_long:
            data, sr = sf.read(io.BytesIO(input_bytes), dtype="float64", always_2d=True)
    except (sf.SoundFileError, RuntimeError, OSError) as exc:
        reason = str(exc).rsplit(": ", 1)[-1].rstrip(".")   # drop the BytesIO repr
        raise ValueError(
            f"Could not decode the audio ({reason}). Supported: WAV, FLAC, OGG, MP3."
        ) from exc
    if too_long:
        raise ValueError(
            f"The recording is {info.frames / info.samplerate / 60.0:.0f} minutes long; "
            f"upload at most {_MAX_INPUT_SECONDS / 60.0:.0f} minutes "
            "(5-30 seconds of clean speech is ideal)."
        )
    if data.shape[0] == 0 or data.shape[1] == 0:
        raise ValueError("The audio file contains no samples.")
    if sr <= 0:
        raise ValueError(f"The audio file reports an invalid sample rate ({sr}).")
    return data, int(sr)


def _sanitize(data: np.ndarray) -> tuple[np.ndarray, int]:
    """Replace NaN / inf samples with silence; return the count replaced."""
    bad = ~np.isfinite(data)
    n_bad = int(bad.sum())
    if n_bad:
        data = np.where(bad, 0.0, data)
    return data, n_bad


def _nonfinite_warning(n_bad: int) -> str:
    """Warning text for samples replaced by ``_sanitize``."""
    return f"Replaced {n_bad} corrupt (NaN/inf) sample(s) with silence."


def _remove_dc(audio: np.ndarray) -> np.ndarray:
    """Subtract the mean so a DC offset does not pose as signal or noise."""
    return audio - float(np.mean(audio)) if audio.size else audio


def _to_mono(data: np.ndarray) -> tuple[np.ndarray, str]:
    """Fold channels to mono without losing the voice.

    A plain average halves the voice when one channel is dead and cancels it
    when the channels are out of phase, so channels more than 20 dB below the
    loudest are left out, and if the average still loses more than 6 dB the
    loudest channel is used alone.

    Returns
    -------
    tuple[np.ndarray, str]
        The mono signal and a note describing any non-trivial choice.
    """
    if data.shape[1] == 1:
        return data[:, 0].copy(), ""
    rms = np.sqrt(np.mean(data ** 2, axis=0))
    loudest = int(np.argmax(rms))
    if rms[loudest] <= 0.0:
        return data[:, 0].copy(), ""
    active = rms >= rms[loudest] * 10.0 ** (-20.0 / 20.0)
    if int(active.sum()) == 1:
        return data[:, loudest].copy(), (
            f"Only channel {loudest + 1} carries the voice; the other channel(s) were dropped."
        )
    mix = data[:, active].mean(axis=1)
    if float(np.sqrt(np.mean(mix ** 2))) < 0.5 * rms[loudest]:
        return data[:, loudest].copy(), (
            "The channels are out of phase; "
            f"channel {loudest + 1} was used alone instead of a mono mix."
        )
    return mix, ""


def _measure(audio: np.ndarray, sr: int, channels: int, clipped_ratio: float) -> VoiceReport:
    """Measure a mono signal. Warnings are added by the caller."""
    stats = _level_stats(audio, sr, _DEFAULT_SILENCE_THRESHOLD_DB)
    segments = _speech_segments(stats.voiced, _min_segment_frames(_DEFAULT_MIN_SEGMENT_MS))
    speech_frames = sum(e - s for s, e in segments)
    loudness = _integrated_loudness(audio, sr)
    return VoiceReport(
        duration_s=len(audio) / float(sr),
        sample_rate=int(sr),
        channels=int(channels),
        peak_dbfs=_db(float(np.max(np.abs(audio))) if audio.size else 0.0),
        true_peak_dbfs=_db(true_peak(audio, sr, overlap=_TRUE_PEAK_OVERLAP)),
        loudness_lufs=max(_SILENCE_DB, loudness) if math.isfinite(loudness) else _SILENCE_DB,
        noise_floor_dbfs=stats.noise_floor_db,
        snr_db=stats.snr_db,
        clipped_ratio=float(clipped_ratio),
        speech_ratio=speech_frames / float(len(stats.voiced)) if len(stats.voiced) else 0.0,
    )


def _source_warnings(report: VoiceReport) -> list[str]:
    """Problems of the recording itself that processing cannot undo."""
    out: list[str] = []
    if report.clipped_ratio >= _WARN_CLIPPED_RATIO:
        out.append(
            f"The recording is clipped ({report.clipped_ratio * 100:.2f}% of samples). "
            "Clipping distortion is copied by the clone; re-record at a lower input level."
        )
    if report.speech_ratio > 0.0 and report.loudness_lufs < _WARN_QUIET_LUFS:
        out.append(
            f"The recording is very quiet ({report.loudness_lufs:.0f} LUFS); "
            "raising it also raises its noise. Record closer to the microphone."
        )
    return out


def _quality_warnings(report: VoiceReport) -> list[str]:
    """Warnings about the length, noise and pauses of the clip to be cloned."""
    if report.speech_ratio <= 0.0:
        return ["No speech was detected in the clip."]
    out: list[str] = []
    if report.duration_s < _WARN_MIN_DURATION_S:
        out.append(
            f"The clip is only {report.duration_s:.1f} s long; "
            f"use at least {_WARN_MIN_DURATION_S:.0f} s of speech for a stable clone."
        )
    elif report.duration_s > _WARN_MAX_DURATION_S:
        out.append(
            f"The clip is {report.duration_s:.0f} s long; cloning works best with "
            f"{_WARN_MIN_DURATION_S:.0f}-{_WARN_MAX_DURATION_S:.0f} s. "
            "Enable best-window selection or upload a shorter clip."
        )
    if report.snr_db < _WARN_LOW_SNR_DB:
        out.append(
            f"High background noise (estimated SNR {report.snr_db:.0f} dB); "
            "the clone will carry it. Record in a quieter place or closer to the microphone."
        )
    if report.speech_ratio < _WARN_MIN_SPEECH_RATIO:
        out.append(
            f"Only {report.speech_ratio * 100:.0f}% of the clip is speech; "
            "long pauses make the clone slow and hesitant."
        )
    return out
