"""Analysing, cleaning and transcribing the reference clip."""
from __future__ import annotations

import dataclasses
import html
import importlib
import importlib.metadata
import importlib.util
import json
import logging
import os
from typing import Any

import gradio as gr  # type: ignore
import soundfile as sf

from audiobook_factory.pipeline import AudiobookConfig
from audiobook_factory.voice_preprocessor import PreprocessConfig, analyze_voice, preprocess_with_report
from ui import api_client, shared

logger = logging.getLogger(__name__)


def _report_dict(report: Any) -> dict[str, Any]:
    """A ``VoiceReport`` (or its JSON form) as a plain dict."""
    if report is None:
        return {}
    if isinstance(report, dict):
        return report
    to_dict = getattr(report, "to_dict", None)
    return to_dict() if callable(to_dict) else dict(getattr(report, "__dict__", {}))


def _report_metrics(report: Any) -> str:
    """One line of measurements: duration, loudness, SNR, speech share."""
    data = _report_dict(report)
    if not data:
        return ""
    parts = []
    if data.get("duration_s") is not None:
        parts.append(f"Duration {float(data['duration_s']):.1f} s")
    if data.get("loudness_lufs") is not None:
        parts.append(f"Loudness {float(data['loudness_lufs']):.1f} LUFS")
    if data.get("snr_db") is not None:
        parts.append(f"SNR {float(data['snr_db']):.0f} dB")
    if data.get("speech_ratio") is not None:
        parts.append(f"Speech {float(data['speech_ratio']) * 100:.0f} %")
    return " · ".join(parts)


def _report_markdown(report: Any, ok_text: str) -> str:
    """Metrics line plus warnings; the success tick only without warnings."""
    data = _report_dict(report)
    warnings = [str(w) for w in (data.get("warnings") or []) if str(w).strip()]
    lines = []
    if warnings:
        lines.append(f"⚠️ **{len(warnings)} thing(s) to check**")
    else:
        lines.append(f"✅ {ok_text}")
    metrics = _report_metrics(data)
    if metrics:
        lines.append(metrics)
    if warnings:
        lines.append("\n".join(f"- {html.escape(w)}" for w in warnings))
    return "\n\n".join(lines)


def analyze_voice_clip(path: Any) -> str:
    """Measures a clip uploaded straight into Voice Studio and lists its problems."""
    path = shared._file_path(path)
    if not path:
        return "*Upload a reference clip, or carry one over from Voice Preprocessing.*"
    try:
        report = analyze_voice(path)
    except Exception as exc:
        return f"⚠️ Could not analyse this clip: {exc}"
    return _report_markdown(report, "Clip looks fine for cloning.")


def _preprocess_config(
    noise_reduce: Any, noise_strength: Any,
    gate: Any, gate_db: Any, gate_range: Any,
    highpass: Any, highpass_hz: Any,
    trim_silence: Any, shorten_pauses: Any, min_segment_ms: Any, max_silence_ms: Any,
    loudness_lufs: Any,
    resample: Any, target_sr: Any,
    best_window: Any, best_window_seconds: Any,
) -> PreprocessConfig:
    """``PreprocessConfig`` from the Voice Preprocessing controls."""
    base = PreprocessConfig()
    return PreprocessConfig(
        noise_reduce=bool(noise_reduce),
        noise_reduce_strength=shared._num(noise_strength, base.noise_reduce_strength),
        noise_gate=bool(gate),
        noise_gate_threshold_db=shared._num(gate_db, base.noise_gate_threshold_db),
        noise_gate_range_db=shared._num(gate_range, base.noise_gate_range_db),
        highpass_filter=bool(highpass),
        highpass_cutoff_hz=shared._num(highpass_hz, base.highpass_cutoff_hz, int),
        trim_silence=bool(trim_silence),
        silence_removal=bool(shorten_pauses),
        min_segment_ms=shared._num(min_segment_ms, base.min_segment_ms, int),
        max_silence_kept_ms=shared._num(max_silence_ms, base.max_silence_kept_ms, int),
        loudness_target_lufs=shared._num(loudness_lufs, base.loudness_target_lufs),
        formant_shift=False,
        resample=bool(resample),
        target_sample_rate=shared._num(target_sr, base.target_sample_rate, int),
        select_best_window=bool(best_window),
        best_window_seconds=shared._num(best_window_seconds, base.best_window_seconds),
    )


def _report_from_response(response: Any) -> dict[str, Any] | None:
    """The voice report a preprocess response carries, if the backend sent one."""
    try:
        data = json.loads(response.headers.get("x-voice-report") or "null")
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _preprocess_via_api(raw_path: str, cfg: PreprocessConfig) -> tuple[bytes, dict[str, Any] | None] | None:
    """Runs preprocessing on the backend.

    Returns None when the backend should not be used: it is down, its schema
    is unknown, or it does not accept a setting the user changed (dropping
    that setting silently would process the clip differently from what the
    screen shows).

    Raises
    ------
    _UiError
        The backend answered with an error.
    """
    import requests

    if not api_client.is_api_healthy():
        return None
    accepted = api_client._api_form_fields("/api/v1/preprocess")
    if not accepted:
        return None
    values = dataclasses.asdict(cfg)
    defaults = dataclasses.asdict(PreprocessConfig())
    dropped = [k for k, v in values.items() if k not in accepted and v != defaults[k]]
    if dropped:
        logger.info("Backend preprocess endpoint lacks %s; preprocessing in the UI process.", ", ".join(dropped))
        return None
    data = {
        key: (str(value).lower() if isinstance(value, bool) else value)
        for key, value in values.items() if key in accepted
    }
    try:
        with open(raw_path, "rb") as fh:
            r = api_client._api_request(
                "POST", "/api/v1/preprocess", data=data,
                files={"audio_file": (os.path.basename(raw_path), fh, "application/octet-stream")},
            )
    except requests.ConnectionError as exc:
        logger.info("Preprocess: backend went away (%s); preprocessing in the UI process.", exc)
        return None
    if r.status_code != 200:
        raise shared._UiError(f"❌ The backend could not preprocess the clip: {api_client._api_error_detail(r)}")
    return r.content, _report_from_response(r)


def run_preprocess(raw_audio: Any, *controls: Any) -> tuple[Any, str, Any]:
    """Cleans the uploaded clip and reports what the cloning model will hear.

    Returns
    -------
    tuple
        ``(audio for the player, status markdown, processed WAV bytes)``.
    """
    raw_path = shared._file_path(raw_audio)
    if not raw_path:
        return None, "⚠️ Upload a voice recording first.", None
    try:
        cfg = _preprocess_config(*controls)
        result = _preprocess_via_api(raw_path, cfg)
        if result is not None:
            out_bytes, report = result
            if report is None:
                report = analyze_voice(out_bytes)
        else:
            out_bytes, report = preprocess_with_report(raw_path, cfg, use_cache=False)
        sr, audio = shared._bytes_to_gradio_audio(out_bytes)
    except shared._UiError as exc:
        return None, str(exc), None
    except Exception as exc:
        logger.exception("Voice preprocessing failed")
        return None, f"❌ Preprocessing failed: {exc}", None
    return (sr, audio), _report_markdown(report, "Preprocessing complete."), out_bytes


def save_processed_voice(wav_bytes: Any, raw_audio: Any) -> tuple[str, Any]:
    """Hands the processed clip to Voice Studio."""
    if not wav_bytes:
        return "⚠️ Run preprocessing first.", gr.update()
    stem = os.path.splitext(os.path.basename(shared._file_path(raw_audio)))[0] or "narrator_voice"
    path = shared._temp_file(f"{stem}_processed.wav")
    try:
        with open(path, "wb") as fh:
            fh.write(wav_bytes)
    except OSError as exc:
        return f"❌ Could not save the processed clip: {exc}", gr.update()
    return "✅ Processed clip set as the narrator voice (see Voice Studio).", path


def _transcription_available() -> bool:
    """True when a Whisper backend and the verifier's ASR helper are present."""
    try:
        from audiobook_factory import chunk_verifier
    except Exception:
        return False
    verifier = getattr(chunk_verifier, "ChunkVerifier", None)
    if verifier is None or not callable(getattr(verifier, "_transcribe", None)):
        return False
    return any(importlib.util.find_spec(m) is not None for m in ("faster_whisper", "transformers"))


def transcribe_reference(voice_file: Any, language: Any, asr_model: Any) -> tuple[Any, str]:
    """Transcribes the reference clip with Whisper for the transcript box."""
    path = shared._file_path(voice_file)
    if not path:
        return gr.update(), "⚠️ Upload a reference clip first."
    try:
        from audiobook_factory.chunk_verifier import ChunkVerifier

        samples, rate = sf.read(path, dtype="float32", always_2d=True)
        verifier = ChunkVerifier(
            mode="asr",
            language=str(language or "English"),
            asr_model=str(asr_model or AudiobookConfig().verify_asr_model),
        )
        try:
            text = verifier._transcribe(samples.mean(axis=1), int(rate))
        finally:
            verifier.close()
    except Exception as exc:
        return gr.update(), f"❌ Transcription failed: {exc}"
    if not text:
        return gr.update(), "⚠️ Whisper returned nothing. Type the transcript by hand."
    return text, "✅ Transcribed. Read it once and correct any wrong word."
