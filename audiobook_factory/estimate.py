"""
audiobook_factory/estimate.py
=============================
A rough guess of how long a run takes, from the text alone: characters to
audio length, then audio length to wall time with the engine's speed measured
on Kaggle T4 GPUs (``registry.ENGINE_SPEED_T4``). Loads no model.

Not modelled: model load time (not documented per engine) and
``parallel_mode`` (the speeds are for long chapters; the README measures many
short chapters running slower under ``chunks``).
"""
from __future__ import annotations

from audiobook_factory.tts_providers.registry import ENGINE_SPEED_T4, canonical_name

# About 150 words per minute of English is 15 characters per second; CJK text
# is read character by character.
CHARS_PER_SECOND: float = 15.0
_CJK_SECONDS_PER_CHAR: float = 0.22
_SECONDS_PER_MINUTE: int = 60
_MINUTES_PER_HOUR: int = 60
NO_ESTIMATE: str = "no estimate for this engine yet"


def estimate_audio_seconds(text: str, speed: float = 1.0) -> float:
    """Rough spoken length of *text* in seconds."""
    cjk = sum(
        1 for ch in text
        if "぀" <= ch <= "ヿ" or "㐀" <= ch <= "鿿" or "가" <= ch <= "힣"
    )
    seconds = cjk * _CJK_SECONDS_PER_CHAR + (len(text) - cjk) / CHARS_PER_SECOND
    return seconds / speed if speed and speed > 0 else seconds


def speed_factor(engine: str, gpu_count: int) -> float | None:
    """Audio seconds produced per synthesis second on *gpu_count* T4s.

    One GPU runs at ``two_gpu_speed / gain``; each further GPU adds
    ``gain - 1`` of that. None when the engine, or that GPU count, was not measured.
    """
    try:
        two_gpu, gain = ENGINE_SPEED_T4.get(canonical_name(engine), (None, None))
    except ValueError:
        return None
    if two_gpu is None or gpu_count < 1:
        return None
    if gain is None:
        return two_gpu if gpu_count == 2 else None
    return two_gpu / gain * (1 + (gpu_count - 1) * (gain - 1))


def estimate_wall_seconds(audio_seconds: float, engine: str, gpu_count: int) -> float | None:
    """Expected wall time to synthesize *audio_seconds*, or None without a measurement."""
    factor = speed_factor(engine, gpu_count)
    return None if factor is None else audio_seconds / factor


def format_estimate(audio_seconds: float, engine: str, gpu_count: int) -> str:
    """One line such as ``≈ 1 h 20 min on 2× T4, rough``, or why there is none."""
    if audio_seconds <= 0:
        return "nothing left to generate"
    seconds = estimate_wall_seconds(audio_seconds, engine, gpu_count)
    if seconds is None:
        if gpu_count < 1:
            return "no estimate without a GPU"
        known = speed_factor(engine, 2) is not None
        return f"no estimate for {gpu_count} GPU(s) with this engine yet" if known else NO_ESTIMATE
    minutes = max(1, round(seconds / _SECONDS_PER_MINUTE))
    hours, minutes = divmod(minutes, _MINUTES_PER_HOUR)
    text = f"{hours} h {minutes} min" if hours else f"{minutes} min"
    return f"≈ {text} on {gpu_count}× T4, rough"
