"""Measure near-digital silence at the edges of narration audio."""

from __future__ import annotations

import numpy as np


_SILENCE_THRESHOLD = 1e-5


def edge_padding(samples: np.ndarray, sample_rate: int) -> tuple[int, int]:
    """Return leading and trailing silence in frames without altering the audio.

    Samples are normalized mono values or a frame-by-channel array. A frame
    counts as silence only when every channel is within the threshold.
    Each measurement is capped at half a second. Empty, nonfinite, and
    entirely silent inputs return zero for both edges.
    """
    frames = np.asarray(samples)
    window = max(1, sample_rate * 3 // 5)
    if len(frames) > 2 * window:
        frames = np.concatenate((frames[:window], frames[-window:]))
    if sample_rate <= 0 or not frames.size or not np.isfinite(frames).all():
        return 0, 0

    audible = (frames < -_SILENCE_THRESHOLD) | (frames > _SILENCE_THRESHOLD)
    if frames.ndim == 2:
        audible = audible.any(axis=1)
    if not audible.any():
        return 0, 0

    cap = sample_rate // 2
    return min(int(audible.argmax()), cap), min(int(audible[::-1].argmax()), cap)


def file_padding(path: str) -> tuple[float, float]:
    """Return leading and trailing silence in seconds using bounded file reads.

    For long files, read only the first and last 0.6 seconds. If both windows
    are entirely silent, leave the planned pause unchanged.
    """
    import soundfile

    with soundfile.SoundFile(path) as audio:
        sample_rate = audio.samplerate
        window = max(1, sample_rate * 3 // 5)
        if audio.frames <= 2 * window:
            leading, trailing = edge_padding(audio.read(), sample_rate)
        else:
            head = audio.read(window)
            audio.seek(audio.frames - window)
            leading, trailing = edge_padding(np.concatenate((head, audio.read(window))), sample_rate)

    return leading / sample_rate, trailing / sample_rate


def remaining_gap(target: float, trailing: float, leading: float) -> float:
    """Calculate only the missing seconds. Never cut generated audio."""
    return max(0.0, round(target - trailing - leading, 9))


def timeline_chunks(planned: list, timeline: list[tuple[int, str, float]]) -> list:
    """Use acoustic gaps and actual split or edited text for subtitle timing."""
    from dataclasses import replace

    result = []
    for owner, text, pause in timeline:
        original = planned[owner]
        if original.text == text:
            result.append(replace(original, pause_after=pause))
        else:
            result.append(replace(original, text=text, sentences=(text,), emphasis=(), pause_after=pause))
    return result
