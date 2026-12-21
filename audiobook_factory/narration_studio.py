"""Assemble narration clips and their planned pauses into a chapter WAV."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .narration_edges import file_padding, remaining_gap


_BLOCK_FRAMES = 65_536
_ROOM_TONE_RMS = 10 ** (-70 / 20)
_ROOM_TONE_PEAK = 10 ** (-60 / 20)


def _room_tone_gain(tone, sample_rate: int) -> float:
    import numpy as np

    if tone.channels != 1 or tone.samplerate != sample_rate or tone.frames <= 0:
        raise ValueError("Room tone must be nonempty, mono, and match the chapter sample rate")
    energy = 0.0
    peak = 0.0
    for block in tone.blocks(blocksize=_BLOCK_FRAMES, dtype="float64"):
        if not np.isfinite(block).all():
            raise ValueError("Room tone contains nonfinite samples")
        energy += float(np.dot(block, block))
        peak = max(peak, float(np.max(np.abs(block))))
    tone.seek(0)
    if peak == 0:
        return 1.0
    return min(1.0, _ROOM_TONE_RMS / (energy / tone.frames) ** 0.5, _ROOM_TONE_PEAK / peak)


def _write_pause(destination, frames: int, tone, gain: float) -> None:
    import numpy as np

    while frames > 0:
        count = min(frames, _BLOCK_FRAMES)
        if tone is None:
            block = np.zeros((count, destination.channels), dtype=np.float32)
        else:
            start = tone.tell()
            block = tone.read(count, dtype="float32", always_2d=True)
            if len(block) != min(count, tone.frames - start):
                raise ValueError("Room tone stopped before its declared length")
            if len(block) < count:
                missing = count - len(block)
                tone.seek(0)
                wrap_frames = min(missing, tone.frames)
                wrap = tone.read(wrap_frames, dtype="float32", always_2d=True)
                if len(wrap) != wrap_frames:
                    raise ValueError("Room tone stopped before its declared length")
                block = np.concatenate((block, np.resize(wrap, (missing, 1))))
                tone.seek((start + count) % tone.frames)
            block = np.repeat(block * gain, destination.channels, axis=1)
        destination.write(block)
        frames -= len(block)


def _assemble_raw(
    clips: list[tuple[Path, int]], raw: Path, room_tone: Path | None,
) -> tuple[int, int]:
    from contextlib import ExitStack

    import numpy as np
    import soundfile as sf

    sample_rate = channels = 0
    padding = []
    for path, pause_ms in clips:
        if type(pause_ms) is not int or pause_ms < 0:
            raise ValueError(f"Pause must be a nonnegative integer in milliseconds: {path}")
        with sf.SoundFile(str(path)) as clip:
            if clip.frames <= 0:
                raise ValueError(f"Empty narration clip: {path}")
            if not sample_rate:
                sample_rate, channels = clip.samplerate, clip.channels
            if (clip.samplerate, clip.channels) != (sample_rate, channels):
                raise ValueError(f"Clip sample rate or channel count differs from the chapter: {path}")
        padding.append(file_padding(str(path)))

    with ExitStack() as stack:
        tone = None
        gain = 0.0
        if room_tone is not None:
            tone = stack.enter_context(sf.SoundFile(str(room_tone)))
            gain = _room_tone_gain(tone, sample_rate)
        destination = stack.enter_context(
            sf.SoundFile(str(raw), mode="w", samplerate=sample_rate, channels=channels,
                         format="WAV", subtype="FLOAT")
        )
        for index, (path, pause_ms) in enumerate(clips):
            with sf.SoundFile(str(path)) as clip:
                if (clip.samplerate, clip.channels) != (sample_rate, channels) or clip.frames <= 0:
                    raise ValueError(f"Narration clip changed during assembly: {path}")
                frames_read = 0
                for block in clip.blocks(blocksize=_BLOCK_FRAMES, dtype="float32", always_2d=True):
                    if not np.isfinite(block).all():
                        raise ValueError(f"Narration clip contains nonfinite samples: {path}")
                    destination.write(block)
                    frames_read += len(block)
                if frames_read != clip.frames:
                    raise ValueError(f"Narration clip stopped before its declared length: {path}")
            next_leading = padding[index + 1][0] if index + 1 < len(padding) else 0.0
            pause = remaining_gap(pause_ms / 1000, padding[index][1], next_leading)
            _write_pause(destination, round(pause * sample_rate), tone, gain)
    return sample_rate, channels


def assemble(
    clips: list[tuple[Path, int]], output: Path, *,
    room_tone: Path | None = None, master: bool = False,
) -> None:
    """Write a chapter WAV from ordered (clip, pause-after milliseconds) pairs.

    Each pause credits the existing trailing and next leading clip silence.
    Added pauses are silent unless a matching mono room-tone recording is
    supplied. Clips must share a sample rate and channel count. Mastering
    optionally uses FFmpeg loudnorm at -18 integrated LUFS and -2 dBTP.
    The output is replaced atomically after successful assembly and mastering.
    """
    if not clips:
        raise ValueError("At least one narration clip is required")
    output = Path(output)
    with TemporaryDirectory(prefix=".narration-", dir=output.parent) as temporary:
        raw = Path(temporary) / "raw.wav"
        sample_rate, channels = _assemble_raw(clips, raw, room_tone)
        result = raw
        if master:
            result = Path(temporary) / "master.wav"
            subprocess.run(
                ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                 "-i", str(raw), "-af", "loudnorm=I=-18:TP=-2:LRA=11",
                 "-ar", str(sample_rate), "-ac", str(channels), "-c:a", "pcm_f32le",
                 str(result)],
                check=True,
            )
        os.replace(result, output)
