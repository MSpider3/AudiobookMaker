"""Turns a mastered chapter WAV into the final audio file: encoder settings, tags and cover."""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
from typing import Callable

import soundfile as sf

from audiobook_factory import studio_sound
from audiobook_factory.config import AudiobookConfig
from audiobook_factory.utils import _check_rust
from audiobook_factory.text_extractor import ExtractedChapter
from audiobook_factory.book_metadata import extra_tags, tag_mp4_series


logger = logging.getLogger(__name__)

# Lossy formats whose bitrate is driven by AudiobookConfig.bitrate_kbps.
_BITRATE_FORMATS: tuple[str, ...] = ("mp3", "m4b", "m4a", "aac", "ogg")

# Containers a cover image can be attached to when combining.
_COVER_FORMATS: tuple[str, ...] = ("m4b", "m4a", "mp4", "mp3", "flac")


def _tag_series(config: AudiobookConfig, path: str, fmt: str) -> None:
    """Series tags for mp4-family files; a failure only loses the tag."""
    try:
        tag_mp4_series(config, path, fmt)
    except Exception as exc:
        logger.warning("Could not write the series tags to %s: %s", os.path.basename(path), exc)


def _encoder_args(config: AudiobookConfig) -> list[str]:
    """Builds FFmpeg output-side sample-rate, channel, codec and bitrate args.

    `-ar`/`-ac` are emitted as *output* options: filters such as loudnorm
    upsample internally and FFmpeg keeps that rate unless told otherwise.
    Format presets that carry their own quality (`-q:a`) or bitrate are
    stripped for bitrate-driven formats, because libmp3lame and libvorbis
    ignore `-b:a` whenever `-q:a` is present.
    """
    from audiobook_factory.ffmpeg_utils import get_format_settings

    preset = list(get_format_settings(config.output_format)[0])
    args = ["-ar", str(int(config.sample_rate)), "-ac", str(int(getattr(config, "channels", 1) or 1))]
    if config.output_format not in _BITRATE_FORMATS:
        return args + preset

    codec_args: list[str] = []
    skip_next = False
    for token in preset:
        if skip_next:
            skip_next = False
            continue
        if token in ("-q:a", "-b:a"):
            skip_next = True
            continue
        codec_args.append(token)
    return args + codec_args + ["-b:a", f"{int(getattr(config, 'bitrate_kbps', 64) or 64)}k"]


def _tag_mp3(path: str, chapter: ExtractedChapter, config: AudiobookConfig, idx: int) -> None:
    """Writes ID3 tags onto an MP3 produced by the Rust encoder.

    The Rust fast path writes a bare MPEG stream, so without this the file
    carries no title/author/album/track for audiobook players to read.
    """
    from mutagen.id3 import ID3, TALB, TCOM, TCON, TDRC, TIT2, TPE1, TRCK, TXXX

    tags = ID3()
    tags.add(TIT2(encoding=3, text=chapter.title))
    tags.add(TPE1(encoding=3, text=config.author))
    tags.add(TALB(encoding=3, text=config.book_title))
    tags.add(TRCK(encoding=3, text=str(idx)))
    tags.add(TCON(encoding=3, text="Audiobook"))
    # The same frames ffmpeg writes for these keys (other keys become TXXX).
    frames = {"composer": TCOM, "date": TDRC}
    for key, value in extra_tags(config):
        frame = frames.get(key)
        tags.add(frame(encoding=3, text=value) if frame else TXXX(encoding=3, desc=key, text=value))
    tags.save(path, v2_version=3)


def _ensure_valid_cover_image(raw_cover: str | None, work_dir: str) -> str:
    """Returns a cover image path FFmpeg can embed, converting if necessary.

    JPEG and PNG are used as they are; anything else is converted to JPEG in
    ``work_dir``. Returns ``""`` when there is no usable cover.
    """
    if not raw_cover or not os.path.exists(raw_cover):
        return ""
    try:
        if os.path.splitext(raw_cover)[1].lower() in (".jpg", ".jpeg", ".png"):
            return raw_cover
        from PIL import Image
        img = Image.open(raw_cover)
        if img.mode in ("RGBA", "P", "LA"):
            img = img.convert("RGB")
        os.makedirs(work_dir, exist_ok=True)
        conv_path = os.path.join(work_dir, "cover_converted.jpg")
        img.save(conv_path, format="JPEG", quality=95)
        return conv_path
    except Exception as exc:
        logger.warning("Cover image conversion failed (%s). Using original.", exc)
        return raw_cover


def _get_cover_flags(fmt: str, include_cover: bool) -> list[str]:
    """Returns the FFmpeg stream-mapping flags that attach a cover image (input 1)."""
    if not include_cover:
        return []
    f = (fmt or "").lower()
    if f == "mp3":
        return ["-map", "0:a", "-map", "1:v", "-c:v", "copy", "-disposition:v", "attached_pic", "-id3v2_version", "3"]
    if f in ("m4b", "m4a", "mp4", "flac"):
        return ["-map", "0:a", "-map", "1:v", "-c:v", "copy", "-disposition:v", "attached_pic"]
    return ["-map", "0:a", "-map", "1:v", "-c:v", "copy"]


def _check_length(master_wav: str, out_path: str, post_speed: float) -> None:
    """Raises when the encoded file plays shorter than the joined audio; the cut file is removed."""
    from audiobook_factory.retail_check import _ANALYSIS_RATE, _decoded_blocks

    expected = sf.info(master_wav).duration / post_speed
    seconds = sum(len(block) for block in _decoded_blocks(out_path)) / _ANALYSIS_RATE
    # Real encoders and atempo land within 0.02 s; a lost sentence is well over half a second.
    if seconds < expected - 0.5:
        os.remove(out_path)
        raise RuntimeError(f"Encoded audio is cut short: {seconds:.1f} s of {expected:.1f} s.")


def _encode_chapter(
    master_wav: str,
    out_path: str,
    config: AudiobookConfig,
    chapter: ExtractedChapter,
    idx: int,
    valid_cover: str,
    post_speed: float,
    normalized: bool,
    log: Callable[[str], None],
) -> None:
    """Encodes a mastered chapter WAV; with studio sound or the review report on, checks its length.

    Raises:
        RuntimeError: If FFmpeg fails or the encoded file is cut short.
    """
    _write_encoded(master_wav, out_path, config, chapter, idx, valid_cover, post_speed, normalized, log)
    if studio_sound.enabled(config) or getattr(config, "review_report", False) is True:
        _check_length(master_wav, out_path, post_speed or 1.0)


def _write_encoded(
    master_wav: str,
    out_path: str,
    config: AudiobookConfig,
    chapter: ExtractedChapter,
    idx: int,
    valid_cover: str,
    post_speed: float,
    normalized: bool,
    log: Callable[[str], None],
) -> None:
    """Encodes a mastered chapter WAV to the requested output format.

    The WAV is already loudness-normalised by the chapter pipeline, so this
    step only converts: sample rate, channels, codec, tags, cover and, when
    the TTS engine cannot change speed itself, a pitch-preserving
    time-stretch. Loudness is applied here only if mastering could not do it.

    Raises:
        RuntimeError: If FFmpeg fails.
    """
    fmt = config.output_format
    native_rate = sf.info(master_wav).samplerate
    channels = int(getattr(config, "channels", 1) or 1)
    needs_convert = native_rate != int(config.sample_rate) or channels != 1
    has_cover = bool(valid_cover and os.path.exists(valid_cover))

    filters: list[str] = []
    if abs(post_speed - 1.0) > 1e-3:
        filters.append(f"atempo={post_speed:.4f}")
    if not normalized:
        filters.append(f"loudnorm=I={config.lufs}:TP={config.true_peak}:LRA=11")

    if not has_cover and not needs_convert and not filters:
        if fmt == "wav":
            shutil.copyfile(master_wav, out_path)
            return
        if fmt == "mp3" and _check_rust():
            import audiobook_rust as _audiobook_rust  # fresh local import
            try:
                # Loudness is re-measured here but the gain comes out at ~0 dB:
                # the input is already at target.
                _audiobook_rust.master_audio(
                    [master_wav], out_path, 0.0, int(native_rate),
                    float(config.lufs), float(config.true_peak),
                    int(getattr(config, "bitrate_kbps", 64)),
                )
                try:
                    _tag_mp3(out_path, chapter, config, idx)
                except Exception as tag_err:
                    log(f"  [Ch{idx}] ⚠ Could not write MP3 tags: {tag_err}")
                return
            except Exception as rust_err:
                log(f"  [Ch{idx}] ⚠ Rust MP3 encode failed ({rust_err}). Falling back to FFmpeg.")

    def _build_cmd(include_cover: bool) -> list[str]:
        cmd = ["ffmpeg", "-y", "-i", master_wav]
        if include_cover:
            cmd += ["-i", valid_cover]
        if filters:
            cmd += ["-af", ",".join(filters)]
        cmd += _encoder_args(config)
        cmd += _get_cover_flags(fmt, include_cover)
        cmd += [
            "-metadata", f"title={chapter.title}",
            "-metadata", f"artist={config.author}",
            "-metadata", f"album={config.book_title}",
            "-metadata", f"track={idx}",
            "-metadata", "genre=Audiobook",
            *[a for k, v in extra_tags(config) for a in ("-metadata", f"{k}={v}")],
            out_path,
        ]
        return cmd

    try:
        subprocess.run(_build_cmd(has_cover), check=True, capture_output=True)
    except subprocess.CalledProcessError as e:
        stderr_log = e.stderr.decode("utf-8", errors="replace") if e.stderr else str(e)
        if not has_cover:
            raise RuntimeError(f"FFmpeg encoding failed: {stderr_log[-600:]}")
        log(f"  [Ch{idx}] ⚠ Cover embedding failed ({stderr_log[:200]}). Retrying without cover image...")
        try:
            subprocess.run(_build_cmd(False), check=True, capture_output=True)
        except subprocess.CalledProcessError as e2:
            stderr_log2 = e2.stderr.decode("utf-8", errors="replace") if e2.stderr else str(e2)
            raise RuntimeError(f"FFmpeg encoding failed: {stderr_log2[-600:]}")
    _tag_series(config, out_path, fmt)
