"""Recorded voice styles of one narrator: ``neutral.wav`` plus optional soft, tense, angry and projected."""
from __future__ import annotations

import dataclasses
import hashlib
import logging
import os
import shutil
from collections.abc import Callable
from pathlib import Path

import soundfile as sf

from .config import AudiobookConfig
from .narration_delivery import line_style
from .narration_rules import STYLES

logger = logging.getLogger(__name__)

_MAX_TRANSCRIPT_BYTES = 64 * 1024
_NAMES = frozenset(name for style in STYLES for name in (f"{style}.wav", f"{style}.txt", f"{style}.wav.txt"))


def palette_file(folder: Path, style: str) -> Path:
    """The recording that speaks *style*: angry falls back to tense, everything else to neutral."""
    wav = folder / f"{style}.wav"
    if style == "angry" and not wav.is_file():
        wav = folder / "tense.wav"
    return wav if wav.is_file() else folder / "neutral.wav"


def _sidecars(wav: Path) -> tuple[Path, Path]:
    return Path(str(wav) + ".txt"), wav.with_suffix(".txt")


def sidecar_words(wav: Path) -> str:
    """The transcript stored next to a recording, or ``""``."""
    for sidecar in _sidecars(wav):
        if sidecar.is_file():
            words = sidecar.read_text(encoding="utf-8-sig").strip()
            if words:
                return words
    return ""


def _check_engine(config: AudiobookConfig) -> bool:
    """Reject engines that do not clone a recording; return True when they also need transcripts."""
    from .tts_providers.registry import canonical_name, provider_info

    info = provider_info(config.tts_provider_name)
    if not info.supports_voice_clone:
        raise ValueError(f"{info.display_name} cannot clone a voice from a recording; clear the voice palette.")
    if config.voice_preset:
        raise ValueError("A voice palette cannot be used with a voice preset; clear one of them.")
    model = config.tts_model_name.strip()
    if canonical_name(config.tts_provider_name) == "kitten" and model in info.models and model != info.default_model:
        raise ValueError(f"{model} only has built-in voices; choose {info.default_model} or clear the voice palette.")
    if canonical_name(config.tts_provider_name) == "qwen" and not config.tts_model_name.lower().endswith("-base"):
        raise ValueError("A voice palette needs a Qwen Base model.")
    return info.transcript == "required" and not (config.tts_options or {}).get("allow_missing_transcript")


def _check_recording(wav: Path, need_words: bool) -> None:
    try:
        frames = sf.info(str(wav)).frames
    except Exception as exc:
        raise ValueError(f"Voice palette: cannot read {wav.name}: {exc}") from exc
    if not frames:
        raise ValueError(f"Voice palette: {wav.name} holds no audio.")
    for sidecar in _sidecars(wav):
        if not sidecar.is_file():
            continue
        try:
            usable = (sidecar.stat().st_size <= _MAX_TRANSCRIPT_BYTES
                      and sidecar.read_text(encoding="utf-8-sig").strip())
        except (OSError, UnicodeError):
            usable = False
        if not usable:
            raise ValueError(f"Voice palette: {sidecar.name} is empty, too large or not UTF-8 text.")
    if need_words and not sidecar_words(wav):
        raise ValueError(f"Voice palette: this engine needs the transcript of {wav.name} ({wav.stem}.txt).")


def check(config: AudiobookConfig) -> None:
    """Fail before any speech when the engine or a file of the palette cannot be used."""
    need_words = _check_engine(config)
    folder = Path(config.voice_palette)
    if not (folder / "neutral.wav").is_file():
        raise ValueError(f"Voice palette: missing neutral.wav in {folder}")
    for style in STYLES:
        wav = folder / f"{style}.wav"
        if wav.is_file():
            _check_recording(wav, need_words)


def reference(config: AudiobookConfig, style: str = "neutral") -> AudiobookConfig:
    """*config* with the recording of *style* and its transcript as the voice reference."""
    wav = palette_file(Path(config.voice_palette), style)
    return dataclasses.replace(config, voice_preset="", voice_file=str(wav), voice_transcript=sidecar_words(wav))


def line_references(config: AudiobookConfig, chunks: list) -> list[tuple[str, str, bytes]]:
    """``(recording, transcript, WAV bytes)`` for each planned chunk, shared between equal recordings."""
    if chunks and getattr(chunks[0], "reviewed", False):
        styles = [chunk.style for chunk in chunks]
    else:
        from .narration_continuity import dialogue_styles

        styles = dialogue_styles([c.text for c in chunks], [c.paragraph_end for c in chunks])
    folder = Path(config.voice_palette)
    loaded: dict[Path, tuple[str, str, bytes]] = {}
    result = []
    for style, chunk in zip(styles, chunks):
        wav = palette_file(folder, line_style(style, chunk.text))
        if wav not in loaded:
            loaded[wav] = str(wav), sidecar_words(wav), wav.read_bytes()
        result.append(loaded[wav])
    return result


def digest(voice: tuple[str, str, bytes]) -> str:
    """Identifies a recording and its transcript in cache keys, wherever the folder is."""
    return hashlib.sha256(voice[2]).hexdigest() + hashlib.sha256(voice[1].encode()).hexdigest()


def compare(config: AudiobookConfig, log: Callable[[str], None] = logger.warning) -> None:
    """Warn about a style recording that may be another speaker. Never blocks."""
    from . import voice_similarity

    folder = Path(config.voice_palette)
    others = [folder / f"{s}.wav" for s in STYLES if s != "neutral" and (folder / f"{s}.wav").is_file()]
    if not others:
        return
    model = voice_similarity.VoiceSimilarity("cpu")
    try:
        neutral = model.embed(*sf.read(str(folder / "neutral.wav"), dtype="float32"))
        floor = model.floor(config.verify_min_voice_similarity)
        for wav in others:
            score = model.similarity_to(neutral, *sf.read(str(wav), dtype="float32"))
            if score < floor:
                log(f"⚠ Voice palette: {wav.name} may be a different speaker than neutral.wav "
                    f"(similarity {score:.2f}, expected {floor:.2f}).")
    except Exception as exc:
        log(f"⚠ Voice palette: could not compare the recordings ({exc}).")
    finally:
        model.close()


def stash(config: AudiobookConfig, log: Callable[[str], None]) -> AudiobookConfig:
    """Copy the recordings into ``<book>/voice/palette`` so a later run still has them."""
    source = Path(config.voice_palette).resolve()
    target = (Path(config.output_dir) / "voice" / "palette").resolve()
    if source == target:
        return dataclasses.replace(config, voice_palette=str(target))
    try:
        target.mkdir(parents=True, exist_ok=True)
        for name in _NAMES:
            # A style the narrator removed must not stay behind.
            (target / name).unlink(missing_ok=True)
            # Only recordings and their transcripts: the book folder is served by the UI.
            if (source / name).is_file() and (source / f"{name.split('.')[0]}.wav").is_file():
                shutil.copyfile(source / name, target / name)
    except OSError as exc:
        log(f"[Pipeline] ⚠ Could not keep a copy of the voice palette in the book folder ({exc}).")
        return config
    return dataclasses.replace(config, voice_palette=str(target))


def upload_note(paths: list[str] | None) -> str:
    """One short message naming uploaded files that are not part of a palette."""
    unknown = sorted({os.path.basename(p) for p in paths or []} - _NAMES)
    if not unknown:
        return ""
    return f"Ignored: {', '.join(unknown)}. Use neutral, soft, tense, angry or projected (.wav and .txt)."


def from_uploads(paths: list[str] | None, parent: str) -> str:
    """Gather uploaded files into one folder under *parent*, named after their content."""
    known = sorted((p for p in paths or [] if os.path.basename(p) in _NAMES), key=os.path.basename)
    if not known:
        return ""
    content = hashlib.sha256()
    for path in known:
        data = Path(path).read_bytes()
        content.update(f"{os.path.basename(path)}\0{len(data)}\0".encode() + data)
    folder = os.path.join(parent, f"palette_{content.hexdigest()[:16]}")
    os.makedirs(folder, exist_ok=True)
    for path in known:
        shutil.copyfile(path, os.path.join(folder, os.path.basename(path)))
    return folder
