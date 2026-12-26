"""What a chapter will say and what identifies it.

Speech text, planned chunks, delivery, and the keys that decide whether kept speech is still valid.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any

import regex  # third-party; unlike `re` it supports a match timeout

from audiobook_factory import studio_sound, voice_palette
from audiobook_factory.config import AudiobookConfig
from audiobook_factory.credits import is_credit_entry
from audiobook_factory import chunk_store
from audiobook_factory.narration_delivery import (
    Direction, direction_option, needs_no_transcript, stresses_words, takes_style, with_emphasis,
)
from audiobook_factory.text_extractor import ExtractedChapter
from audiobook_factory.progress_io import read_progress_file


logger = logging.getLogger(__name__)

# Sidecar in each chapter temp dir recording what its cached chunk WAVs were
# synthesized from, so a resume never splices in audio made from other
# text, another voice, or different TTS settings.
_CHUNK_CACHE_KEY_FILE: str = "chunk_cache.key"
_CHUNK_NOVOICE_KEY_FILE: str = "chunk_cache_novoice.key"

_MAX_PRONUNCIATION_PATTERN_CHARS: int = 200
# Per pattern per call: generous for normal rules on a chapter, short enough that a ReDoS pattern cannot stall a worker.
_PRONUNCIATION_REGEX_TIMEOUT_SEC: float = 1.0


def _apply_pronunciation(text: str, pron_map: dict) -> str:
    """Apply all regex search-replace pairs to *text* before TTS.

    Over-long patterns are treated as literal strings. Other patterns run
    under a per-call timeout (``regex`` package), so a catastrophic pattern
    such as ``(a+)+$`` cannot hang the worker: on timeout it is applied as a
    literal string instead.
    """
    for pattern, replacement in pron_map.items():
        if len(pattern) > _MAX_PRONUNCIATION_PATTERN_CHARS:
            logger.warning("[pipeline] Pronunciation pattern treated as literal (too long): %.60r", pattern)
            text = text.replace(pattern, replacement)
            continue
        try:
            text = regex.sub(pattern, replacement, text, timeout=_PRONUNCIATION_REGEX_TIMEOUT_SEC)
        except TimeoutError:
            logger.warning("[pipeline] Pronunciation pattern timed out; treated as literal: %.60r", pattern)
            text = text.replace(pattern, replacement)
        except regex.error:
            # Treat as literal string if the pattern is invalid.
            text = text.replace(pattern, replacement)
    return text


def _narration_keys(config: AudiobookConfig, tasks: list) -> dict[int, str]:
    """Detect edits before completed chapter and single-file shortcuts."""
    studio = studio_sound.enabled(config)
    if config.narration_script is None and not (
            config.contextual_pronunciation or config.narration_dictionary or config.voice_palette or studio):
        return {}
    voice = _chunk_cache_fingerprint(config, _review_settings(config))
    output = [config.output_format, config.bitrate_kbps, config.channels, config.sample_rate,
              config.lufs, config.true_peak, config.export_srt, config.export_lrc, config.export_vtt,
              config.export_text, config.author, config.book_title, config.narrator, config.narration_pacing,
              config.series, config.series_index, config.year, config.description, config.single_file_mode]
    if config.cover_image and os.path.isfile(config.cover_image):
        output.append(hashlib.sha256(Path(config.cover_image).read_bytes()).hexdigest())
    if studio:  # only when on: today's keys stay as they are
        output += [config.audio_repair, config.room_tone, config.voice_polish]
    keys = {}
    for num, chapter in tasks:
        chunks = _plan_chapter_chunks(config, chapter)[2]
        if config.narration_script is not None and not (chunks and getattr(chunks[0], "row_id", None)) \
                and not is_credit_entry(chapter.title, chapter.num, chapter.text) \
                and not (config.voice_palette or studio):
            continue  # a classic chapter of a partly reviewed book
        plan = [(c.text, c.pause_after, getattr(c, "row_id", None), getattr(c, "display", None),
                 getattr(c, "takes", 1), getattr(c, "take", None)) for c in chunks]
        payload = [voice, output, num, chapter.title, plan, _line_keys(config, chunks)]
        keys[num] = hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()
    return keys


def _is_rebuild_only(config: AudiobookConfig) -> bool:
    """True when the run only re-masters chapters from kept chunks (every ``redo_chunks`` list is empty): no TTS needed."""
    redo = chunk_store.normalize_redo(getattr(config, "redo_chunks", None))
    return bool(redo) and not any(redo.values()) and not (
        config.force_reprocess or getattr(config, "redo_chapters", None) or getattr(config, "redo_flagged", False)
    )


def _voice_gone(config: AudiobookConfig) -> bool:
    """A narrator clip is set but its file no longer exists."""
    return bool(config.voice_file) and not os.path.isfile(config.voice_file)


def _directed_styles(config: AudiobookConfig, chunks: list) -> list[Direction | None] | None:
    """Freeze supported dialogue direction and word stress in reading order before dispatch."""
    options = getattr(config, "tts_options", None) or {}
    if options.get("emotion_mode") != "directed" and options.get("dialogue_delivery") != "directed":
        return None
    from audiobook_factory.tts_providers.registry import canonical_name

    name = canonical_name(config.tts_provider_name)
    if options.get(direction_option(name)) != "directed":
        return None
    if name == "qwen":
        from audiobook_factory.tts_providers.qwen_provider import supports_dialogue_direction
        if not supports_dialogue_direction(config.tts_model_name, config.language):
            return None
    elif name != "indextts" and not (takes_style(name, config.language)
                                     and needs_no_transcript(name, config.voice_transcript)):
        return None
    if chunks and getattr(chunks[0], "reviewed", False):
        styles = [chunk.style for chunk in chunks]
    else:
        from audiobook_factory.narration_continuity import chunk_styles
        # An engine without delivery in this language keeps the English reading, and so its cache keys.
        language = config.language if takes_style(name, config.language) else "English"
        styles = chunk_styles(chunks, getattr(config, "emotional_continuity", False), language)
    if stresses_words(name):
        styles = [with_emphasis(style, c.text, c.emphasis) for style, c in zip(styles, chunks)]
    return styles if any(styles) else None


def _line_keys(config: AudiobookConfig, chunks: list) -> list | None:
    """Per-chunk cache parts: the direction and, with a palette, the recording that speaks the line."""
    styles = _directed_styles(config, chunks)
    if not config.voice_palette or (_is_rebuild_only(config) and _voice_gone(config)):
        return styles
    voices = voice_palette.line_references(config, chunks)
    # Hash each recording once, not once per line.
    digests = {path: voice_palette.digest(voice) for path, voice in {v[0]: v for v in voices}.items()}
    keys = [[styles[i] if styles else None, digests[voice[0]]] for i, voice in enumerate(voices)]
    from audiobook_factory.tts_providers.registry import canonical_name

    if canonical_name(config.tts_provider_name) != "qwen":
        return keys
    # Qwen speaks styled lines with the identity of neutral.wav, so that is part of their key too.
    neutral = voice_palette.palette_file(Path(config.voice_palette), "neutral")
    narrator = hashlib.sha256(neutral.read_bytes()).hexdigest()
    return [key + [narrator] if voice[0] != str(neutral) else key for key, voice in zip(keys, voices)]


def _review_settings(config: AudiobookConfig) -> list[str]:
    """Changes that affect physical splits or which takes pass verification."""
    return [json.dumps(["reviewed", config.max_len, config.sample_rate, config.verify_chunks,
                        config.verify_max_retries, config.verify_asr_model, config.verify_max_wer,
                        config.verify_voice, config.verify_min_voice_similarity])]


def _cache_inputs(config: AudiobookConfig, chunks: list, styles: list[Direction | None] | None) -> list[str]:
    """Keep classic keys stable and include take choices in both reviewed keys."""
    if chunks and getattr(chunks[0], "row_id", None):
        return _review_settings(config) + [
            json.dumps([c.text, styles[i] if styles else None, c.takes, c.take])
            for i, c in enumerate(chunks)
        ]
    return [c.text for c in chunks] if styles is None else [
        json.dumps([c.text, style]) for c, style in zip(chunks, styles)
    ]


def _chunk_cache_fingerprint(config: AudiobookConfig, tts_jobs: list[str], with_voice: bool = True) -> str:
    """Hashes everything that determines what a chapter's chunk WAVs sound like.

    Cached chunks are only reusable when the chunk text, the narrator voice
    and the TTS settings are all unchanged.
    """
    voice_digest = ""
    # With a palette each line carries its own recording (_line_keys), so one change keeps the rest.
    clip, words = ("", "") if config.voice_palette else (config.voice_file, config.voice_transcript)
    for source in (getattr(config, "voice_preset", ""), clip):
        if with_voice and source and os.path.exists(source):
            try:
                with open(source, "rb") as vf:
                    voice_digest += hashlib.sha256(vf.read()).hexdigest()
            except OSError as exc:
                logger.debug("Could not hash voice source %s: %s", source, exc)
    payload = json.dumps(
        [
            tts_jobs, voice_digest, words,
            config.tts_provider_name, config.tts_model_name,
            config.tts_instruct, config.tts_timbre, config.language,
            config.temperature, config.top_p, config.top_k,
            config.repetition_penalty, config.speed, config.nfe_step,
            config.seed, config.quantization,
            sorted((str(k), str(v)) for k, v in (getattr(config, "tts_options", None) or {}).items()),
        ] + ([extra] if (extra := _provider_cache_extra(config)) else []),  # only when set: old keys stay valid
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _provider_cache_extra(config: AudiobookConfig) -> str:
    """The engine's run-time choice that changes the audio (see ``BaseTTSProvider.cache_key_extra``)."""
    try:
        from audiobook_factory.tts_providers import provider_class
        return provider_class(config.tts_provider_name).cache_key_extra(config)
    except Exception as exc:  # an unknown engine fails later, with a clearer message
        logger.debug("No cache-key extra for %s: %s", config.tts_provider_name, exc)
        return ""


def _cache_key_stale(
    config: AudiobookConfig, tts_jobs: list[str], stored_key: str, redo_chunks: list[int] | None,
    key: str = "", temp_dir: str = "",
) -> bool:
    """True when the cached chunks no longer match.

    A rebuild whose clip is gone can't hash the voice, so only the voice part is
    trusted: the key without the voice digest (stored next to it) must still match.
    """
    if redo_chunks == [] and _voice_gone(config):
        try:
            with open(os.path.join(temp_dir, _CHUNK_NOVOICE_KEY_FILE), encoding="utf-8") as fh:
                return fh.read().strip() != _chunk_cache_fingerprint(config, tts_jobs, with_voice=False)
        except OSError:
            return True
    return stored_key != (key or _chunk_cache_fingerprint(config, tts_jobs))


def _plan_chapter_chunks(config: AudiobookConfig, chapter: ExtractedChapter) -> tuple[str, list[str] | None, list]:
    """Speech text of a chapter and its TTS chunk plan.

    Returns:
        ``(text, sentences, chunks)``: the prepared chapter text, the
        prepared sentence list (only when the chapter has no text) and the
        planned chunks.
    """
    from audiobook_factory.chunk_planner import plan_chunks

    if getattr(chapter, "narration_chunks", None) is not None:
        return chapter.text, chapter.sentences, chapter.narration_chunks
    if (config.narration_script is not None or config.contextual_pronunciation or config.narration_dictionary
            ) and not is_credit_entry(chapter.title, chapter.num, chapter.text):
        from .narration_book import plan_book

        planned = plan_book([(chapter.num, chapter)], config)
        if chapter.num in planned:
            return chapter.text, chapter.sentences, planned[chapter.num]
    text = _prepare_speech_text(chapter.text or "", config)
    sentences = None
    if not text.strip() and chapter.sentences:
        sentences = [_prepare_speech_text(s, config) for s in chapter.sentences if s and s.strip()]
    chunks = plan_chunks(
        text, sentences, config.max_len,
        pause=float(config.pause),
        para_pause=float(getattr(config, "para_pause", config.pause)),
        pack_sentences=bool(getattr(config, "pack_sentences", True)),
        narration_pacing=getattr(config, "narration_pacing", False),
        narration_cues=getattr(chapter, "narration_cues", None),
        source_text=chapter.text,
        language=config.language,
    )
    return text, sentences, chunks


def _flagged_chunk_indices(entry: Any) -> list[int]:
    """Chunk indices listed in a progress entry's ``flagged_chunks``."""
    if not isinstance(entry, dict):
        return []
    return sorted({
        int(item["chunk"]) for item in (entry.get("flagged_chunks") or [])
        if isinstance(item, dict) and chunk_store.is_index(item.get("chunk", ""))
    })


def _chapters_with_flags(progress_path: str, tasks: list[tuple[int, ExtractedChapter]]) -> list[int]:
    """Numbers of this run's chapters whose progress entry lists flagged chunks."""
    try:
        entries = read_progress_file(progress_path).get("chapters", [])
    except (FileNotFoundError, ValueError):
        return []
    run_nums = {num for num, _ in tasks}
    return sorted(int(e["num"]) for e in entries if e.get("num") in run_nums and _flagged_chunk_indices(e))


def _prepare_speech_text(text: str, config: AudiobookConfig, *, contextual: bool = True) -> str:
    """Applies the user's pronunciation fixes, then written-form → spoken-form rules."""
    if config.pronunciation_map:
        text = _apply_pronunciation(text, config.pronunciation_map)
    if contextual and (config.contextual_pronunciation or config.narration_dictionary):
        from .narration_pronunciation import resolve_pronunciation
        text = resolve_pronunciation(
            text, config.language, config.narration_dictionary,
            extended=config.contextual_pronunciation and config.extended_pronunciation,
        )
    if getattr(config, "normalize_speech_text", True):
        try:
            from audiobook_factory.speech_text import normalize_for_speech
            text = normalize_for_speech(text, config.language)
        except ImportError:
            pass
        except Exception as exc:
            logger.warning("Speech text normalisation failed (%s); using the text as extracted.", exc)
    return text
