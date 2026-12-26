"""From the values on the page to an AudiobookConfig."""
from __future__ import annotations

import dataclasses
import logging
import os
from typing import Any


from audiobook_factory.config import _VALID_ROOM_TONE_MODES, _VALID_VOICE_POLISH_MODES, validate
from audiobook_factory.pipeline import AudiobookConfig
from audiobook_factory.utils import is_inside as _is_inside
from audiobook_factory import voice_palette
from ui import engines, sessions, shared

logger = logging.getLogger(__name__)


def _read_pronunciation_file(file_obj: Any) -> dict[str, str]:
    """Reads ``search == replace`` lines; ``#`` starts a comment."""
    path = shared._file_path(file_obj)
    fixes: dict[str, str] = {}
    if not path:
        return fixes
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#") or "==" not in line:
                    continue
                search, repl = line.split("==", 1)
                if search.strip():
                    fixes[search.strip()] = repl.strip()
    except OSError as exc:
        logger.warning("Could not read the pronunciation file: %s", exc)
    return fixes


def _table_rows(table: Any) -> list[list[Any]]:
    """Rows of a ``gr.Dataframe`` value (list of lists, DataFrame or dict)."""
    if table is None:
        return []
    if isinstance(table, dict):
        table = table.get("data") or []
    if hasattr(table, "values") and hasattr(table, "columns"):
        table = table.values.tolist()
    return [list(row) for row in table if isinstance(row, (list, tuple))]


def _merge_pronunciation(file_obj: Any, table: Any) -> dict[str, str]:
    """Pronunciation map from the uploaded file plus the inline editor.

    A pattern present in both takes the editor's replacement.
    """
    fixes = _read_pronunciation_file(file_obj)
    for row in _table_rows(table):
        if not row:
            continue
        pattern = "" if row[0] is None else str(row[0]).strip()
        replacement = "" if len(row) < 2 or row[1] is None else str(row[1]).strip()
        if pattern and pattern.lower() != "nan":
            fixes[pattern] = "" if replacement.lower() == "nan" else replacement
    return fixes


def _pronunciation_rows(fixes: Any) -> list[list[str]]:
    """Editor rows for a saved pronunciation map (always at least one row)."""
    rows = [[str(k), str(v)] for k, v in fixes.items()] if isinstance(fixes, dict) else []
    return rows or [["", ""]]


# Order of the settings every config-building handler receives. build_app()
# maps each key to its component and fails at start-up if one is missing.
_BOOK_TAG_KEYS: tuple[str, ...] = (
    "narrator", "series", "series_index", "year", "description", "abs_library_dir",
)
_PER_BOOK_TAG_KEYS: tuple[str, ...] = ("series", "series_index", "year", "description")
_RESTORED_NARRATION_FIELDS: tuple[str, ...] = (
    "narration_script", "narration_dictionary", "series_dictionary",
)
_UI_KEYS: tuple[str, ...] = (
    # Book
    "book_title", "author", "language", "cover_image", "output_format", "lufs",
    "selected_chapters", *_BOOK_TAG_KEYS,
    # Voice
    "tts_provider_name", "tts_model_name", "tts_timbre", "tts_instruct",
    "voice_file", "voice_transcript", "voice_preset", "voice_palette", "tts_options",
    "temperature", "top_p", "top_k", "repetition_penalty", "seed",
    "speed", "pause", "para_pause",
    # Narration and pipeline
    "max_len", "pack_sentences", "normalize_speech_text",
    "verify_chunks", "verify_max_retries", "verify_asr_model", "verify_max_wer",
    "verify_voice", "verify_min_voice_similarity",
    "batch_size", "gpu_count", "vram_headroom_gb", "max_chapter_retries",
    "parallel_mode", "torch_compile", "quantization",
    "sample_rate", "bitrate_kbps", "channels", "true_peak",
    "force_reprocess", "export_text", "footnotes", "pdf_cleanup",
    # Output
    "single_file_mode", "export_lrc", "export_srt", "export_vtt", "book_credits", "retail_check", "review_report",
    "regen_missing", "resume_incomplete_chunks",
    "pronunciation_file", "pronunciation_table",
    "use_narration_script", "narration_file", "narration_settings",
    "narration_pacing", "contextual_pronunciation", "emotional_continuity",
    "audio_repair", "room_tone", "voice_polish", "extended_pronunciation",
)

# AudiobookConfig fields that deliberately have no control. Every other field
# must be produced by _build_config (tests/unit/test_app_config.py checks it).
_CONFIG_FIELDS_NOT_IN_UI: frozenset[str] = frozenset({
    "config_version",        # schema constant
    "book_path",             # the uploaded file, passed in by the handler
    "output_dir",            # derived from the book title
    "redo_chapters",         # set by "Redo selected chapters"
    "redo_flagged",          # set by "Redo flagged chunks"
    "redo_chunks",           # set by the chunk editor
    "redo_takes",            # set by the chunk editor
    "device",                # the GPU pool picks devices
    "preview_mode",          # "Preview Chapters" has its own handler
    "retry_failed_at_end",   # always on
    "nfe_step",              # an engine option (tts_options) now
    "speak_together",        # previews of passages set it
    "book_first_chapter",    # from the book scan (_with_book_span)
    "book_last_chapter",
})


def _with_book_span(cfg: AudiobookConfig, scan_res: Any, page_ranges: Any) -> AudiobookConfig:
    """*cfg* with the first and last chapter number of the scanned book.

    Credits then go only round the whole book, not round a chapter selection.
    Page-range runs number their own parts, so they count as the whole book.
    """
    from audiobook_factory.credits import chapter_span

    scanned = [] if page_ranges else list(getattr(scan_res, "chapters", None) or [])
    first, last = chapter_span(scanned)
    return dataclasses.replace(cfg, book_first_chapter=first, book_last_chapter=last)


def _ui_values(values: tuple[Any, ...] | list[Any]) -> dict[str, Any]:
    """Names the positional settings a handler received."""
    if len(values) != len(_UI_KEYS):
        raise ValueError(f"Expected {len(_UI_KEYS)} settings, got {len(values)}.")
    return dict(zip(_UI_KEYS, values))


def _reviewed_script(ui: dict[str, Any]) -> list[dict] | None:
    """Use the uploaded JSONL in preference to rows restored from progress."""
    if not ui.get("use_narration_script"):
        return None
    path = shared._file_path(ui.get("narration_file"))
    if path:
        from audiobook_factory.narration_book import read_book_script

        try:
            return read_book_script(path)
        except OSError as exc:
            raise ValueError("The reviewed narration file is unavailable. Upload it again.") from exc
        except ValueError as exc:
            raise ValueError(f"Invalid narration JSONL: {exc}") from exc
    rows = (ui.get("narration_settings") or {}).get("narration_script")
    if rows is None:
        raise ValueError("Upload a reviewed narration JSONL file or disable reviewed narration.")
    return rows


def _build_config(
    ui: dict[str, Any],
    *,
    book_path: str = "",
    output_dir: str | None = None,
    redo_chapters: list[int] | None = None,
    redo_flagged: bool = False,
) -> AudiobookConfig:
    """Builds the ``AudiobookConfig`` for the current UI values.

    Used by Test Voice, Generate, Redo, Export Config and the pronunciation
    audition, so a setting can never be collected in one place and dropped
    in another. Missing keys fall back to the dataclass defaults.

    Parameters
    ----------
    ui : dict[str, Any]
        Component values keyed by ``_UI_KEYS``.
    book_path : str
        Path of the uploaded book file.
    output_dir : str | None
        Output folder; defaults to ``audiobook_output/<book title>``.
    redo_chapters : list[int] | None
        Chapter numbers to regenerate even if completed.
    redo_flagged : bool
        Re-synthesize only the chunks that failed verification.
    """
    base = AudiobookConfig()

    def get(key: str) -> Any:
        value = ui.get(key)
        return getattr(base, key) if value is None and hasattr(base, key) else value

    provider = engines._canonical_provider(ui.get("tts_provider_name") or base.tts_provider_name)
    info = engines._provider_info(provider)
    model = engines._resolve_model(info, ui.get("tts_model_name")) or base.tts_model_name
    voice = engines._voice_ui(provider, model)

    # A hidden control keeps its last value; only what the chosen engine and
    # checkpoint actually use goes into the config.
    voice_preset = shared._file_path(ui.get("voice_preset")) if voice.show_preset else ""
    voice_file = shared._file_path(ui.get("voice_file")) if voice.show_clip else ""
    uploads = [shared._file_path(f) for f in ui.get("voice_palette") or []] if voice.show_clip else []
    transcript = str(ui.get("voice_transcript") or "").strip() if voice.show_transcript else ""
    timbre = str(ui.get("tts_timbre") or "").strip() if voice.show_speaker else ""
    instruct = str(ui.get("tts_instruct") or "").strip() if voice.show_instruct else ""
    if info is None:
        voice_file = shared._file_path(ui.get("voice_file"))
        transcript = str(ui.get("voice_transcript") or "").strip()

    tts_options = engines._clean_tts_options(provider, engines._provider_options_for(ui.get("tts_options"), provider))
    cover_image = shared._file_path(ui.get("cover_image"))
    book_title = str(ui.get("book_title") or "").strip() or base.book_title
    verify = shared._one_of(ui.get("verify_chunks"), shared._VERIFY_CHOICES, base.verify_chunks)
    narration = ui.get("narration_settings") or {}

    cfg = AudiobookConfig(
        book_title=book_title,
        author=str(ui.get("author") or "").strip() or base.author,
        **{key: str(ui.get(key) or "").strip() for key in _BOOK_TAG_KEYS},
        language=str(ui.get("language") or "").strip() or base.language,
        # The backend rejects a path that does not exist; "no cover" is None.
        cover_image=cover_image if os.path.isfile(cover_image) else None,
        book_path=book_path or "",
        output_dir=output_dir or shared._book_output_dir(book_title),
        output_format=shared._one_of(ui.get("output_format"), shared._OUTPUT_FORMATS, base.output_format),
        voice_file=voice_file,
        voice_transcript=transcript,
        tts_provider_name=provider,
        temperature=shared._num(ui.get("temperature"), base.temperature),
        top_p=shared._num(ui.get("top_p"), base.top_p),
        max_len=shared._num(ui.get("max_len"), base.max_len, int),
        pause=shared._num(ui.get("pause"), base.pause),
        para_pause=shared._num(ui.get("para_pause"), base.para_pause),
        lufs=shared._num(ui.get("lufs"), base.lufs, int),
        true_peak=shared._num(ui.get("true_peak"), base.true_peak),
        bitrate_kbps=shared._num(ui.get("bitrate_kbps"), base.bitrate_kbps, int),
        channels=shared._num(ui.get("channels"), base.channels, int),
        parallel_mode=shared._one_of(ui.get("parallel_mode"), shared._PARALLEL_MODES, base.parallel_mode),
        gpu_count=max(0, shared._num(ui.get("gpu_count"), base.gpu_count, int)),
        vram_headroom_gb=max(0.0, shared._num(ui.get("vram_headroom_gb"), base.vram_headroom_gb)),
        tts_model_name=model,
        tts_instruct=instruct,
        tts_timbre=timbre,
        voice_preset=voice_preset,
        voice_palette=voice_palette.from_uploads(uploads, shared._ui_temp_dir()),
        tts_options=tts_options,
        export_text=bool(get("export_text")),
        export_lrc=bool(get("export_lrc")),
        export_srt=bool(get("export_srt")),
        export_vtt=bool(get("export_vtt")),
        book_credits=bool(get("book_credits")),
        retail_check=bool(get("retail_check")),
        review_report=bool(get("review_report")),
        single_file_mode=bool(get("single_file_mode")),
        max_chapter_retries=max(0, shared._num(ui.get("max_chapter_retries"), base.max_chapter_retries, int)),
        force_reprocess=bool(get("force_reprocess")),
        footnotes=shared._one_of(ui.get("footnotes"), shared._FOOTNOTE_MODES, base.footnotes),
        pdf_cleanup=base.pdf_cleanup if ui.get("pdf_cleanup") is None else bool(ui["pdf_cleanup"]),
        resume_incomplete_chunks=bool(get("resume_incomplete_chunks")),
        regen_missing=bool(get("regen_missing")),
        sample_rate=shared._num(ui.get("sample_rate"), base.sample_rate, int),
        repetition_penalty=shared._num(ui.get("repetition_penalty"), base.repetition_penalty),
        top_k=shared._num(ui.get("top_k"), base.top_k, int),
        speed=shared._num(ui.get("speed"), base.speed),
        nfe_step=shared._num(tts_options.get("nfe_step"), base.nfe_step, int),
        seed=shared._num(ui.get("seed"), base.seed, int),
        torch_compile=bool(get("torch_compile")),
        quantization=shared._one_of(ui.get("quantization"), shared._QUANTIZATIONS, base.quantization),
        selected_chapters=list(ui.get("selected_chapters") or []),
        redo_chapters=[int(n) for n in (redo_chapters or [])],
        redo_flagged=bool(redo_flagged),
        batch_size=max(0, shared._num(ui.get("batch_size"), base.batch_size, int)),
        pack_sentences=bool(get("pack_sentences")),
        normalize_speech_text=bool(get("normalize_speech_text")),
        verify_chunks=verify,
        verify_max_retries=max(0, shared._num(ui.get("verify_max_retries"), base.verify_max_retries, int)),
        verify_asr_model=str(ui.get("verify_asr_model") or "").strip() or base.verify_asr_model,
        verify_max_wer=shared._num(ui.get("verify_max_wer"), base.verify_max_wer),
        verify_voice=bool(get("verify_voice")),
        verify_min_voice_similarity=shared._num(ui.get("verify_min_voice_similarity"), base.verify_min_voice_similarity),
        pronunciation_map=_merge_pronunciation(ui.get("pronunciation_file"), ui.get("pronunciation_table")),
        narration_script=_reviewed_script(ui),
        narration_pacing=bool(get("narration_pacing")),
        contextual_pronunciation=bool(get("contextual_pronunciation")),
        emotional_continuity=bool(get("emotional_continuity")),
        extended_pronunciation=bool(get("extended_pronunciation")),
        series_dictionary=bool(narration.get("series_dictionary", base.series_dictionary)),
        audio_repair=bool(get("audio_repair")),
        room_tone=shared._one_of(ui.get("room_tone"), _VALID_ROOM_TONE_MODES, base.room_tone),
        voice_polish=shared._one_of(ui.get("voice_polish"), _VALID_VOICE_POLISH_MODES, base.voice_polish),
        narration_dictionary=narration.get("narration_dictionary", base.narration_dictionary),
    )
    validate(cfg)   # the same checks as the CLI and the API; the controls keep values in range
    return _contain_library_dir(cfg)


def _contain_library_dir(cfg: AudiobookConfig) -> AudiobookConfig:
    """In multi-user mode the Audiobookshelf folder must lie inside the output folder (as in the API)."""
    library = (cfg.abs_library_dir or "").strip()
    if not library or not sessions._multi_user_enabled():
        return cfg
    library = os.path.realpath(os.path.expanduser(library) if os.path.isabs(os.path.expanduser(library))
                               else os.path.join(shared._OUTPUT_DIR, library))
    if _is_inside(library, shared._OUTPUT_DIR):
        return dataclasses.replace(cfg, abs_library_dir=library)
    logger.warning("Audiobookshelf folder outside the output folder ignored in multi-user mode.")
    return dataclasses.replace(cfg, abs_library_dir="")


def _voice_problem(cfg: AudiobookConfig) -> str | None:
    """Why this config cannot speak yet, or None when it can.

    The single voice check behind Test Voice, Generate, Redo and the
    pronunciation audition. Driven by ``ProviderInfo``, not by engine names.
    """
    problem = engines._engine_problem(cfg.tts_provider_name)
    if problem:
        return problem
    info = engines._provider_info(cfg.tts_provider_name)
    voice = engines._voice_ui(cfg.tts_provider_name, cfg.tts_model_name)
    if cfg.voice_palette:  # it replaces the clip, and its check covers files and transcripts
        try:
            voice_palette.check(cfg)
        except ValueError as exc:
            return f"⚠️ {exc}"
        return None
    if cfg.voice_preset:
        if not os.path.isfile(cfg.voice_preset):
            return "⚠️ The voice preset file is no longer available. Upload it again in Voice Studio."
        return None
    if voice.clip_required and not cfg.voice_file:
        return (
            f"⚠️ {info.display_name} needs a narrator voice. Upload a reference clip in Voice Studio"
            + (" or load a voice preset." if voice.show_preset else ".")
        )
    if cfg.voice_file and not os.path.isfile(cfg.voice_file):
        return "⚠️ The narrator voice clip is no longer available. Upload it again in Voice Studio."
    if voice.mode == "speaker" and not cfg.tts_timbre:
        return "⚠️ Choose a preset speaker in Voice Studio."
    if voice.mode == "design" and not cfg.tts_instruct:
        return "⚠️ Describe the narrator's voice in the voice instruction box in Voice Studio."
    if (
        info.transcript == "required"
        and cfg.voice_file
        and not cfg.voice_transcript
        and not cfg.tts_options.get("allow_missing_transcript")
    ):
        return (
            f"⚠️ {info.display_name} needs the transcript of the reference clip. "
            "Type the exact words spoken in it into the transcript box in Voice Studio."
        )
    return None
