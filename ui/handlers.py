"""Event handlers of the Book tab, the engine choice and Resume from JSON."""
from __future__ import annotations

import html
import logging
import os
import queue
import re
import time
from typing import Any, Callable

import gradio as gr  # type: ignore

from audiobook_factory.book_metadata import read_epub_metadata
from audiobook_factory.config import (
    _VALID_ROOM_TONE_MODES, _VALID_VOICE_POLISH_MODES,
    DIRECTED_NARRATION_MODES, NARRATION_MODES, OUTPUT_PRESETS, QUALITY_PRESETS,
)
from audiobook_factory.pipeline import AudiobookConfig, preview_chapters
from audiobook_factory.progress_io import read_progress_file
from audiobook_factory.text_extractor import scan, extract, ScanResult, ExtractedChapter
from ui import book_text, engines, form, results, run_manager, shared

logger = logging.getLogger(__name__)

#
# Each handler returns one value per output component. The output lists are
# declared here as tuples of slot names; build_app() turns a slot name into
# its component, so a handler and its outputs cannot drift apart silently
# (tests/unit/test_app_events.py calls every handler and counts).

_PROVIDER_SLOTS: tuple[str, ...] = (
    "provider_info", "tts_model_name", "language", "tts_timbre", "tts_instruct",
    "clip_group", "voice_transcript", "preset_group", "design_group", "seed", "speed_note",
    "temperature", "top_p", "top_k", "repetition_penalty",
)
_MODEL_SLOTS: tuple[str, ...] = (
    "tts_timbre", "tts_instruct", "clip_group", "voice_transcript", "preset_group", "design_group",
)
_BOOK_SLOTS: tuple[str, ...] = (
    "chapter_panel", "page_panel", "book_note", "scan_status", "selected_chapters",
    "book_title", "author", "scan_state", "total_pages", "cover_image",
    "narrator", "series", "series_index", "year", "description",
    "all_choices", "json_selected", "chapters_cache", "narration_settings",
)
_TITLE_SLOTS: tuple[str, ...] = (
    "existing_progress", "result_md", "result_table", "player_dd", "redo_select",
)
_GEN_SLOTS: tuple[str, ...] = (
    "run_status", "log", "progress", "download_col", "download_files", "run_key",
    "result_md", "result_table", "player_dd", "redo_select", "log_file",
    "progress_upload", "chapters_cache",
)
_RESTORE_SLOTS: tuple[str, ...] = (
    # The first four positions are fixed: the security tests index them.
    "restore_status", "book_title", "book_file", "voice_file",
    "author", *form._BOOK_TAG_KEYS, "output_format", "lufs",
    "tts_provider_name", *_PROVIDER_SLOTS,
    "tts_options", "options_epoch",
    "speed", "pause", "para_pause",
    "max_len", "pack_sentences", "normalize_speech_text",
    "verify_chunks", "verify_max_retries", "verify_asr_model", "verify_max_wer",
    "verify_voice", "verify_min_voice_similarity",
    "batch_size", "gpu_count", "vram_headroom_gb", "max_chapter_retries",
    "parallel_mode", "torch_compile", "quantization",
    "sample_rate", "bitrate_kbps", "channels", "true_peak",
    "export_text", "footnotes", "pdf_cleanup",
    "single_file_mode", "export_lrc", "export_srt", "export_vtt", "book_credits", "retail_check", "review_report",
    "regen_missing", "resume_incomplete_chunks",
    "pronunciation_table", "epub_ocr", "page_ranges",
    "chapter_panel", "selected_chapters", "all_choices", "json_selected",
    "use_narration_script", "narration_file", "narration_settings",
    "narration_pacing", "contextual_pronunciation", "emotional_continuity", "narration_mode", "reading_note",
    "audio_repair", "room_tone", "voice_polish", "extended_pronunciation",
)


def _slots(slots: tuple[str, ...], updates: dict[str, Any]) -> tuple[Any, ...]:
    """One value per slot; slots without an update are left unchanged."""
    unknown = set(updates) - set(slots)
    if unknown:
        raise KeyError(f"Not an output of this handler: {sorted(unknown)}")
    return tuple(updates.get(name, gr.update()) for name in slots)


def _gen_out(**updates: Any) -> tuple[Any, ...]:
    return _slots(_GEN_SLOTS, updates)


# ── Engine / model selection ──────────────────────────────────────────────────

def _speed_note(info: Any) -> str:
    if info is not None and getattr(info, "supports_speed", False):
        return "<small>This engine changes speed itself.</small>"
    return "<small>This engine has no speed control: the audio is time-stretched afterwards (pitch preserved).</small>"


def _provider_updates(
    provider: Any,
    *,
    model: Any = None,
    language: Any = None,
    timbre: Any = None,
    sampling: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Updates for every control that depends on the selected engine."""
    info = engines._provider_info(provider)
    model = engines._resolve_model(info, model)
    voice = engines._voice_ui(provider, model)
    models = list(getattr(info, "models", ()) or ())
    languages = list(getattr(info, "languages", ()) or ())
    voices = list(getattr(info, "preset_voices", ()) or ())
    updates: dict[str, Any] = {
        "provider_info": engines._provider_markdown(provider),
        "tts_model_name": gr.update(choices=models, value=model if model in models else None, visible=bool(models)),
        "language": gr.update(
            choices=languages or list(shared._FALLBACK_LANGUAGES),
            value=engines._pick_language(info, language),
            allow_custom_value=not languages,
        ),
        "tts_timbre": gr.update(choices=voices, value=engines._pick_speaker(info, timbre), visible=voice.show_speaker,
                                  info=engines._speaker_hint(voice)),
        "tts_instruct": gr.update(visible=voice.show_instruct, info=engines._instruct_hint(info)),
        "clip_group": gr.update(visible=voice.show_clip),
        "voice_transcript": gr.update(visible=voice.show_transcript, info=engines._transcript_hint(info)),
        "preset_group": gr.update(visible=voice.show_preset),
        "design_group": gr.update(visible=voice.show_design),
        "seed": gr.update(visible=bool(getattr(info, "supports_seed", True))),
        "speed_note": _speed_note(info),
    }
    updates.update(engines._sampling_values(info, sampling))
    return updates


def on_provider_change(provider: Any, language: Any) -> tuple[Any, ...]:
    """The user picked another engine: re-render everything that depends on it.

    The sampling controls move to the engine's recommended values.
    """
    return _slots(_PROVIDER_SLOTS, _provider_updates(provider, language=language))


_PRESET_CUSTOM: str = "custom"
# Every control a preset may set, in the order on_preset_change returns them.
_PRESET_SLOTS: tuple[str, ...] = ("verify_chunks", "verify_max_retries", "max_chapter_retries")


_OUTPUT_PRESET_SLOTS: tuple[str, ...] = (
    "output_format", "single_file_mode", "bitrate_kbps", "channels", "sample_rate", "lufs", "true_peak",
    "retail_check", "book_credits",
)


def preset_updates(name: Any, presets: dict[str, dict[str, Any]] = QUALITY_PRESETS) -> dict[str, Any]:
    """Control values a preset sets, keyed by control name; empty for
    "custom" or an unknown name, so the controls stay as they are."""
    preset = presets.get(str(name))
    return dict(preset["settings"]) if preset else {}


def on_preset_change(name: Any) -> tuple[Any, ...]:
    """The user picked a preset: move the controls it covers (still editable)."""
    values = preset_updates(name)
    return tuple(gr.update(value=values[k]) if k in values else gr.update() for k in _PRESET_SLOTS)


def on_output_preset_change(name: Any) -> tuple[Any, ...]:
    """The user picked an output preset: set every control any preset covers, so an
    earlier preset leaves nothing behind. "custom" changes nothing."""
    values = preset_updates(name, OUTPUT_PRESETS)
    if values:
        base = AudiobookConfig()
        values = {k: getattr(base, k) for k in _OUTPUT_PRESET_SLOTS} | values
    return tuple(gr.update(value=values[k]) if k in values else gr.update() for k in _OUTPUT_PRESET_SLOTS)


_STYLE_ENGINE_SLOTS: tuple[str, ...] = ("tts_options", "options_epoch", "reading_note")
_STYLE_SLOTS: tuple[str, ...] = (
    "narration_pacing", "contextual_pronunciation", "emotional_continuity",
    "verify_chunks", "review_report", "audio_repair", "voice_polish", *_STYLE_ENGINE_SLOTS,
)


def on_reading_engine(
    mode: Any, provider: Any, model: Any, language: Any, instruct: Any, state: Any, transcript: Any = "",
) -> tuple[Any, ...]:
    """Sets the reading style's delivery option for the engine now selected."""
    if mode not in NARRATION_MODES:
        return gr.update(), gr.update(), ""
    from audiobook_factory.narration_delivery import mode_tts_options

    key = engines._canonical_provider(provider)
    options, note = mode_tts_options({
        "tts_provider_name": key, "tts_model_name": model, "language": language, "tts_instruct": instruct,
        "voice_transcript": transcript, "tts_options": engines._provider_options_for(state, key),
    }, mode in DIRECTED_NARRATION_MODES)
    new_state = {**(state if isinstance(state, dict) else {}), key: options}
    return new_state, time.time(), f"ℹ️ {note}" if note else ""


def on_reading_style(mode: Any, *engine: Any) -> tuple[Any, ...]:
    """The user picked a reading style: move the controls it covers (still editable)."""
    values = preset_updates(mode, NARRATION_MODES)
    controls = tuple(
        gr.update(value=values[k]) if k in values else gr.update() for k in _STYLE_SLOTS[:-len(_STYLE_ENGINE_SLOTS)]
    )
    return controls + on_reading_engine(mode, *engine)


def on_studio_control(mode: Any) -> Any:
    """Studio covers the check, the report, repair and polish; changing one of them leaves that style."""
    return gr.update(value=_PRESET_CUSTOM) if mode == "studio" else gr.update()


def on_model_change(provider: Any, model: Any) -> tuple[Any, ...]:
    """Shows the voice controls the chosen checkpoint uses."""
    info = engines._provider_info(provider)
    voice = engines._voice_ui(provider, model)
    return _slots(_MODEL_SLOTS, {
        "tts_timbre": gr.update(visible=voice.show_speaker, info=engines._speaker_hint(voice)),
        "tts_instruct": gr.update(visible=voice.show_instruct),
        "clip_group": gr.update(visible=voice.show_clip),
        "voice_transcript": gr.update(visible=voice.show_transcript, info=engines._transcript_hint(info)),
        "preset_group": gr.update(visible=voice.show_preset),
        "design_group": gr.update(visible=voice.show_design),
    })


def _cover_extension(data: bytes) -> str:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    return ".jpg"


def on_book_upload(file_obj: Any, json_sel: Any, pdf_cleanup: Any = True) -> tuple[Any, ...]:
    """Scans the uploaded book and fills the chapter checklist.

    ``json_sel`` is the chapter selection restored from a progress JSON, if
    one was uploaded; it is applied once and then forgotten. ``pdf_cleanup``
    is the "Clean PDF text" setting: a PDF is scanned the way it will be
    extracted, so the chapter numbers match.
    """
    path = shared._file_path(file_obj)
    if not path:
        return _slots(_BOOK_SLOTS, {
            "chapter_panel": gr.update(visible=False),
            "page_panel": gr.update(visible=False),
            "book_note": "",
            "scan_status": "*Upload a file to begin.*",
            "selected_chapters": gr.update(choices=[], value=[]),
            "scan_state": None,
            "total_pages": "",
            "all_choices": {"values": [], "default": []},
            "chapters_cache": None,
        })

    try:
        result: ScanResult = scan(path, include_matter=True, pdf_cleanup=pdf_cleanup is not False)
    except Exception as exc:
        logger.exception("Book scan failed")
        return _slots(_BOOK_SLOTS, {
            "chapter_panel": gr.update(visible=False),
            "page_panel": gr.update(visible=False),
            "book_note": "",
            "scan_status": f"❌ Could not read this book: {exc}",
            "selected_chapters": gr.update(choices=[], value=[]),
            "scan_state": None,
            "all_choices": {"values": [], "default": []},
            "chapters_cache": None,
        })

    status_parts = [f"**Type:** `{str(result.file_type).upper()}`"]
    if result.title:
        status_parts.append(f"**Title:** {result.title}")
    if result.author:
        status_parts.append(f"**Author:** {result.author}")
    if result.page_count:
        status_parts.append(f"**Pages:** {result.page_count}")
    warning = getattr(result, "warning", "")
    if warning:
        status_parts.append(f"⚠️ {warning}")

    cover_update: Any = gr.update()
    if result.cover_data:
        try:
            cover_path = shared._temp_file("cover" + _cover_extension(result.cover_data))
            with open(cover_path, "wb") as fh:
                fh.write(result.cover_data)
            cover_update = cover_path
        except OSError as exc:
            logger.debug("Cover extraction failed: %s", exc)

    choices, default = book_text._chapter_choices(list(result.chapters or []))
    values = [value for _, value in choices]
    matter = len(values) - len(default)
    if json_sel:
        selected = book_text._match_saved_selection(values, json_sel) or default
    else:
        selected = default

    note = ""
    if result.has_toc and values:
        status_parts.append(f"✅ **{len(default)} chapters found.**")
        if matter:
            note = (
                f"ℹ️ {matter} front/back-matter item(s) (title page, copyright, “also by”…) are "
                "listed but not ticked. Tick them if you want them read."
            )
    elif values:
        note = "ℹ️ No chapter structure was found — the book is read as one piece."
    else:
        note = "ℹ️ No chapters could be listed — the whole file is read as one piece."

    pages = book_text._supports_page_ranges(result)
    return _slots(_BOOK_SLOTS, {
        "chapter_panel": gr.update(visible=bool(values)),
        "page_panel": gr.update(visible=pages),
        "book_note": note,
        "scan_status": "\n\n".join(status_parts),
        "selected_chapters": gr.update(choices=choices, value=selected),
        "book_title": result.title or gr.update(),
        "author": result.author or gr.update(),
        # Tags of the previous book must not carry over (narrator is the user's
        # own choice), nor its reviewed rows and pronunciations. After a
        # progress-JSON restore (json_sel is a list) they are kept.
        **({} if json_sel is not None else {**dict.fromkeys(form._PER_BOOK_TAG_KEYS, ""), "narration_settings": {}}),
        **read_epub_metadata(path),
        "scan_state": result,
        "total_pages": f"**Total pages:** {result.page_count}" if pages and result.page_count else "",
        "cover_image": cover_update,
        "all_choices": {"values": values, "default": default},
        "json_selected": None,
        "chapters_cache": None,
    })


def on_pdf_cleanup_change(file_obj: Any, json_sel: Any, pdf_cleanup: Any, scan_res: Any) -> tuple[Any, ...]:
    """Re-scans a loaded PDF when "Clean PDF text" changes; other books are left alone.

    Only the chapter list is replaced: title, author and tags the user edited stay.
    """
    if getattr(scan_res, "file_type", "") != "pdf":
        return _slots(_BOOK_SLOTS, {})
    full = dict(zip(_BOOK_SLOTS, on_book_upload(file_obj, json_sel, pdf_cleanup)))
    keep = ("chapter_panel", "book_note", "scan_status", "selected_chapters", "scan_state",
            "all_choices", "json_selected", "chapters_cache")
    return _slots(_BOOK_SLOTS, {name: full[name] for name in keep if name in full})


def select_default_chapters(all_choices: Any) -> Any:
    """Ticks every real chapter (front/back matter stays unticked)."""
    return gr.update(value=list((all_choices or {}).get("default") or []))


def deselect_all_chapters() -> Any:
    """Unticks every chapter (Generate then asks for at least one)."""
    return gr.update(value=[])


def on_preview(
    file_obj: Any, scan_res: Any, page_ranges_str: Any, epub_ocr: Any,
    chapters_cache: Any, all_choices: Any, selected: Any, language: Any,
    provider: Any = None, gpu_count: Any = 0, speed: Any = 1.0,
) -> tuple[Any, Any, Any]:
    """Lists the selected chapters with their size, without generating audio,
    and a rough run-time estimate for the chosen engine and GPU count."""
    path = shared._file_path(file_obj)
    if not path:
        return "⚠️ Please upload a book file first.", gr.update(visible=False), gr.update()
    selection, page_ranges, problem = book_text._selection_inputs(scan_res, page_ranges_str, all_choices, selected)
    if problem:
        return problem, gr.update(visible=False), gr.update()
    try:
        chapters, cache, _reused = book_text._extract_chapters(
            path, selection, page_ranges, epub_ocr, chapters_cache, language=language,
        )
    except Exception as exc:
        return book_text._extraction_message(exc), gr.update(visible=False), gr.update()
    if not chapters:
        return "⚠️ No chapters found.", gr.update(visible=False), gr.update()
    rows = preview_chapters(chapters, queue.Queue())
    nums = run_manager._chapter_numbers(chapters)
    data = [[num, r["title"], r["chars"], r["words"], r["sentences"]] for num, r in zip(nums, rows)]
    total_words = sum(r["words"] for r in rows)
    return (
        f"🔍 {len(rows)} chapter(s), {total_words:,} words.{book_text._estimate_note(chapters, provider, gpu_count, speed)}",
        gr.update(value=data, visible=True),
        cache if cache is not None else gr.update(),
    )


def _first_paragraph(chapter: ExtractedChapter, limit: int = 420) -> str:
    """The first paragraph of a chapter that is prose, not a heading."""
    title = book_text._norm_title(chapter.title)
    for block in re.split(r"\n\s*\n", chapter.text or ""):
        paragraph = " ".join(block.split())
        if len(paragraph.split()) < 8 or book_text._norm_title(paragraph) == title:
            continue
        if len(paragraph) > limit:
            cut = max(paragraph.rfind(mark, 0, limit) for mark in (". ", "! ", "? ", "。", "” "))
            paragraph = paragraph[: cut + 1] if cut > limit // 3 else paragraph[:limit]
        return paragraph.strip()
    return " ".join((chapter.sentences or [])[:3]).strip()


def on_use_book_paragraph(
    file_obj: Any, scan_res: Any, page_ranges_str: Any, epub_ocr: Any,
    chapters_cache: Any, all_choices: Any, selected: Any, language: Any,
) -> tuple[Any, str]:
    """Puts the first real paragraph of the first selected chapter into the test box."""
    path = shared._file_path(file_obj)
    if not path:
        return gr.update(), "⚠️ Upload a book on the Book tab first."
    selection, page_ranges, problem = book_text._selection_inputs(scan_res, page_ranges_str, all_choices, selected)
    if problem:
        return gr.update(), problem
    try:
        key = book_text._extraction_key(path, selection, page_ranges, epub_ocr, language)
        if isinstance(chapters_cache, dict) and chapters_cache.get("key") == key and chapters_cache.get("chapters"):
            chapters = chapters_cache["chapters"]
        else:
            # Only the first chapter is needed, so only that one is converted.
            first = selection[:1] if selection else None
            first_range = page_ranges[:1] if page_ranges else None
            chapters, _ = extract(path, selections=first, enable_ocr=bool(epub_ocr),
                                  page_ranges=first_range, log_fn=lambda _msg: None,
                                  language=book_text._language_tag(language))
    except Exception as exc:
        return gr.update(), book_text._extraction_message(exc)
    for chapter in chapters or []:
        paragraph = _first_paragraph(chapter)
        if paragraph:
            return paragraph, f"📖 Test text taken from “{chapter.title}”."
    return gr.update(), "⚠️ No paragraph found in the selected chapter."


# ── Restore from a progress JSON ──────────────────────────────────────────────

def _restore_failure(message: str) -> list[Any]:
    return list(_slots(_RESTORE_SLOTS, {"restore_status": message}))


def on_progress_upload_handler(file_obj: Any) -> list[Any]:
    """Restores every control from an uploaded ``generation_progress.json``.

    Never puts a server path into a file component and never echoes one
    (BUG-R2-C1-A2-H2 / H3). Unknown keys are ignored, missing ones leave the
    control at its default, and a value that is not one of a dropdown's
    choices is replaced by the default — an out-of-list value would block
    every later submit.
    """
    path = shared._file_path(file_obj)
    if not path:
        return _restore_failure("")
    if not os.path.exists(path):
        return _restore_failure("❌ Uploaded progress file not found on disk.")
    try:
        data = read_progress_file(path)
    except (FileNotFoundError, ValueError) as exc:
        gr.Warning(str(exc))
        return _restore_failure(f"❌ **Failed to parse progress file**: {exc}")
    except Exception as exc:
        return _restore_failure(f"❌ **Failed to parse progress file**: {exc}")

    try:
        if not isinstance(data, dict):
            raise ValueError("the file does not contain a JSON object")
        settings = data.get("settings") if isinstance(data.get("settings"), dict) else {}
        ui_extra = data.get("ui") if isinstance(data.get("ui"), dict) else {}
        entries = results._chapter_entries(data)
        base = AudiobookConfig()

        def saved(key: str) -> Any:
            value = settings.get(key)
            return getattr(base, key) if value is None else value

        notes: list[str] = []
        title = str(data.get("book_title") or settings.get("book_title") or "")
        narration = {key: saved(key) for key in form._RESTORED_NARRATION_FIELDS}
        rows = narration["narration_script"]
        if rows is not None and (not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows)):
            raise ValueError("Saved narration script must contain JSON objects.")

        # ── Engine and everything that depends on it ─────────────────────────
        provider = engines._canonical_provider(saved("tts_provider_name"))
        if provider not in engines._provider_keys():
            notes.append(f"The saved engine `{html.escape(str(saved('tts_provider_name')))}` is not available here; using the default.")
            provider = engines._default_provider()
        info = engines._provider_info(provider)
        model = engines._resolve_model(info, settings.get("tts_model_name"))
        voice = engines._voice_ui(provider, model)
        updates = _provider_updates(
            provider, model=model, language=saved("language"),
            timbre=settings.get("tts_timbre"), sampling=settings,
        )
        updates["tts_provider_name"] = gr.update(value=provider)
        updates["tts_instruct"] = gr.update(
            value=str(saved("tts_instruct") or ""), visible=voice.show_instruct, info=engines._instruct_hint(info),
        )
        updates["voice_transcript"] = gr.update(
            value=str(saved("voice_transcript") or ""), visible=voice.show_transcript, info=engines._transcript_hint(info),
        )
        updates["seed"] = gr.update(
            value=shared._num(saved("seed"), base.seed, int), visible=bool(getattr(info, "supports_seed", True)),
        )

        options = dict(settings.get("tts_options")) if isinstance(settings.get("tts_options"), dict) else {}
        declared = {o.key for o in getattr(info, "options", ())}
        if "nfe_step" in declared and "nfe_step" not in options and settings.get("nfe_step") not in (None, base.nfe_step):
            options["nfe_step"] = settings["nfe_step"]   # older files kept it as a top-level setting
        updates["tts_options"] = {provider: {k: v for k, v in options.items() if k in declared}}
        updates["options_epoch"] = time.time()

        # ── Plain settings ───────────────────────────────────────────────────
        def number(key: str, cast: Callable[[Any], Any] = float) -> Any:
            return gr.update(value=shared._clamp(key, saved(key), getattr(base, key), cast))

        def flag(key: str) -> Any:
            return gr.update(value=bool(saved(key)))

        updates.update({
            "author": gr.update(value=str(saved("author") or "")),
            **{key: gr.update(value=str(saved(key) or "")) for key in form._BOOK_TAG_KEYS},
            "output_format": gr.update(value=shared._one_of(saved("output_format"), shared._OUTPUT_FORMATS, base.output_format)),
            "lufs": number("lufs", int),
            "speed": number("speed"),
            "pause": number("pause"),
            "para_pause": number("para_pause"),
            "max_len": number("max_len", int),
            "pack_sentences": flag("pack_sentences"),
            "normalize_speech_text": flag("normalize_speech_text"),
            "verify_chunks": gr.update(value=shared._one_of(saved("verify_chunks"), shared._VERIFY_CHOICES, base.verify_chunks)),
            "verify_max_retries": number("verify_max_retries", int),
            "verify_asr_model": gr.update(value=str(saved("verify_asr_model") or base.verify_asr_model)),
            "verify_max_wer": number("verify_max_wer"),
            "verify_voice": flag("verify_voice"),
            "verify_min_voice_similarity": number("verify_min_voice_similarity"),
            "batch_size": number("batch_size", int),
            "gpu_count": number("gpu_count", int),
            "vram_headroom_gb": number("vram_headroom_gb"),
            "max_chapter_retries": number("max_chapter_retries", int),
            "parallel_mode": gr.update(value=shared._one_of(saved("parallel_mode"), shared._PARALLEL_MODES, base.parallel_mode)),
            "torch_compile": flag("torch_compile"),
            "quantization": gr.update(value=shared._one_of(saved("quantization"), shared._QUANTIZATIONS, base.quantization)),
            "sample_rate": gr.update(value=shared._one_of(saved("sample_rate"), shared._SAMPLE_RATES, base.sample_rate)),
            "bitrate_kbps": gr.update(value=shared._one_of(saved("bitrate_kbps"), shared._BITRATES, base.bitrate_kbps)),
            "channels": gr.update(value=shared._one_of(saved("channels"), shared._CHANNELS, base.channels)),
            "true_peak": number("true_peak"),
            # "Force re-process" is a one-off instruction and is not restored.
            "export_text": flag("export_text"),
            "footnotes": gr.update(value=shared._one_of(saved("footnotes"), shared._FOOTNOTE_MODES, base.footnotes)),
            "pdf_cleanup": gr.update(value=base.pdf_cleanup if saved("pdf_cleanup") is None else bool(saved("pdf_cleanup"))),
            "single_file_mode": flag("single_file_mode"),
            "export_lrc": flag("export_lrc"),
            "export_srt": flag("export_srt"),
            "export_vtt": flag("export_vtt"),
            "book_credits": flag("book_credits"),
            "retail_check": flag("retail_check"),
            "review_report": flag("review_report"),
            "regen_missing": flag("regen_missing"),
            "resume_incomplete_chunks": flag("resume_incomplete_chunks"),
            "pronunciation_table": gr.update(value=form._pronunciation_rows(settings.get("pronunciation_map"))),
            "use_narration_script": gr.update(value=rows is not None),
            "narration_file": gr.update(value=None),
            "narration_settings": narration,
            **{key: flag(key) for key in ("narration_pacing", "contextual_pronunciation", "emotional_continuity")},
            "extended_pronunciation": flag("extended_pronunciation"),
            "narration_mode": gr.update(value=_PRESET_CUSTOM),   # the file stores settings, not a style
            "audio_repair": flag("audio_repair"),
            "room_tone": gr.update(value=shared._one_of(saved("room_tone"), _VALID_ROOM_TONE_MODES, base.room_tone)),
            "voice_polish": gr.update(
                value=shared._one_of(saved("voice_polish"), _VALID_VOICE_POLISH_MODES, base.voice_polish)),
            "reading_note": "",
            "epub_ocr": gr.update(value=bool(ui_extra.get("epub_ocr", settings.get("epub_ocr", False)))),
            "page_ranges": gr.update(value=str(ui_extra.get("page_ranges") or "")),
        })

        # ── Chapters cached in the file ──────────────────────────────────────
        values = [
            book_text._chapter_value(e.get("num", i), str(e.get("title", "")), len(str(e.get("text") or "").split()))
            for i, e in enumerate(entries, 1)
        ]
        saved_selection = [str(s) for s in settings.get("selected_chapters") or [] if isinstance(s, str)]
        selected = (book_text._match_saved_selection(values, saved_selection) if saved_selection else []) or values
        updates["chapter_panel"] = gr.update(visible=bool(values)) if values else gr.update()
        updates["selected_chapters"] = gr.update(choices=[(v, v) for v in values], value=selected) if values else gr.update()
        updates["all_choices"] = {"values": values, "default": values} if values else gr.update()
        updates["json_selected"] = saved_selection

        completed = sum(1 for e in entries if results._is_completed(e))
        need = ["your book file (Book tab)"]
        if voice.show_clip:
            need.append("the narrator voice clip or a voice preset (Voice Studio)")
        if settings.get("voice_palette"):
            need.append("the voice styles (Voice Studio)")
        message = (
            "### ✅ Progress File Loaded Successfully!\n"
            f"- **Book:** {title}\n"
            f"- **Total Chapters:** {len(entries)}\n"
            f"- **Completed:** {completed}\n\n"
            "All settings were restored. Files are never restored from a JSON: upload "
            + " and ".join(need) + " again."
        )
        if rows is not None:
            message += f"\n\nRestored {len(rows)} reviewed narration rows."
        if notes:
            message += "\n\n" + "\n".join(f"- ⚠️ {n}" for n in notes)
        updates["restore_status"] = message
        updates["book_title"] = gr.update(value=title) if title else gr.update()
        # book_file / voice_file: never preset server paths (BUG-R2-C1-A2-H2/H3).
        return list(_slots(_RESTORE_SLOTS, updates))
    except Exception as exc:
        logger.exception("Restoring the progress file failed")
        return _restore_failure(f"❌ Failed to parse progress file: {exc}")
