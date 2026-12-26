"""Builds the page and wires its events."""
from __future__ import annotations

import html
import inspect
import logging
from types import SimpleNamespace
from typing import Any, Callable

import gradio as gr  # type: ignore

from audiobook_factory import SOURCE_URL, ui_queue
from audiobook_factory.pipeline import AudiobookConfig
from audiobook_factory.voice_preprocessor import PreprocessConfig
import ui_chunk_editor
import ui_sampler
from ui import api_client, book_text, engines, form, generate, handlers, preview, run_manager, sessions, shared, tabs, voice_clip

logger = logging.getLogger(__name__)

_CSS: str = """
.header-banner { text-align:center; padding: 20px 0 10px; }
.header-banner h1 { font-size: 2.4rem; font-weight: 800; letter-spacing: -1px; }
.header-banner p  { color: #6b7280; font-size: 1rem; }
.warn-box { background: rgba(234,179,8,0.12); border-radius:8px;
            border:1px solid #ca8a04; padding:12px; font-size:0.9rem; }
"""


def _theme() -> Any:
    return gr.themes.Soft(
        primary_hue="indigo",
        secondary_hue="purple",
        neutral_hue="slate",
        font=[gr.themes.GoogleFont("Inter"), "sans-serif"],
    )


def _style_kwargs(target: Callable[..., Any]) -> dict[str, Any]:
    """``theme`` / ``css`` arguments for whichever of Blocks() and launch() takes them.

    Gradio 5 takes them in ``Blocks()``, Gradio 6 in ``launch()``.
    """
    try:
        params = inspect.signature(target).parameters
    except (TypeError, ValueError):
        return {}
    return {"theme": _theme(), "css": _CSS} if "theme" in params and "css" in params else {}


def _gpu_badge() -> str:
    try:
        from audiobook_factory.gpu_pool import GPUDetector
        devices = GPUDetector.detect_devices()
    except Exception as exc:
        logger.debug("GPU detection failed: %s", exc)
        return "GPU: unknown"
    if devices == ["cpu"]:
        return "GPU: none — CPU (slow)"
    if len(devices) == 1:
        return f"GPU: {devices[0]}"
    return f"GPU: {' + '.join(devices)} ({len(devices)}× parallel)"


def _banner() -> None:
    """Title and licence."""
    gr.HTML(f"""
    <div class="header-banner">
      <h1>📖 AudiobookMaker</h1>
      <p>Turn a book into an audiobook read by one narrator voice.</p>
      <span style="background: rgba(128,128,128,0.18); padding: 4px 12px; border-radius: 12px; font-size: 0.9em; font-weight: bold; display: inline-block; margin-top: 6px;">{html.escape(_gpu_badge())}</span>
      <p style="font-size: 0.8em; opacity: 0.75; margin-top: 8px;">Free software under AGPL-3.0-or-later ·
        <a href="{html.escape(SOURCE_URL)}" target="_blank" rel="noopener">source code</a></p>
    </div>
    """)


def _session_state(C: dict[str, Any], w: SimpleNamespace) -> None:
    """Values the page remembers between events."""
    C["scan_state"] = gr.State(None)                                # ScanResult
    C["chapters_cache"] = gr.State(None)                            # last extraction of this session
    C["run_key"] = gr.State(None)                                   # run shown by this page
    C["all_choices"] = gr.State({"values": [], "default": []})      # chapter checklist values
    C["json_selected"] = gr.State(None)                             # selection restored from JSON
    C["tts_options"] = gr.State({})                                 # {engine: {option: value}}
    C["options_epoch"] = gr.State(0.0)                              # bumped to re-render engine options
    w.preproc_state = gr.State(None)                                  # processed voice bytes
    w.design_state = gr.State(None)                                   # last designed voice
    if hasattr(gr, "BrowserState"):
        w.client_token = gr.BrowserState("", storage_key="abm_client_token", secret=sessions._browser_state_secret())
    else:
        w.client_token = gr.State("")


def _resume_panel(C: dict[str, Any]) -> None:
    """Restore a book from its progress file. Sits above the tabs."""
    with gr.Accordion("🔄 Resume from Progress JSON", open=False):
        gr.HTML(
            '<div class="warn-box">💡 <strong>Start here if you are resuming.</strong> Upload your '
            "<code>generation_progress.json</code> to restore every setting and the chapter selection. "
            "Then upload the book file and the narrator voice again — files are never restored from a JSON.</div>"
        )
        C["progress_upload"] = gr.File(
            label="Upload existing generation_progress.json",
            file_types=[".json"], file_count="single",
        )
        C["restore_status"] = gr.Markdown("")


def _starting_values() -> SimpleNamespace:
    """What the components show before anything is uploaded or restored."""
    base = AudiobookConfig()
    pp = PreprocessConfig()
    provider0 = engines._default_provider()
    info0 = engines._provider_info(provider0)
    model0 = engines._resolve_model(info0, None)
    voice0 = engines._voice_ui(provider0, model0)
    sampling0 = engines._sampling_values(info0)
    languages0 = list(getattr(info0, "languages", ()) or ())
    voices0 = list(getattr(info0, "preset_voices", ()) or ())
    models0 = list(getattr(info0, "models", ()) or ())
    can_transcribe = voice_clip._transcription_available()
    return SimpleNamespace(
        base=base, pp=pp, provider0=provider0, info0=info0, model0=model0, voice0=voice0, sampling0=sampling0,
        languages0=languages0, voices0=voices0, models0=models0, can_transcribe=can_transcribe,
    )


def _page_api() -> SimpleNamespace:
    """What the Book queue and Sampler tabs use of the page. They cannot import it: tests pass a stand-in."""
    return SimpleNamespace(
        _api_request=api_client._api_request,
        is_api_healthy=api_client.is_api_healthy,
        _extract_chapters=book_text._extract_chapters,
        _extraction_message=book_text._extraction_message,
        _selection_inputs=book_text._selection_inputs,
        _provider_info=engines._provider_info,
        _UI_KEYS=form._UI_KEYS,
        _build_config=form._build_config,
        _ui_values=form._ui_values,
        _voice_problem=form._voice_problem,
        _prepare_run=generate._prepare_run,
        _synthesize_preview=preview._synthesize_preview,
        _active_local_run=run_manager._active_local_run,
        _start_run=run_manager._start_run,
        _get_session_id=sessions._get_session_id,
        _multi_user_enabled=sessions._multi_user_enabled,
        _book_output_dir=shared._book_output_dir,
        _file_path=shared._file_path,
    )


def _build_tabs(C: dict[str, Any], w: SimpleNamespace, demo: gr.Blocks) -> None:
    """Every tab, in the order shown."""
    d = _starting_values()
    with gr.Tabs():
        tabs.book_tab(C, d, w)
        tabs.preprocessing_tab(d, w)
        tabs.voice_studio_tab(C, d, w, demo)
        tabs.advanced_tab(C, d)
        tabs.generate_tab(C, d, w)
        tabs.audiobookshelf_tab()
        api = _page_api()
        ui_queue.mount(api, C, w.client_token)   # local only; hidden elsewhere
        ui_sampler.build_tab(api, C, form._UI_KEYS)
        # Not in multi-user mode: the tab lists, edits and deletes the chunks of every
        # book under the output folder, with no owner check.
        if not sessions._multi_user_enabled():
            with gr.Tab("✂️ Chunks"):
                ui_chunk_editor.build(ui_chunk_editor.Hooks(
                    shared._OUTPUT_DIR, run_manager._book_busy, run_manager._remake_chunks,
                ))


def _out(C: dict[str, Any], slots: tuple[str, ...]) -> list[Any]:
    return [C[name] for name in slots]


def _event_inputs(C: dict[str, Any], w: SimpleNamespace) -> None:
    """The input lists several events share."""
    w.cfg_inputs = [C[key] for key in form._UI_KEYS]
    w.book_inputs = [C["book_file"], C["scan_state"], C["page_ranges"], C["epub_ocr"]]
    w.title_inputs = [C["book_title"], w.client_token]
    w.gen_inputs = [
        *w.book_inputs, C["progress_upload"], C["chapters_cache"], C["all_choices"], w.client_token, *w.cfg_inputs,
    ]
    w.gen_outputs = _out(C, handlers._GEN_SLOTS)


def _wire_load(demo: gr.Blocks, C: dict[str, Any], w: SimpleNamespace) -> None:
    """Page load: session token, then re-attach to a run still going."""
    demo.load(
        generate.on_page_load, inputs=[w.client_token], outputs=[w.client_token], api_name="page_load",
    ).then(
        generate.on_reattach, inputs=[w.client_token], outputs=[*w.gen_outputs, C["book_title"], w.active_banner],
        api_name="reattach", show_progress="hidden", concurrency_limit=None,
    )


def _wire_book(C: dict[str, Any], w: SimpleNamespace) -> None:
    """Book tab and Resume from Progress JSON."""
    C["book_file"].upload(
        handlers.on_book_upload, inputs=[C["book_file"], C["json_selected"], C["pdf_cleanup"]], outputs=_out(C, handlers._BOOK_SLOTS),
        api_name="scan_book",
    ).then(
        generate.on_title_commit, inputs=w.title_inputs, outputs=_out(C, handlers._TITLE_SLOTS),
    )
    C["pdf_cleanup"].change(
        handlers.on_pdf_cleanup_change,
        inputs=[C["book_file"], C["json_selected"], C["pdf_cleanup"], C["scan_state"]], outputs=_out(C, handlers._BOOK_SLOTS),
    )
    w.select_all_btn.click(handlers.select_default_chapters, inputs=[C["all_choices"]], outputs=[C["selected_chapters"]])
    w.deselect_all_btn.click(handlers.deselect_all_chapters, outputs=[C["selected_chapters"]])
    # Not on every keystroke: each call parses the whole progress file.
    C["book_title"].blur(generate.on_title_commit, inputs=w.title_inputs, outputs=_out(C, handlers._TITLE_SLOTS), api_name="title_commit")
    C["book_title"].submit(generate.on_title_commit, inputs=w.title_inputs, outputs=_out(C, handlers._TITLE_SLOTS))

    C["progress_upload"].upload(
        handlers.on_progress_upload_handler, inputs=[C["progress_upload"]], outputs=_out(C, handlers._RESTORE_SLOTS),
        api_name="restore_progress",
    ).then(
        generate.on_title_commit, inputs=w.title_inputs, outputs=_out(C, handlers._TITLE_SLOTS),
    )


def _wire_preprocessing(C: dict[str, Any], w: SimpleNamespace) -> None:
    """Voice Preprocessing tab."""
    w.preprocess_btn.click(
        voice_clip.run_preprocess,
        inputs=[
            w.voice_raw_upload,
            w.pp_noise_reduce, w.pp_noise_strength,
            w.pp_gate, w.pp_gate_db, w.pp_gate_range,
            w.pp_hp, w.pp_hp_hz,
            w.pp_trim, w.pp_shorten, w.pp_min_segment, w.pp_max_silence,
            w.pp_loudness,
            w.pp_resample, w.pp_target_sr,
            w.pp_best, w.pp_best_seconds,
        ],
        outputs=[w.voice_processed_player, w.preprocess_status, w.preproc_state],
        api_name="preprocess",
    )
    w.save_voice_btn.click(
        voice_clip.save_processed_voice, inputs=[w.preproc_state, w.voice_raw_upload],
        outputs=[w.preprocess_status, C["voice_file"]],
    )


def _wire_voice_studio(C: dict[str, Any], w: SimpleNamespace) -> None:
    """Voice Studio tab, and the Generate tab's pronunciation audition."""
    # .input, not .change: restoring a config sets the engine too, and must
    # not replace the restored sampling values with the recommended ones.
    engine_changed = C["tts_provider_name"].input(
        handlers.on_provider_change, inputs=[C["tts_provider_name"], C["language"]], outputs=_out(C, handlers._PROVIDER_SLOTS),
        api_name="provider_change",
    )
    model_changed = C["tts_model_name"].input(
        handlers.on_model_change, inputs=[C["tts_provider_name"], C["tts_model_name"]], outputs=_out(C, handlers._MODEL_SLOTS),
        api_name="model_change",
    )
    engine_events = [engine_changed, model_changed]
    C["voice_file"].change(voice_clip.analyze_voice_clip, inputs=[C["voice_file"]], outputs=[w.voice_status_md])
    if w.transcribe_btn is not None:
        engine_events.append(w.transcribe_btn.click(
            voice_clip.transcribe_reference,
            inputs=[C["voice_file"], C["language"], C["verify_asr_model"]],
            outputs=[C["voice_transcript"], w.transcribe_status],
        ))
    _wire_reading_style(C, tuple(engine_events))
    C["voice_preset"].change(
        preview.on_preset_upload, inputs=[C["voice_preset"], C["tts_provider_name"]], outputs=[w.preset_status],
    )
    w.save_preset_btn.click(preview.on_save_preset, inputs=w.cfg_inputs, outputs=[w.preset_download, w.preset_status])
    w.design_btn.click(preview.on_design_voice, inputs=w.cfg_inputs, outputs=[w.design_audio, w.design_status, w.design_state])
    w.reroll_btn.click(preview.on_reroll_voice, inputs=w.cfg_inputs, outputs=[w.design_audio, w.design_status, w.design_state])
    w.save_designed_btn.click(
        preview.on_save_designed_preset, inputs=[w.design_state, *w.cfg_inputs],
        outputs=[w.designed_preset_file, w.design_status],
    )
    w.book_paragraph_btn.click(
        handlers.on_use_book_paragraph,
        inputs=[*w.book_inputs, C["chapters_cache"], C["all_choices"], C["selected_chapters"], C["language"]],
        outputs=[w.test_text, w.test_status],
    )
    w.test_btn.click(
        preview.on_test_voice, inputs=[w.test_text, *w.cfg_inputs], outputs=[w.test_audio, w.test_status], api_name="test_voice",
    )
    w.audition_btn.click(
        preview.on_audition, inputs=[w.audition_text, *w.cfg_inputs], outputs=[w.audition_audio, w.audition_status],
        api_name="audition",
    )


def _wire_reading_style(C: dict[str, Any], engine_events: tuple[Any, ...]) -> None:
    """Reading style: move its controls, and follow a change of engine, model or language."""
    inputs = [C[k] for k in ("narration_mode", "tts_provider_name", "tts_model_name", "language",
                             "tts_instruct", "tts_options", "voice_transcript")]
    engine_outputs = _out(C, handlers._STYLE_ENGINE_SLOTS)
    C["narration_mode"].input(
        handlers.on_reading_style, inputs=inputs, outputs=_out(C, handlers._STYLE_SLOTS), show_progress="hidden",
    )
    for event in engine_events:
        event.then(handlers.on_reading_engine, inputs=inputs, outputs=engine_outputs, show_progress="hidden")
    C["language"].input(handlers.on_reading_engine, inputs=inputs, outputs=engine_outputs, show_progress="hidden")
    C["voice_transcript"].blur(handlers.on_reading_engine, inputs=inputs, outputs=engine_outputs, show_progress="hidden")
    # A hand-made change means the style no longer describes the settings.
    for key in ("narration_pacing", "contextual_pronunciation", "emotional_continuity"):
        C[key].input(lambda: handlers._PRESET_CUSTOM, outputs=[C["narration_mode"]], show_progress="hidden")
    for key in ("verify_chunks", "review_report", "audio_repair", "voice_polish", "quality_preset"):
        C[key].input(
            handlers.on_studio_control, inputs=[C["narration_mode"]], outputs=[C["narration_mode"]],
            show_progress="hidden",
        )


def _wire_generate(C: dict[str, Any], w: SimpleNamespace) -> None:
    """Generate tab and the quality preset."""
    C["quality_preset"].input(
        handlers.on_preset_change, inputs=[C["quality_preset"]], outputs=[C[k] for k in handlers._PRESET_SLOTS],
        show_progress="hidden",
    )
    C["output_preset"].input(
        handlers.on_output_preset_change, inputs=[C["output_preset"]],
        outputs=[C[k] for k in handlers._OUTPUT_PRESET_SLOTS], show_progress="hidden",
    )
    w.preview_btn.click(
        handlers.on_preview,
        inputs=[
            *w.book_inputs, C["chapters_cache"], C["all_choices"], C["selected_chapters"], C["language"],
            C["tts_provider_name"], C["gpu_count"], C["speed"],
        ],
        outputs=[C["run_status"], w.preview_table, C["chapters_cache"]],
        api_name="preview",
    )
    # The handlers only stream a run that lives in its own thread, so any
    # number may run at once; duplicates are refused inside _generate.
    w.generate_btn.click(
        generate.on_generate, inputs=w.gen_inputs, outputs=w.gen_outputs,
        api_name="generate", show_progress="hidden", concurrency_limit=None,
    )
    w.redo_btn.click(
        generate.on_redo, inputs=[C["redo_select"], *w.gen_inputs], outputs=w.gen_outputs,
        api_name="redo", show_progress="hidden", concurrency_limit=None,
    )
    w.redo_flagged_btn.click(
        generate.on_redo_flagged, inputs=w.gen_inputs, outputs=w.gen_outputs,
        api_name="redo_flagged", show_progress="hidden", concurrency_limit=None,
    )
    w.cancel_btn.click(
        generate.on_cancel, inputs=[C["run_key"], C["book_title"], w.client_token], outputs=[C["run_status"]],
        api_name="cancel", concurrency_limit=None,
    )
    w.export_cfg_btn.click(
        generate.on_export_config,
        inputs=[*w.book_inputs, C["chapters_cache"], C["all_choices"], w.client_token, *w.cfg_inputs],
        outputs=[w.export_cfg_status, w.export_config_file, w.export_cfg_accordion, C["chapters_cache"]],
        api_name="export_config",
    )
    w.export_narration_btn.click(
        generate.on_export_narration_script,
        inputs=[*w.book_inputs, C["chapters_cache"], C["all_choices"], *w.cfg_inputs],
        outputs=[w.narration_status, w.narration_download, C["chapters_cache"]],
        api_name="export_narration_script",
    )
    C["player_dd"].change(generate.on_player_select, inputs=[C["player_dd"]], outputs=[w.player_audio], api_name="play_chapter")
    w.zip_btn.click(generate.on_zip, inputs=[C["download_files"]], outputs=[w.zip_file], api_name="zip")


def build_app() -> gr.Blocks:
    """Creates the page and wires every component to its handler."""
    C: dict[str, Any] = {}   # slot name -> component, for every handler input / output
    w = SimpleNamespace()   # the other widgets that events need
    with gr.Blocks(title="AudiobookMaker", **_style_kwargs(gr.Blocks.__init__)) as demo:
        _banner()
        _session_state(C, w)
        w.active_banner = gr.Markdown("")
        _resume_panel(C)
        _build_tabs(C, w, demo)
        missing = [key for key in form._UI_KEYS if key not in C]
        if missing:
            raise RuntimeError(f"UI settings without a component: {missing}")
        _event_inputs(C, w)
        _wire_load(demo, C, w)
        _wire_book(C, w)
        _wire_preprocessing(C, w)
        _wire_voice_studio(C, w)
        _wire_generate(C, w)
    return demo
