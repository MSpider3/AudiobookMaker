"""The components of each tab."""
from __future__ import annotations

import functools
import html
from types import SimpleNamespace
from typing import Any

import gradio as gr  # type: ignore

from audiobook_factory import voice_palette
from audiobook_factory.config import NARRATION_MODES, OUTPUT_PRESETS, QUALITY_PRESETS
from audiobook_factory.narration_delivery import direction_option
from ui import engines, form, handlers, results, shared, voice_clip

_FORMAT_GUIDE: str = """
| Feature          | FLAC                       | MP3               | WAV                       | M4B        |
| ---------------- | -------------------------- | ----------------- | ------------------------- | ---------- |
| **Cover Art**    | ✅ Yes                      | ✅ Yes             | ⚠️ Limited / inconsistent | ✅ Yes      |
| **Title / Artist / Album** | ✅ Yes            | ✅ Yes             | ⚠️ Limited                | ✅ Yes      |
| **Track Number** | ✅ Yes                      | ✅ Yes             | ⚠️ Limited                | ✅ Yes      |
| **Lyrics**       | ⚠️ Possible (not standard) | ✅ Yes             | ❌ No                      | ⚠️ Limited |
| **Chapter markers (single file)** | ❌ No      | ✅ Yes (ID3)       | ❌ No                      | ✅ Yes      |

- **One file for the whole book**: choose **M4B** and tick “Combine into a single file”.
- **Lossless**: choose **FLAC** (or WAV if you do not need metadata).
- **Plays everywhere**: choose **MP3**.
"""

_AUDIOBOOKSHELF_GUIDE: str = """
## Adding the book to Audiobookshelf

[Audiobookshelf](https://www.audiobookshelf.org/) is a self-hosted audiobook server.

1. **Where the files are**: AudiobookMaker writes each book to `audiobook_output/{Title}/`.
   Chapter files are numbered, so they sort in reading order; the cover is embedded in each file.
2. **Folder layout**: Audiobookshelf expects `{Author}/{Title}/`. Create a folder named after the
   author in your library and move the `{Title}` folder into it. (AudiobookMaker does not create
   the author folder.)
3. **Scan**: press *Scan* in Audiobookshelf. It reads the title, author and cover from the files.
4. **Chapters**: a single-file **M4B** or **MP3** carries chapter markers. With one file per
   chapter, Audiobookshelf orders the chapters by file name.
5. **Text**: `.lrc` files (when enabled) sit next to the audio and show timed text in players
   that support them.
"""


def _slider(key: str, label: str, value: Any, **kwargs: Any) -> Any:
    low, high, step = shared._RANGES[key]
    return gr.Slider(label=label, minimum=low, maximum=high, step=step,
                     value=min(high, max(low, value)), **kwargs)

def book_tab(C: dict[str, Any], d: SimpleNamespace, w: SimpleNamespace) -> None:
    """Book: upload, chapters, output settings."""
    with gr.Tab("📚 Book"):
        gr.Markdown("### Step 1 — Upload your book")
        with gr.Row():
            C["book_file"] = gr.File(label="Book file", file_types=list(shared._BOOK_FILE_TYPES))
            with gr.Column():
                C["scan_status"] = gr.Markdown("*Upload a file to begin.*")
                C["language"] = gr.Dropdown(
                    label="Book language",
                    choices=d.languages0 or list(shared._FALLBACK_LANGUAGES),
                    value=engines._pick_language(d.info0, d.base.language),
                    allow_custom_value=not d.languages0,
                    interactive=True,
                    info="The languages offered are those of the engine chosen in Voice Studio.",
                )
                C["book_title"] = gr.Textbox(label="Book title", interactive=True)
                C["author"] = gr.Textbox(label="Author", interactive=True)
                C["narrator"] = gr.Textbox(label="Narrator", interactive=True)
                with gr.Row():
                    C["series"] = gr.Textbox(label="Series", interactive=True)
                    C["series_index"] = gr.Textbox(label="Series number", interactive=True)
                    C["year"] = gr.Textbox(label="Year", interactive=True)
                C["description"] = gr.Textbox(label="Description", lines=2, interactive=True)
                C["abs_library_dir"] = gr.Textbox(
                    label="Audiobookshelf library folder (optional)", interactive=True,
                    info="When set, the finished book is also placed here as Author/Series/Title.",
                )
                C["existing_progress"] = gr.Markdown("")

        with gr.Group(visible=False) as chapter_panel:
            gr.Markdown("### Step 2 — Select chapters to convert")
            with gr.Row():
                w.select_all_btn = gr.Button("Select all chapters", size="sm", variant="secondary")
                w.deselect_all_btn = gr.Button("Deselect all", size="sm", variant="secondary")
            C["selected_chapters"] = gr.CheckboxGroup(label="Chapters", choices=[], value=[], interactive=True)
        C["chapter_panel"] = chapter_panel
        C["book_note"] = gr.Markdown("")

        with gr.Group(visible=False) as page_panel:
            C["page_ranges"] = gr.Textbox(
                label='Page ranges (optional, e.g. "1-50, 51-120")',
                placeholder="Leave empty to use the chapters ticked above",
                info="When filled in, each range becomes one chapter and the chapter list is ignored.",
                lines=1,
            )
            C["total_pages"] = gr.Markdown("")
        C["page_panel"] = page_panel

        gr.Markdown("### Step 3 — Output settings")
        with gr.Row():
            C["output_format"] = gr.Dropdown(
                label="Output format", choices=list(shared._OUTPUT_FORMATS), value=d.base.output_format,
            )
            C["lufs"] = _slider("lufs", "Loudness target (LUFS)", d.base.lufs)
        with gr.Row():
            C["cover_image"] = gr.Image(label="Cover image (optional)", type="filepath", height=160)


def preprocessing_tab(d: SimpleNamespace, w: SimpleNamespace) -> None:
    """Voice preprocessing: clean a recording before cloning."""
    with gr.Tab("🎧 Voice Preprocessing"):
        gr.Markdown(
            "### Clean a voice recording before cloning\n"
            "The defaults repair what is safe to repair and leave the performance alone."
        )
        with gr.Row():
            w.voice_raw_upload = gr.Audio(label="WAV / FLAC / OGG / MP3", type="filepath", sources=["upload"])
            w.voice_processed_player = gr.Audio(label="Processed preview", type="numpy", interactive=False)

        with gr.Accordion("🔇 Noise reduction", open=True):
            with gr.Row():
                w.pp_noise_reduce = gr.Checkbox(label="Enable", value=d.pp.noise_reduce)
                w.pp_noise_strength = gr.Slider(
                    label="Strength", minimum=0.0, maximum=1.0, step=0.05, value=d.pp.noise_reduce_strength,
                )
        with gr.Accordion("🔈 Noise gate", open=False):
            with gr.Row():
                w.pp_gate = gr.Checkbox(label="Enable", value=d.pp.noise_gate)
                w.pp_gate_db = gr.Slider(
                    label="Threshold (dB below clip peak)", minimum=-60, maximum=-20, step=1,
                    value=d.pp.noise_gate_threshold_db,
                )
                w.pp_gate_range = gr.Slider(
                    label="Max attenuation (dB)", minimum=3, maximum=24, step=1, value=d.pp.noise_gate_range_db,
                )
        with gr.Accordion("📡 High-pass filter", open=False):
            with gr.Row():
                w.pp_hp = gr.Checkbox(label="Enable", value=d.pp.highpass_filter)
                w.pp_hp_hz = gr.Slider(
                    label="Cutoff (Hz)", minimum=40, maximum=400, step=10, value=d.pp.highpass_cutoff_hz,
                )
        with gr.Accordion("✂️ Silence", open=False):
            with gr.Row():
                w.pp_trim = gr.Checkbox(label="Trim leading/trailing silence", value=d.pp.trim_silence)
                w.pp_shorten = gr.Checkbox(
                    label="Shorten long pauses (edits inside the clip)", value=d.pp.silence_removal,
                )
            with gr.Row():
                w.pp_min_segment = gr.Slider(
                    label="Ignore clicks shorter than (ms)", minimum=20, maximum=500, step=10,
                    value=d.pp.min_segment_ms,
                )
                w.pp_max_silence = gr.Slider(
                    label="Shorten pauses to (ms)", minimum=80, maximum=2000, step=10,
                    value=d.pp.max_silence_kept_ms,
                )
        with gr.Accordion("🔊 Level", open=False):
            w.pp_loudness = gr.Slider(
                label="Loudness target (LUFS)", minimum=-30, maximum=-14, step=0.5,
                value=d.pp.loudness_target_lufs,
            )
        with gr.Accordion("🔁 Resample", open=False):
            with gr.Row():
                w.pp_resample = gr.Checkbox(label="Enable (downsamples only)", value=d.pp.resample)
                w.pp_target_sr = gr.Dropdown(
                    label="Target sample rate (downsamples only)",
                    choices=list(shared._PREPROCESS_SAMPLE_RATES),
                    value=shared._one_of(d.pp.target_sample_rate, shared._PREPROCESS_SAMPLE_RATES, 24000),
                )
        with gr.Accordion("🎯 Best window", open=False):
            with gr.Row():
                w.pp_best = gr.Checkbox(
                    label="Cut a long recording down to its best part", value=d.pp.select_best_window,
                )
                w.pp_best_seconds = gr.Slider(
                    label="Window length (s)", minimum=5, maximum=30, step=1, value=d.pp.best_window_seconds,
                )

        with gr.Row():
            w.preprocess_btn = gr.Button("▶ Preview Processed Audio", variant="primary")
            w.save_voice_btn = gr.Button("💾 Use as narrator voice", variant="secondary")
        w.preprocess_status = gr.Markdown("")


def voice_studio_tab(C: dict[str, Any], d: SimpleNamespace, w: SimpleNamespace, demo: gr.Blocks) -> None:
    """Voice Studio: engine, narrator voice, delivery and voice test."""
    with gr.Tab("🎙️ Voice Studio"):
        gr.Markdown("### 1 · Engine")
        with gr.Row():
            with gr.Column(scale=1):
                C["tts_provider_name"] = gr.Dropdown(
                    label="TTS engine", choices=engines._provider_choices(), value=d.provider0, interactive=True,
                )
                C["tts_model_name"] = gr.Dropdown(
                    label="Model", choices=d.models0, value=d.model0 if d.model0 in d.models0 else None,
                    visible=bool(d.models0), interactive=True,
                )
            with gr.Column(scale=2):
                C["provider_info"] = gr.Markdown(engines._provider_markdown(d.provider0))

        gr.Markdown("### 2 · Narrator voice")
        C["tts_timbre"] = gr.Dropdown(
            label="Preset speaker", choices=d.voices0, value=engines._pick_speaker(d.info0, None),
            visible=d.voice0.show_speaker, interactive=True, info=engines._speaker_hint(d.voice0),
        )
        C["tts_instruct"] = gr.Textbox(
            label="Voice / style instruction", lines=2, visible=d.voice0.show_instruct,
            info=engines._instruct_hint(d.info0),
        )
        with gr.Group(visible=d.voice0.show_clip) as clip_group:
            with gr.Row():
                C["voice_file"] = gr.Audio(label="Reference clip", type="filepath", sources=["upload"])
                w.voice_status_md = gr.Markdown(voice_clip.analyze_voice_clip(None))
            C["voice_transcript"] = gr.Textbox(
                label="Reference transcript", lines=3, visible=d.voice0.show_transcript,
                placeholder="The exact words spoken in the reference clip",
                info=engines._transcript_hint(d.info0),
            )
            w.transcribe_btn = None
            if d.can_transcribe:
                with gr.Row():
                    w.transcribe_btn = gr.Button("📝 Auto-transcribe", size="sm", variant="secondary", scale=0)
                    w.transcribe_status = gr.Markdown(
                        "<small>Runs Whisper on the clip (the model is downloaded on first use).</small>"
                    )
            C["voice_palette"] = gr.File(
                label="Voice styles (optional)", file_types=[".wav", ".txt"], file_count="multiple",
            )
            palette_note = gr.Markdown(
                "<small>The same narrator: neutral.wav, and optionally soft, tense, angry, projected, "
                "each with a .txt transcript. They replace the clip above; dialogue lines then use the matching recording.</small>"
            )
            C["voice_palette"].upload(
                lambda files: voice_palette.upload_note([shared._file_path(f) for f in files or []]),
                inputs=[C["voice_palette"]], outputs=[palette_note],
            )
        C["clip_group"] = clip_group

        with gr.Accordion("💾 Voice preset", open=False, visible=d.voice0.show_preset) as preset_group:
            gr.Markdown(
                "A preset stores the prepared narrator voice. With one loaded, no reference clip is needed."
            )
            with gr.Row():
                C["voice_preset"] = gr.File(
                    label="Voice preset file", file_types=[".pt", ".npy"], file_count="single",
                )
                with gr.Column():
                    w.save_preset_btn = gr.Button("Save voice as preset", variant="secondary")
                    w.preset_download = gr.File(label="Saved preset", interactive=False, visible=False)
            w.preset_status = gr.Markdown("")
        C["preset_group"] = preset_group

        with gr.Group(visible=d.voice0.show_design) as design_group:
            gr.Markdown(
                "**Voice design** — hear the voice the engine creates from the instruction. "
                "It is designed once and then used for the whole book."
            )
            with gr.Row():
                w.design_btn = gr.Button("🎨 Design voice sample", variant="secondary")
                w.reroll_btn = gr.Button("🎲 Re-roll", variant="secondary")
                w.save_designed_btn = gr.Button("💾 Save designed voice as preset", variant="secondary")
            w.design_audio = gr.Audio(label="Designed voice", type="filepath", interactive=False)
            w.design_status = gr.Markdown("")
            w.designed_preset_file = gr.File(label="Saved preset", interactive=False, visible=False)
        C["design_group"] = design_group

        gr.Markdown("### 3 · Delivery")
        with gr.Row():
            C["speed"] = _slider("speed", "Speaking speed", d.base.speed)
            C["pause"] = _slider("pause", "Sentence pause (s)", d.base.pause)
            C["para_pause"] = _slider("para_pause", "Paragraph pause (s)", d.base.para_pause)
        C["speed_note"] = gr.Markdown(handlers._speed_note(d.info0))
        with gr.Row():
            C["temperature"] = _slider("temperature", "Temperature", d.sampling0["temperature"])
            C["top_p"] = _slider("top_p", "Top-p", d.sampling0["top_p"])
            C["top_k"] = _slider("top_k", "Top-k", d.sampling0["top_k"])
            C["repetition_penalty"] = _slider(
                "repetition_penalty", "Repetition penalty", d.sampling0["repetition_penalty"],
            )
            C["seed"] = gr.Number(
                label="Seed (-1 = random)", value=d.base.seed, precision=0,
                visible=bool(getattr(d.info0, "supports_seed", True)),
            )
        gr.Markdown("<small>Choosing an engine sets these four to that engine's recommended values.</small>")

        with gr.Accordion("🧩 Engine options", open=False):
            @gr.render(
                inputs=[C["tts_provider_name"], C["tts_options"]],
                triggers=[C["tts_provider_name"].change, demo.load, C["options_epoch"].change],
            )
            def render_engine_options(provider: Any, options_state: Any) -> None:
                """One control per ``ProviderOption`` of the selected engine."""
                key = engines._canonical_provider(provider)
                info = engines._provider_info(key)
                options = list(getattr(info, "options", ()) or ())
                if not options:
                    gr.Markdown("*This engine has no extra options.*")
                    return
                current = engines._provider_options_for(options_state, key)
                factories = {
                    "checkbox": gr.Checkbox, "dropdown": gr.Dropdown, "slider": gr.Slider,
                    "number": gr.Number, "textbox": gr.Textbox, "file": gr.File,
                }
                for option in options:
                    kind, kwargs = engines._option_spec(option)
                    if option.key in current and kind != "file":
                        value = engines._coerce_option(option, current[option.key])
                        if value is not None:
                            kwargs["value"] = value
                    if kind == "file":
                        kwargs.update(file_count="single", type="filepath")
                        if option.help:
                            gr.Markdown(f"<small>{html.escape(option.help)}</small>")
                    component = factories[kind](key=f"opt-{key}-{option.key}", interactive=True, **kwargs)
                    component.change(
                        functools.partial(engines.set_provider_option, provider=key, key=option.key),
                        inputs=[component, C["tts_options"]],
                        outputs=[C["tts_options"]],
                        show_progress="hidden",
                    )
                    if option.key == direction_option(key):
                        # .input is a hand change only: the reading style no longer describes it.
                        component.input(
                            lambda: handlers._PRESET_CUSTOM, outputs=[C["narration_mode"]], show_progress="hidden",
                        )

        gr.Markdown("### 4 · Voice test")
        w.test_text = gr.Textbox(label="Test text", value=shared._DEFAULT_TEST_TEXT, lines=3)
        with gr.Row():
            w.book_paragraph_btn = gr.Button("📖 Test with a paragraph from the book", variant="secondary")
            w.test_btn = gr.Button("▶ Test Voice", variant="primary")
        w.test_audio = gr.Audio(label="Preview", type="numpy", interactive=False)
        w.test_status = gr.Markdown("")


def advanced_tab(C: dict[str, Any], d: SimpleNamespace) -> None:
    """Advanced: verification, performance, encoding, book processing."""
    with gr.Tab("⚙️ Advanced"):
        gr.Markdown("### Quality preset")
        C["quality_preset"] = gr.Dropdown(
            label="Preset",
            choices=[(f"{n}: {p['description']}", n) for n, p in QUALITY_PRESETS.items()] + [("Custom", handlers._PRESET_CUSTOM)],
            value=handlers._PRESET_CUSTOM,
            info="Fills the chunk check and retry controls below; you can still change them.",
        )

        gr.Markdown("### Reading style")
        C["narration_mode"] = gr.Dropdown(
            label="Reading style",
            choices=[(f"{n}: {p['description']}", n) for n, p in NARRATION_MODES.items()]
            + [("Custom", handlers._PRESET_CUSTOM)],
            value=handlers._PRESET_CUSTOM,
            info="Sets pacing, contextual pronunciation, mood continuity and the engine's dialogue delivery. Studio also turns on the "
                 "Whisper check, the review report, audio repair and voice polish; other styles leave those "
                 "as they are.",
        )
        C["reading_note"] = gr.Markdown("")
        with gr.Row():
            C["narration_pacing"] = gr.Checkbox(
                label="Narration pacing", value=d.base.narration_pacing,
                info="Pauses that follow the text: paragraphs, scene breaks and dialogue.",
            )
            C["contextual_pronunciation"] = gr.Checkbox(
                label="Contextual pronunciation", value=d.base.contextual_pronunciation,
                info="Says clear English cases such as 'read' and 'lead' the right way.",
            )
            C["emotional_continuity"] = gr.Checkbox(
                label="Mood continuity", value=d.base.emotional_continuity,
                info="Carries a speaker's mood over their next lines.",
            )
            C["extended_pronunciation"] = gr.Checkbox(
                label="Extra pronunciation rules", value=d.base.extended_pronunciation,
                info="Needs contextual pronunciation. Also covers clear cases of tear, bow, live, close, "
                     "wound, row and more.",
            )

        gr.Markdown("### Studio sound")
        with gr.Row():
            C["audio_repair"] = gr.Checkbox(
                label="Audio repair", value=d.base.audio_repair,
                info="Fixes clicks, shortens overlong silences and evens out sudden loudness changes.",
            )
            C["room_tone"] = gr.Dropdown(
                label="Room tone", choices=["off", "auto"], value=d.base.room_tone,
                info="auto: pauses keep the recording's quiet background instead of dead silence.",
            )
            C["voice_polish"] = gr.Dropdown(
                label="Voice polish", choices=["off", "light"], value=d.base.voice_polish,
                info="light: less rumble and harsh s-sounds, a slightly more even voice.",
            )

        gr.Markdown("### Narration")
        with gr.Row():
            C["pack_sentences"] = gr.Checkbox(
                label="Read a paragraph's sentences together", value=d.base.pack_sentences,
                info="More natural flow. Off: one sentence per call.",
            )
            C["normalize_speech_text"] = gr.Checkbox(
                label="Convert numbers, currency, dates and abbreviations to spoken form",
                value=d.base.normalize_speech_text,
            )
            C["max_len"] = _slider("max_len", "Max chunk length (chars)", d.base.max_len)

        gr.Markdown("### Chunk verification")
        with gr.Row():
            C["verify_chunks"] = gr.Dropdown(
                label="Check each chunk", choices=list(shared._VERIFY_CHOICES), value=d.base.verify_chunks,
                info="A chunk that fails is synthesized again.",
            )
            C["verify_max_retries"] = _slider("verify_max_retries", "Retries per chunk", d.base.verify_max_retries)
        with gr.Row():
            C["verify_asr_model"] = gr.Dropdown(
                label="Whisper model (transcript check)",
                choices=list(dict.fromkeys((d.base.verify_asr_model, *shared._ASR_MODELS))),
                value=d.base.verify_asr_model, allow_custom_value=True,
            )
            C["verify_max_wer"] = _slider(
                "verify_max_wer", "Allowed share of wrong words (transcript check)", d.base.verify_max_wer,
            )
            C["verify_voice"] = gr.Checkbox(
                label="Voice consistency check (re-make chunks that stop sounding like the reference clip)",
                value=d.base.verify_voice,
            )
            C["verify_min_voice_similarity"] = _slider(
                "verify_min_voice_similarity", "Lowest accepted voice similarity (provisional)",
                d.base.verify_min_voice_similarity,
            )

        gr.Markdown("### Performance")
        with gr.Row():
            C["batch_size"] = _slider("batch_size", "Batch size (0 = automatic)", d.base.batch_size)
            C["gpu_count"] = _slider("gpu_count", "GPUs to use (0 = all)", d.base.gpu_count)
            C["vram_headroom_gb"] = _slider("vram_headroom_gb", "VRAM headroom (GB)", d.base.vram_headroom_gb)
            C["max_chapter_retries"] = _slider(
                "max_chapter_retries", "Retries per failed chapter", d.base.max_chapter_retries,
            )
        with gr.Row():
            C["parallel_mode"] = gr.Dropdown(
                label="Parallelism", choices=list(shared._PARALLEL_MODES), value=d.base.parallel_mode,
                info="chunks: every GPU shares one chapter (default). chapters: one chapter per GPU. "
                     "auto: short chapters one per GPU, long ones shared (new, for books with short chapters).",
            )
            C["quantization"] = gr.Radio(
                label="Model quantization", choices=list(shared._QUANTIZATIONS), value=d.base.quantization,
                info="int8 roughly halves VRAM use (disables torch.compile).",
            )
            C["torch_compile"] = gr.Checkbox(label="torch.compile the model", value=d.base.torch_compile)

        gr.Markdown("### Audio encoding")
        C["output_preset"] = gr.Dropdown(
            label="Output preset",
            choices=[("Custom", handlers._PRESET_CUSTOM)] + [(f"{n}: {p['description']}", n) for n, p in OUTPUT_PRESETS.items()],
            value=handlers._PRESET_CUSTOM,
            info="Sets all format, loudness and credit controls, here and on other tabs; you can still change them.",
        )
        with gr.Row():
            C["sample_rate"] = gr.Dropdown(
                label="Sample rate (Hz)", choices=list(shared._SAMPLE_RATES),
                value=shared._one_of(d.base.sample_rate, shared._SAMPLE_RATES, 24000),
            )
            C["bitrate_kbps"] = gr.Dropdown(
                label="Bitrate (kbps, MP3 / M4B)", choices=list(shared._BITRATES),
                value=shared._one_of(d.base.bitrate_kbps, shared._BITRATES, 64),
            )
            C["channels"] = gr.Radio(
                label="Channels", choices=list(shared._CHANNELS), value=shared._one_of(d.base.channels, shared._CHANNELS, 1),
                info="1 = mono (recommended), 2 = stereo.",
            )
            C["true_peak"] = _slider("true_peak", "True peak (dBTP)", d.base.true_peak)

        gr.Markdown("### Book processing")
        with gr.Row():
            C["epub_ocr"] = gr.Checkbox(
                label="Read text inside pictures and scanned pages (EPUB, PDF)", value=False,
                info="Uses EasyOCR. Slower, so it is off by default.",
            )
            C["footnotes"] = gr.Dropdown(
                choices=list(shared._FOOTNOTE_MODES), value=d.base.footnotes, label="Footnotes (EPUB)",
                info="skip: leave out. inline: read after the sentence. end: read under 'Notes.' at chapter end.",
            )
            C["pdf_cleanup"] = gr.Checkbox(
                label="Clean PDF text (page numbers, running headers, hyphenation)", value=d.base.pdf_cleanup,
            )
            C["force_reprocess"] = gr.Checkbox(
                label="Force re-process (ignore saved progress)", value=d.base.force_reprocess,
            )
            C["export_text"] = gr.Checkbox(label="Export chapter text as .txt", value=d.base.export_text)


def generate_tab(C: dict[str, Any], d: SimpleNamespace, w: SimpleNamespace) -> None:
    """Generate: start, follow, redo and download a book."""
    with gr.Tab("🚀 Generate"):
        gr.Markdown("### Generate Audiobook")
        with gr.Row():
            w.preview_btn = gr.Button("🔍 Preview Chapters", variant="secondary", scale=1)
            w.generate_btn = gr.Button("🎧 Generate Audiobook", variant="primary", scale=3)
            w.export_cfg_btn = gr.Button("📋 Export Config JSON", variant="secondary", scale=1)
            w.cancel_btn = gr.Button("⛔ Cancel", variant="stop", scale=1)

        with gr.Row():
            C["single_file_mode"] = gr.Checkbox(
                label="📦 Combine into a single file", value=d.base.single_file_mode,
                info="M4B and MP3 get chapter markers.",
            )
            C["export_lrc"] = gr.Checkbox(label="📜 Timed LRC text", value=d.base.export_lrc)
            C["export_srt"] = gr.Checkbox(label="🎬 SRT subtitles", value=d.base.export_srt)
            C["export_vtt"] = gr.Checkbox(label="WebVTT subtitles", value=d.base.export_vtt)
        with gr.Row():
            C["book_credits"] = gr.Checkbox(
                label="🎙️ Spoken opening and closing credits", value=d.base.book_credits,
                info="Title, author and narrator are read as two extra short chapters.",
            )
            C["retail_check"] = gr.Checkbox(
                label="🛒 Retail (ACX-style) check report", value=d.base.retail_check,
                info="Writes a text report next to the book; never blocks.",
            )
            C["review_report"] = gr.Checkbox(
                label="📋 Review report (HTML)", value=d.base.review_report,
                info="One page: what failed, where to listen, and final file levels.",
            )
        with gr.Row():
            C["regen_missing"] = gr.Checkbox(
                label="🔄 Re-generate completed chapters whose audio file is missing",
                value=d.base.regen_missing,
            )
            C["resume_incomplete_chunks"] = gr.Checkbox(
                label="⏩ Resume interrupted chapters from the last finished chunk",
                value=d.base.resume_incomplete_chunks,
            )

        with gr.Accordion("🗣️ Pronunciation fixes", open=False):
            gr.Markdown(
                "Each fix replaces text before it is spoken. Patterns are regular expressions; "
                "plain words work too. The table and the file are merged (the table wins)."
            )
            C["pronunciation_table"] = gr.Dataframe(
                headers=["Find (regex allowed)", "Say instead"],
                datatype=["str", "str"], type="array", interactive=True,
                value=form._pronunciation_rows(None), label="Fixes",
            )
            C["pronunciation_file"] = gr.File(
                label="Fix file (.txt, one `find == say` per line, # for comments)",
                file_types=[".txt"], file_count="single",
            )
            with gr.Row():
                w.audition_text = gr.Textbox(
                    label="Audition", placeholder="A sentence containing the word you fixed", scale=3,
                )
                w.audition_btn = gr.Button("▶ Audition", variant="secondary", scale=0)
            w.audition_audio = gr.Audio(label="Audition", type="numpy", interactive=False)
            w.audition_status = gr.Markdown("")

        with gr.Accordion("Reviewed narration script", open=False):
            C["narration_settings"] = gr.State({})
            C["use_narration_script"] = gr.Checkbox(
                label="Use reviewed script", value=False,
                info="Use the uploaded JSONL or the script restored from a progress file.",
            )
            C["narration_file"] = gr.File(label="Reviewed JSONL", file_types=[".jsonl"])
            w.export_narration_btn = gr.Button("Export narration JSONL", variant="secondary")
            w.narration_download = gr.File(label="Narration JSONL", interactive=False)
            w.narration_status = gr.Markdown("")

        w.preview_table = gr.Dataframe(
            headers=["#", "Chapter", "Chars", "Words", "Sentences"],
            datatype=["number", "str", "number", "number", "number"],
            label="Chapter preview", visible=False, interactive=False, wrap=True,
        )

        C["run_status"] = gr.Markdown("")
        C["progress"] = gr.HTML(results._progress_html(0.0))
        C["log"] = gr.Textbox(
            label=f"Generation log (last {shared._LOG_TAIL_LINES} lines)", lines=18, max_lines=18,
            interactive=False, autoscroll=True,
        )
        C["log_file"] = gr.File(label="Full log", interactive=False, visible=False)

        gr.Markdown("#### Result")
        C["result_md"] = gr.Markdown("")
        C["result_table"] = gr.Dataframe(
            headers=results._RESULT_HEADERS,
            datatype=["number", "str", "str", "str", "number", "str"],
            label="Chapters", visible=False, interactive=False, wrap=True,
        )
        with gr.Row():
            C["player_dd"] = gr.Dropdown(
                label="Listen to a finished chapter", choices=[], value=None, visible=False, interactive=True,
            )
            w.player_audio = gr.Audio(label="Player", type="filepath", interactive=False)
        with gr.Row():
            C["redo_select"] = gr.Dropdown(
                label="Redo completed chapters", choices=[], value=[], multiselect=True, interactive=True,
                info="Only the chapters picked here are generated again.", scale=3,
            )
            w.redo_btn = gr.Button("🔁 Redo selected chapters", variant="secondary", scale=1)
            w.redo_flagged_btn = gr.Button("🩹 Redo flagged chunks", variant="secondary", scale=1)

        with gr.Accordion("📋 Export Config JSON", open=False) as w.export_cfg_accordion:
            gr.HTML(
                '<div class="warn-box">ℹ️ <strong>Export Config JSON</strong> saves every setting and the '
                "chapter text into one file for the CLI (<code>python cli.py config.json</code>). "
                "Progress already made on the book is kept.</div>"
            )
            w.export_cfg_status = gr.Markdown("")
            w.export_config_file = gr.File(
                label="Download generation_progress.json", interactive=False, visible=False,
            )

        gr.Markdown("#### Download outputs")
        with gr.Column(visible=False) as download_col:
            C["download_files"] = gr.File(label="Output files", file_count="multiple", interactive=False)
            w.zip_btn = gr.Button("⬇ Download All (ZIP)", variant="secondary")
            w.zip_file = gr.File(label="ZIP", interactive=False, visible=False)
        C["download_col"] = download_col

        with gr.Accordion("ℹ️ Which format should I choose?", open=False):
            gr.Markdown(_FORMAT_GUIDE)


def audiobookshelf_tab() -> None:
    """How to add the book to Audiobookshelf."""
    with gr.Tab("📜 Audiobookshelf"):
        gr.Markdown(_AUDIOBOOKSHELF_GUIDE)
