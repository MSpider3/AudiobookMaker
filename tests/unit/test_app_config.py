"""
tests/unit/test_app_config.py
=============================
The UI builds its ``AudiobookConfig`` in one place (``form._build_config``) and
restores it in one place (``handlers.on_progress_upload_handler``). These tests
pin down that

* no config field is silently left out of the UI,
* every engine's capabilities and options reach the config,
* a config exported from the UI comes back unchanged when it is restored,
* a damaged or foreign JSON never leaves a control in an invalid state.
"""
from __future__ import annotations

import dataclasses
import shutil
import json
import os
import sys
from types import SimpleNamespace

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import gradio as gr  # noqa: E402

from ui import engines, form, generate, handlers, preview, shared  # noqa: E402
from audiobook_factory.pipeline import AudiobookConfig  # noqa: E402
from audiobook_factory.tts_providers import registry  # noqa: E402

_VOICE = os.path.join(_ROOT, "tests", "fixtures", "audio", "synthetic_voice_reference.wav")
_QWEN_BASE = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
_QWEN_CUSTOM = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
_QWEN_CUSTOM_SMALL = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
_QWEN_DESIGN = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"

# Fields that hold a path of this machine or session; a JSON never restores them.
_PATH_FIELDS = {"voice_file", "voice_preset", "voice_palette", "cover_image", "book_path", "output_dir"}


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(shared, "_OUTPUT_DIR", str(tmp_path / "audiobook_output"))
    monkeypatch.setenv("ABM_API_URL", "")
    monkeypatch.setenv("ABM_SKIP_ENGINE_CHECK", "1")   # the engines are not installed in CI
    monkeypatch.delenv("ABM_MULTI_USER", raising=False)


def _non_default_ui(tmp_path, **overrides) -> dict:
    """UI values that all differ from the dataclass defaults."""
    preset = tmp_path / "voice.pt"
    preset.write_bytes(b"preset")
    cover = tmp_path / "cover.png"
    cover.write_bytes(b"\x89PNG\r\n\x1a\n")
    fixes = tmp_path / "fixes.txt"
    fixes.write_text("# comment\nSaltmarsh == Salt-marsh\n", encoding="utf-8")
    neutral = tmp_path / "neutral.wav"
    shutil.copyfile(_VOICE, neutral)
    ui = {
        "book_title": "My Book", "author": "Ann Author", "language": "German",
        "cover_image": str(cover), "output_format": "m4b", "lufs": -20,
        "narrator": "Nora Reader", "series": "Saga", "series_index": "1.5", "year": "1999",
        "description": "A tale.", "abs_library_dir": "/srv/abs",
        "selected_chapters": ["2. Chapter Two  (~10 words)"],
        "tts_provider_name": "qwen", "tts_model_name": _QWEN_BASE,
        "tts_timbre": "Ryan", "tts_instruct": "calm and warm",
        "voice_file": _VOICE, "voice_transcript": "hello there", "voice_preset": str(preset),
        "voice_palette": [str(neutral)],
        "tts_options": {"qwen": {"x_vector_only_mode": True, "subtalker_top_k": 40}},
        "temperature": 0.7, "top_p": 0.9, "top_k": 30, "repetition_penalty": 1.2, "seed": 7,
        "speed": 1.25, "pause": 0.3, "para_pause": 0.9,
        "max_len": 250, "pack_sentences": False, "normalize_speech_text": False,
        "verify_chunks": "asr", "verify_max_retries": 4, "verify_asr_model": "openai/whisper-small",
        "verify_max_wer": 0.5, "verify_voice": True, "verify_min_voice_similarity": 0.6,
        "batch_size": 3, "gpu_count": 1, "vram_headroom_gb": 3.5, "max_chapter_retries": 4,
        "parallel_mode": "chapters", "torch_compile": True, "quantization": "int8",
        "sample_rate": 44100, "bitrate_kbps": 128, "channels": 2, "true_peak": -2.0,
        "force_reprocess": True, "export_text": True,
        "footnotes": "inline", "pdf_cleanup": False,
        "single_file_mode": True, "export_lrc": False, "export_srt": True, "export_vtt": True,
        "book_credits": True, "retail_check": True, "review_report": True,
        "regen_missing": False, "resume_incomplete_chunks": False,
        "pronunciation_file": str(fixes), "pronunciation_table": [["Hale", "Hayl"], ["", ""]],
        "use_narration_script": True, "narration_file": None,
        "narration_settings": {
            "series_dictionary": False,
            "narration_script": [{"chapter": 2, "id": "2:example", "text": "Hale spoke."}],
            "narration_dictionary": [{"term": "Hale", "locale": "en", "rendering": "Hayl", "source": "book",
                                      "approved": True, "locked": True, "confidence": 1}],
        },
        "narration_pacing": True, "contextual_pronunciation": True, "emotional_continuity": True,
        "extended_pronunciation": True,
        "audio_repair": True, "room_tone": "auto", "voice_polish": "light",
    }
    ui.update(overrides)
    assert set(ui) == set(form._UI_KEYS)
    return ui


def _changed_fields(cfg: AudiobookConfig) -> set[str]:
    default = AudiobookConfig()
    return {f.name for f in dataclasses.fields(cfg) if getattr(cfg, f.name) != getattr(default, f.name)}


class TestBuildConfig:

    def test_every_config_field_comes_from_the_ui_or_is_declared_unexposed(self, tmp_path):
        """A field added to AudiobookConfig must get a control or an explicit exemption."""
        clone = form._build_config(_non_default_ui(tmp_path), book_path="/b.epub", redo_chapters=[3])
        speaker = form._build_config(_non_default_ui(tmp_path, tts_model_name=_QWEN_CUSTOM))
        other = form._build_config(_non_default_ui(tmp_path, tts_provider_name="indextts"))
        produced = _changed_fields(clone) | _changed_fields(speaker) | _changed_fields(other)
        all_fields = {f.name for f in dataclasses.fields(AudiobookConfig)}
        derived = {"book_path", "output_dir", "redo_chapters"}
        missing = all_fields - produced - form._CONFIG_FIELDS_NOT_IN_UI
        assert not missing, f"AudiobookConfig fields the UI never sets: {sorted(missing)}"
        assert form._CONFIG_FIELDS_NOT_IN_UI <= all_fields
        assert not (form._CONFIG_FIELDS_NOT_IN_UI - derived) & produced

    def test_book_span_comes_from_the_scan_and_not_from_page_ranges(self):
        from types import SimpleNamespace
        from audiobook_factory.text_extractor import ScannedChapter

        scan = SimpleNamespace(chapters=[ScannedChapter(num=n, title=f"C{n}", word_count=9) for n in (1, 2, 3)])
        cfg = form._with_book_span(AudiobookConfig(), scan, None)
        assert (cfg.book_first_chapter, cfg.book_last_chapter) == (1, 3)
        cfg = form._with_book_span(AudiobookConfig(), scan, [(1, 5)])
        assert (cfg.book_first_chapter, cfg.book_last_chapter) == (0, 0)

    def test_values_arrive_with_the_right_types(self, tmp_path):
        cfg = form._build_config(_non_default_ui(tmp_path))
        assert cfg.voice_transcript == "hello there"
        assert cfg.voice_preset.endswith("voice.pt")
        assert cfg.tts_options == {"x_vector_only_mode": True, "subtalker_top_k": 40}
        assert cfg.verify_chunks == "asr" and cfg.verify_max_retries == 4
        assert cfg.batch_size == 3 and cfg.gpu_count == 1 and cfg.vram_headroom_gb == 3.5
        assert cfg.pack_sentences is False and cfg.normalize_speech_text is False
        assert cfg.pronunciation_map == {"Saltmarsh": "Salt-marsh", "Hale": "Hayl"}
        assert isinstance(cfg.sample_rate, int) and isinstance(cfg.seed, int) and isinstance(cfg.lufs, int)
        assert cfg.output_dir == os.path.join(shared._OUTPUT_DIR, "My Book")

    def test_files_that_no_longer_exist_are_sent_as_no_file(self, tmp_path):
        """The backend answers 400 for a path that does not exist."""
        ui = _non_default_ui(tmp_path, cover_image="/gone/cover.png",
                             tts_provider_name="indextts",
                             tts_options={"indextts": {"emo_audio_prompt": "/gone/emotion.wav"}})
        cfg = form._build_config(ui)
        assert cfg.cover_image is None
        assert "emo_audio_prompt" not in cfg.tts_options
        ui["tts_options"] = {"indextts": {"emo_audio_prompt": _VOICE}}
        assert form._build_config(ui).tts_options == {"emo_audio_prompt": _VOICE}

    def test_missing_and_junk_values_fall_back_to_defaults(self):
        cfg = form._build_config({"sample_rate": "fast", "verify_chunks": "maybe", "output_format": "exe",
                                 "seed": None, "tts_provider_name": None})
        default = AudiobookConfig()
        assert cfg.sample_rate == default.sample_rate
        assert cfg.verify_chunks == default.verify_chunks
        assert cfg.output_format == default.output_format
        assert cfg.seed == default.seed
        assert cfg.tts_provider_name == default.tts_provider_name

    def test_controls_hidden_for_a_checkpoint_do_not_leak_into_the_config(self, tmp_path):
        speaker = form._build_config(_non_default_ui(tmp_path, tts_model_name=_QWEN_CUSTOM))
        assert speaker.voice_file == "" and speaker.voice_transcript == ""
        assert speaker.tts_timbre == "Ryan" and speaker.tts_instruct == "calm and warm"
        small = form._build_config(_non_default_ui(tmp_path, tts_model_name=_QWEN_CUSTOM_SMALL))
        assert small.tts_instruct == ""
        clone = form._build_config(_non_default_ui(tmp_path))
        assert clone.voice_file == _VOICE and clone.tts_timbre == "" and clone.tts_instruct == ""

    def test_a_model_of_another_engine_is_replaced_by_the_engines_default(self, tmp_path):
        cfg = form._build_config(_non_default_ui(tmp_path, tts_provider_name="indextts"))
        assert cfg.tts_model_name == registry.provider_info("indextts").default_model

    def test_book_title_cannot_escape_the_output_folder(self):
        for title in ("..", "../../etc", "a/b", "  ", "con:fig?"):
            out = shared._book_output_dir(title)
            assert os.path.dirname(out) == shared._OUTPUT_DIR
            assert os.path.basename(out) not in ("", ".", "..")


class TestProviderOptions:

    @pytest.mark.parametrize("name", registry.provider_names(include_hidden=True))
    def test_every_option_of_every_engine_gets_a_control(self, name):
        info = engines._provider_info(name)
        if info is None:
            pytest.skip(f"{name} does not import here")
        factories = {
            "checkbox": gr.Checkbox, "dropdown": gr.Dropdown, "slider": gr.Slider,
            "number": gr.Number, "textbox": gr.Textbox, "file": gr.File,
        }
        for option in info.options:
            kind, kwargs = engines._option_spec(option)
            assert kind in factories, f"{name}.{option.key}: no control for kind {option.kind!r}"
            component = factories[kind](**kwargs)          # the arguments must be accepted
            if kind == "dropdown":
                assert kwargs["value"] in kwargs["choices"]
            if kind == "slider":
                assert kwargs["minimum"] <= kwargs["value"] <= kwargs["maximum"]
            if option.help and kind != "file":
                assert component.info == option.help
            # The default round-trips to "nothing to send".
            assert engines._clean_tts_options(name, {option.key: option.default}) == {}

    def test_only_changed_declared_options_are_sent(self):
        cleaned = engines._clean_tts_options("qwen", {
            "x_vector_only_mode": True,          # changed
            "auto_transcribe": True,             # default
            "subtalker_top_k": "40",             # string from a form
            "asr_model": "not-a-model",          # not one of the choices
            "made_up": 1,                        # not declared
        })
        assert cleaned == {"x_vector_only_mode": True, "subtalker_top_k": 40}

    def test_options_are_kept_per_engine(self):
        state = engines.set_provider_option(True, {}, "qwen", "x_vector_only_mode")
        state = engines.set_provider_option(0.4, state, "indextts", "emo_alpha")
        assert engines._clean_tts_options("qwen", engines._provider_options_for(state, "qwen")) == {"x_vector_only_mode": True}
        assert engines._clean_tts_options("indextts", engines._provider_options_for(state, "indextts")) == {"emo_alpha": 0.4}
        cfg = form._build_config({"tts_provider_name": "indextts", "tts_options": state})
        assert cfg.tts_options == {"emo_alpha": 0.4}


class TestEngineDrivenUi:

    def test_provider_dropdown_comes_from_the_registry(self, monkeypatch):
        monkeypatch.delenv("ABM_SHOW_MOCK_PROVIDER", raising=False)
        keys = [key for _, key in engines._provider_choices()]
        assert keys == [n for n in registry.provider_names() if engines._provider_info(n) is not None]
        assert "mock" not in keys
        monkeypatch.setenv("ABM_SHOW_MOCK_PROVIDER", "1")
        assert "mock" in [key for _, key in engines._provider_choices()]

    @pytest.mark.parametrize("name", registry.provider_names())
    def test_provider_change_only_offers_valid_values(self, name):
        info = engines._provider_info(name)
        if info is None:
            pytest.skip(f"{name} does not import here")
        updates = dict(zip(handlers._PROVIDER_SLOTS, handlers.on_provider_change(name, "Klingon")))
        model = updates["tts_model_name"]
        assert model["value"] in model["choices"] or (model["value"] is None and not model["choices"])
        assert model["value"] == (info.default_model if info.models else None)
        language = updates["language"]
        assert language["value"] in language["choices"] or language["allow_custom_value"]
        speaker = updates["tts_timbre"]
        assert speaker["visible"] == bool(info.preset_voices and engines._voice_ui(name, None).show_speaker)
        assert speaker["value"] is None or speaker["value"] in speaker["choices"]
        assert updates["tts_instruct"]["visible"] == engines._voice_ui(name, None).show_instruct
        assert updates["preset_group"]["visible"] == info.supports_voice_preset
        assert updates["seed"]["visible"] == info.supports_seed
        for key in ("temperature", "top_p", "top_k", "repetition_penalty"):
            expected = info.recommended_settings.get(key, getattr(AudiobookConfig(), key))
            assert updates[key] == pytest.approx(expected), key
        markdown = updates["provider_info"]
        assert info.display_name in markdown and info.license in markdown
        assert ("Non-commercial weights" in markdown) == (not info.commercial_use)

    def test_qwen_checkpoints_choose_the_voice_source(self):
        base = engines._voice_ui("qwen", _QWEN_BASE)
        assert (base.show_clip, base.show_speaker, base.show_instruct, base.show_design) == (True, False, False, False)
        custom = engines._voice_ui("qwen", _QWEN_CUSTOM)
        assert (custom.show_clip, custom.show_speaker, custom.show_instruct) == (False, True, True)
        design = engines._voice_ui("qwen", _QWEN_DESIGN)
        assert (design.show_clip, design.show_speaker, design.show_instruct, design.show_design) == (False, False, True, True)
        updates = dict(zip(handlers._MODEL_SLOTS, handlers.on_model_change("qwen", _QWEN_DESIGN)))
        assert updates["clip_group"]["visible"] is False and updates["design_group"]["visible"] is True

    def test_custom_voice_speaker_list_says_no_cloning(self):
        custom = dict(zip(handlers._MODEL_SLOTS, handlers.on_model_change("qwen", _QWEN_CUSTOM)))["tts_timbre"]
        assert custom["info"] == "built-in voices, no cloning"
        for model in (_QWEN_BASE, _QWEN_DESIGN):
            assert not dict(zip(handlers._MODEL_SLOTS, handlers.on_model_change("qwen", model)))["tts_timbre"]["info"]

    def test_design_audition_follows_the_provider_class(self):
        for name in registry.provider_names():
            cls = engines._provider_class(name)
            info = engines._provider_info(name)
            if cls is None or info is None:
                continue
            has_design = callable(getattr(cls, "design_voice", None))
            shows = any(engines._voice_ui(name, m).show_design for m in (info.models or (None,)))
            assert shows == has_design, name

    def test_transcript_hint_says_how_the_engine_uses_it(self):
        hints = {mode: engines._transcript_hint(type("I", (), {"transcript": mode, "display_name": "X"})())
                 for mode in ("required", "optional", "unused")}
        assert hints["required"].startswith("Required")
        assert hints["optional"].startswith("Optional")
        assert "ignores" in hints["unused"]

    def test_instruction_box_shows_the_engines_own_description(self):
        info = engines._provider_info("omnivoice")
        if info is None:
            pytest.skip("omnivoice does not import here")
        updates = dict(zip(handlers._PROVIDER_SLOTS, handlers.on_provider_change("omnivoice", "English")))
        assert updates["tts_instruct"]["info"] == info.description


class TestVoiceCheck:
    """One check decides whether Test Voice and Generate may run."""

    def _cfg(self, **settings) -> AudiobookConfig:
        return AudiobookConfig(**settings)

    def test_clone_checkpoint_needs_a_clip_or_a_preset(self, tmp_path):
        assert "needs a narrator voice" in form._voice_problem(self._cfg(tts_model_name=_QWEN_BASE))
        assert form._voice_problem(self._cfg(tts_model_name=_QWEN_BASE, voice_file=_VOICE)) is None
        preset = tmp_path / "v.pt"
        preset.write_bytes(b"x")
        assert form._voice_problem(self._cfg(tts_model_name=_QWEN_BASE, voice_preset=str(preset))) is None

    def test_speaker_and_design_checkpoints_do_not_need_a_clip(self):
        assert form._voice_problem(self._cfg(tts_model_name=_QWEN_CUSTOM, tts_timbre="Ryan")) is None
        assert "preset speaker" in form._voice_problem(self._cfg(tts_model_name=_QWEN_CUSTOM))
        assert form._voice_problem(self._cfg(tts_model_name=_QWEN_DESIGN, tts_instruct="deep voice")) is None
        assert "Describe" in form._voice_problem(self._cfg(tts_model_name=_QWEN_DESIGN))

    def test_engine_that_requires_a_transcript_refuses_without_one(self):
        required = [n for n in registry.provider_names()
                    if getattr(engines._provider_info(n), "transcript", "") == "required"]
        if not required:
            pytest.skip("no engine requires a transcript")
        name = required[0]
        problem = form._voice_problem(self._cfg(tts_provider_name=name, tts_model_name="", voice_file=_VOICE))
        assert problem and "transcript" in problem
        ok = self._cfg(tts_provider_name=name, tts_model_name="", voice_file=_VOICE, voice_transcript="words")
        assert form._voice_problem(ok) is None

    def test_engine_that_can_design_a_voice_runs_without_a_clip(self):
        if engines._provider_info("omnivoice") is None:
            pytest.skip("omnivoice does not import here")
        assert form._voice_problem(self._cfg(tts_provider_name="omnivoice", tts_model_name="")) is None

    def test_missing_clip_file_is_reported(self):
        cfg = self._cfg(tts_model_name=_QWEN_BASE, voice_file="/nonexistent/voice.wav")
        assert "no longer available" in form._voice_problem(cfg)

    def test_engine_not_installed_is_refused_with_its_install_command(self, monkeypatch):
        monkeypatch.delenv("ABM_SKIP_ENGINE_CHECK", raising=False)
        monkeypatch.setattr(engines, "_missing_requirements", lambda info: ["transformers==5.0.0 (installed: 4.57.1)"])
        problem = form._voice_problem(self._cfg(tts_provider_name="moss", tts_model_name="", voice_file=_VOICE))
        assert "not installed" in problem and "engine_envs install moss" in problem and "transformers==5.0.0" in problem
        assert "Not installed here" in engines._provider_markdown("moss")
        monkeypatch.setattr(engines, "_missing_requirements", lambda info: [])
        assert engines._engine_problem("moss") is None

    def test_unknown_engine_is_refused(self):
        assert "not available" in form._voice_problem(self._cfg(tts_provider_name="vibevoice"))

    def test_test_voice_and_generate_refuse_with_the_same_message(self, tmp_path):
        ui = _non_default_ui(tmp_path, voice_file=None, voice_preset=None, voice_palette=None)
        values = tuple(ui[k] for k in form._UI_KEYS)
        _audio, message = preview.on_test_voice("Hello.", *values)
        book = tmp_path / "book.txt"
        book.write_text("Chapter 1\n\nSome text here for the book.\n", encoding="utf-8")
        outputs = list(generate.on_generate(None, str(book), None, "", False, None, None, {"values": []}, "", *values))
        status = dict(zip(handlers._GEN_SLOTS, outputs[0]))["run_status"]
        assert message == status
        assert "needs a narrator voice" in message
        assert len(outputs) == 1


def _restored(tmp_path, settings: dict, **top) -> dict:
    """Runs the restore handler on a JSON and returns ``{slot: update}``."""
    data = {"book_title": settings.get("book_title", "T"), "settings": settings, "chapters": []}
    data.update(top)
    path = tmp_path / "generation_progress.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return dict(zip(handlers._RESTORE_SLOTS, handlers.on_progress_upload_handler(str(path))))


def _value(update):
    return update.get("value") if isinstance(update, dict) and update.get("__type__") == "update" else update


def _ui_from_restore(restored: dict, files: dict) -> dict:
    """The UI values after a restore, with the files the user uploads again."""
    ui = {}
    for key in form._UI_KEYS:
        if key in files:
            ui[key] = files[key]
        elif key in restored:
            ui[key] = _value(restored[key])
    return ui


class TestRestore:

    @pytest.mark.parametrize("provider,model", [
        ("qwen", _QWEN_BASE), ("qwen", _QWEN_CUSTOM), ("qwen", _QWEN_DESIGN),
        ("indextts", None), ("moss", None), ("omnivoice", None), ("fish", None), ("higgs", None), ("f5tts", None),
    ])
    def test_exported_settings_survive_a_restore(self, tmp_path, provider, model):
        info = engines._provider_info(provider)
        if info is None:
            pytest.skip(f"{provider} does not import here")
        # A non-default value for every option the engine declares.
        options = {}
        for option in info.options:
            if option.kind == "bool":
                options[option.key] = not option.default
            elif option.kind == "choice" and len(option.choices) > 1:
                options[option.key] = next(c for c in option.choices if c != option.default)
            elif option.kind in ("int", "float") and option.minimum is not None and option.maximum is not None:
                options[option.key] = option.minimum if option.default != option.minimum else option.maximum
            elif option.kind == "str":
                options[option.key] = "custom text"
        language = info.languages[-1] if info.languages else "Esperanto"
        ui = _non_default_ui(
            tmp_path, tts_provider_name=provider, tts_model_name=model or info.default_model,
            tts_options={provider: options}, language=language,
            tts_timbre=info.preset_voices[-1] if info.preset_voices else None,
        )
        exported = form._build_config(ui, book_path="/books/b.epub")
        settings = json.loads(json.dumps(dataclasses.asdict(exported)))

        restored = _restored(tmp_path, settings)
        assert "Loaded Successfully" in restored["restore_status"]
        files = {k: ui[k] for k in ("voice_file", "voice_preset", "voice_palette", "cover_image", "pronunciation_file")}
        files["pronunciation_file"] = None            # the fixes come back in the table
        rebuilt = form._build_config(_ui_from_restore(restored, files), book_path="/books/b.epub")

        before, after = dataclasses.asdict(exported), dataclasses.asdict(rebuilt)
        for field in ("narration_script", "narration_dictionary"):
            assert after.pop(field) == before.pop(field), field
        # One-off instructions are never restored from a file.
        for field in sorted(set(before) - {"selected_chapters", "force_reprocess"}):
            assert after[field] == pytest.approx(before[field]), field
        assert rebuilt.force_reprocess is False
        assert exported.tts_options, "the test should exercise engine options"
        assert set(exported.tts_options) == set(options) or provider == "qwen"

    def test_file_components_are_never_given_a_server_path(self, tmp_path):
        restored = _restored(tmp_path, {"voice_file": _VOICE, "voice_preset": _VOICE, "cover_image": _VOICE},
                             book_path=_VOICE, voice_file=_VOICE)
        assert restored["book_file"] == gr.update() and restored["voice_file"] == gr.update()
        assert "voice_preset" not in handlers._RESTORE_SLOTS and "cover_image" not in handlers._RESTORE_SLOTS
        assert _VOICE not in restored["restore_status"]

    def test_junk_values_never_reach_a_dropdown(self, tmp_path):
        restored = _restored(tmp_path, {
            "tts_provider_name": "vibevoice", "tts_model_name": "someone/else", "language": "Klingon",
            "output_format": "exe", "sample_rate": "192k", "bitrate_kbps": 9999, "channels": "many",
            "quantization": "int4", "parallel_mode": "books", "verify_chunks": "always",
            "tts_timbre": "[English] ryan", "temperature": "hot", "top_k": 10**9, "lufs": -99,
            "seed": "x", "tts_options": "nope", "pronunciation_map": ["a"], "selected_chapters": "all",
            "unknown_future_field": {"a": 1}, "worker_count": 6,
        })
        assert "Loaded Successfully" in restored["restore_status"]
        assert "not available here" in restored["restore_status"]
        provider = _value(restored["tts_provider_name"])
        info = engines._provider_info(provider)
        assert provider == engines._default_provider()
        assert _value(restored["tts_model_name"]) in info.models
        assert _value(restored["language"]) in info.languages
        assert _value(restored["output_format"]) in shared._OUTPUT_FORMATS
        assert _value(restored["sample_rate"]) in shared._SAMPLE_RATES
        assert _value(restored["bitrate_kbps"]) in shared._BITRATES
        assert _value(restored["channels"]) in shared._CHANNELS
        assert _value(restored["quantization"]) in shared._QUANTIZATIONS
        assert _value(restored["parallel_mode"]) in shared._PARALLEL_MODES
        assert _value(restored["verify_chunks"]) in [v for _, v in shared._VERIFY_CHOICES]
        speaker = _value(restored["tts_timbre"])
        assert speaker is None or speaker in info.preset_voices
        low, high, _ = shared._RANGES["top_k"]
        assert low <= _value(restored["top_k"]) <= high
        low, high, _ = shared._RANGES["lufs"]
        assert low <= _value(restored["lufs"]) <= high
        assert _value(restored["seed"]) == AudiobookConfig().seed
        assert restored["tts_options"] == {provider: {}}
        assert _value(restored["pronunciation_table"]) == [["", ""]]

    def test_old_speaker_label_is_mapped_to_the_engines_speaker(self, tmp_path):
        restored = _restored(tmp_path, {"tts_model_name": _QWEN_CUSTOM, "tts_timbre": "[English] ryan"})
        assert _value(restored["tts_timbre"]) == "Ryan"
        assert restored["tts_timbre"]["visible"] is True

    def test_speaker_label_with_spaces_survives_a_restore(self):
        info = SimpleNamespace(preset_voices=("alba", "cosette (Non-commercial use only)", "rafael (licence unknown)"))
        assert engines._pick_speaker(info, "cosette (Non-commercial use only)") == "cosette (Non-commercial use only)"
        assert engines._pick_speaker(info, "Rafael (licence unknown)") == "rafael (licence unknown)"
        assert engines._pick_speaker(info, "[English] alba") == "alba"

    def test_legacy_nfe_step_becomes_an_engine_option(self, tmp_path):
        if engines._provider_info("f5tts") is None:
            pytest.skip("f5tts does not import here")
        restored = _restored(tmp_path, {"tts_provider_name": "f5tts", "nfe_step": 48})
        assert restored["tts_options"] == {"f5tts": {"nfe_step": 48}}

    def test_chapters_in_the_json_become_valid_checklist_choices(self, tmp_path):
        chapters = [
            {"num": 1, "title": "One", "status": "completed", "text": "a b c"},
            {"num": 2, "title": "Two", "status": "pending", "text": "d e"},
        ]
        restored = _restored(tmp_path, {"selected_chapters": ["2. Two  (~999 words)"]}, chapters=chapters)
        check = restored["selected_chapters"]
        values = [value for _, value in check["choices"]]
        assert values == ["1. One  (~3 words)", "2. Two  (~2 words)"]
        assert check["value"] == ["2. Two  (~2 words)"]          # matched by title, and one of the choices
        assert restored["all_choices"]["values"] == values
        assert "Completed:** 1" in restored["restore_status"]

    def test_unreadable_files_are_reported_not_raised(self, tmp_path):
        bad = tmp_path / "bad.json"
        bad.write_text("<html>not json</html>" * 5, encoding="utf-8")
        result = handlers.on_progress_upload_handler(str(bad))
        assert len(result) == len(handlers._RESTORE_SLOTS)
        assert "Failed to parse" in result[0]
        assert len(handlers.on_progress_upload_handler(None)) == len(handlers._RESTORE_SLOTS)
        listy = tmp_path / "list.json"
        listy.write_text(json.dumps([1, 2, 3] * 10), encoding="utf-8")
        assert "Failed to parse" in handlers.on_progress_upload_handler(str(listy))[0]


def test_multi_user_library_folder_must_stay_inside_the_output_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(shared, "_OUTPUT_DIR", str(tmp_path / "out"))
    cfg = AudiobookConfig(book_title="B", abs_library_dir=str(tmp_path / "elsewhere"))
    monkeypatch.delenv("ABM_MULTI_USER", raising=False)
    assert form._contain_library_dir(cfg).abs_library_dir == str(tmp_path / "elsewhere")
    monkeypatch.setenv("ABM_MULTI_USER", "1")
    assert form._contain_library_dir(cfg).abs_library_dir == ""
    inside = AudiobookConfig(book_title="B", abs_library_dir=str(tmp_path / "out" / "lib"))
    assert form._contain_library_dir(inside).abs_library_dir == str(tmp_path / "out" / "lib")
