"""Reading styles and the narration switches: precedence, engine option merge, UI round trip, API."""
from __future__ import annotations

import pytest

from audiobook_factory.config import NARRATION_MODES, AudiobookConfig, apply_preset, validate
from audiobook_factory.narration_delivery import direction_option, mode_tts_options
from headless import run_settings
from headless.arguments import _build_parser

_QWEN_CUSTOM = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"


def _finish(saved: dict, *argv: str) -> dict:
    args = _build_parser().parse_args(["book.json", *argv])
    settings = dict(saved)
    run_settings._finish_settings({}, settings, args, "", True)
    return settings


def test_classic_equals_todays_defaults():
    base = AudiobookConfig()
    for key, value in NARRATION_MODES["classic"]["settings"].items():
        assert getattr(base, key) == value
    assert mode_tts_options({"tts_provider_name": "indextts"}, False) == ({}, None)


def test_studio_is_expressive_plus_checks():
    settings = apply_preset("studio", {}, presets=NARRATION_MODES)
    assert settings["verify_chunks"] == "asr" and settings["review_report"] is True
    assert settings["emotional_continuity"] is True


@pytest.mark.parametrize("engine,key", [
    ("indextts", "emotion_mode"), ("qwen", "dialogue_delivery"), ("fish", "dialogue_delivery"),
    ("higgs", "dialogue_delivery"), ("kitten", "dialogue_delivery"), ("pocket", None),
])
def test_direction_option(engine, key):
    assert direction_option(engine) == key


def test_mode_merges_options_without_touching_the_others():
    saved = {"tts_provider_name": "indextts", "tts_options": {"emo_alpha": 0.4}}
    options, note = mode_tts_options(saved, True)
    assert options == {"emo_alpha": 0.4, "emotion_mode": "directed"} and note is None
    assert saved["tts_options"] == {"emo_alpha": 0.4}
    assert mode_tts_options({**saved, "tts_options": options}, False) == ({"emo_alpha": 0.4}, None)


@pytest.mark.parametrize("extra", [
    {"tts_options": {"emotion_mode": "script"}},
    {"tts_options": {"emo_vector": "0,0.8,0,0,0,0,0,0"}},
    {"tts_instruct": "sad"},
])
def test_users_own_emotion_choice_is_kept(extra):
    settings = {"tts_provider_name": "indextts", **extra}
    for directed in (True, False):
        assert mode_tts_options(settings, directed)[0] == extra.get("tts_options", {})


@pytest.mark.parametrize("settings", [
    {"tts_provider_name": "qwen"},  # Base clone
    {"tts_provider_name": "pocket"},
    {"tts_provider_name": "fish", "language": "German"},
    {"tts_provider_name": "kitten", "tts_model_name": "KittenML/kitten-tts-2-nano"},
])
def test_unsupported_engine_is_told_in_one_sentence(settings):
    options, note = mode_tts_options(settings, True)
    assert options == {} and note.count(".") == 1


def test_qwen_custom_voice_is_directed():
    options, note = mode_tts_options({"tts_provider_name": "qwen", "tts_model_name": _QWEN_CUSTOM}, True)
    assert options == {"dialogue_delivery": "directed"} and note is None


def test_precedence_flags_then_mode_then_saved_json():
    saved = {"tts_provider_name": "indextts", "narration_pacing": False, "verify_chunks": "off",
             "emotional_continuity": False}
    settings = _finish(saved, "--narration-mode", "studio", "--no-emotional-continuity", "--verify", "duration")
    assert settings["narration_pacing"] is True               # mode beats the JSON
    assert settings["emotional_continuity"] is False          # flag beats the mode
    assert settings["verify_chunks"] == "duration"
    assert settings["tts_options"] == {"emotion_mode": "directed"}
    explicit = _finish(saved, "--narration-mode", "expressive", "--tts-option", "emotion_mode=script")
    assert explicit["tts_options"] == {"emotion_mode": "script"}


def test_no_flags_keep_the_saved_values():
    saved = {"tts_provider_name": "indextts", "narration_pacing": True, "emotional_continuity": True,
             "contextual_pronunciation": True, "tts_options": {"emotion_mode": "directed"}}
    settings = _finish(saved)
    assert {k: settings[k] for k in saved} == saved
    off = _finish(saved, "--no-narration-pacing", "--narration-mode", "classic")
    assert off["narration_pacing"] is False and off["tts_options"] == {}


def test_cli_says_when_the_engine_cannot_direct(capsys):
    settings = _finish({"tts_provider_name": "pocket"}, "--narration-mode", "expressive")
    assert settings["narration_pacing"] is True and "tts_options" not in settings
    assert "no delivery of its own" in capsys.readouterr().out


def test_fields_are_validated_and_pass_the_api():
    from api.worker import prepare_config

    with pytest.raises(ValueError, match="emotional_continuity"):
        validate(AudiobookConfig(emotional_continuity="yes"))
    cfg = prepare_config({"emotional_continuity": True, "narration_pacing": True}, contain_output_dir=False)
    assert cfg.emotional_continuity and cfg.narration_pacing


def test_ui_round_trip(tmp_path):
    import json

    from ui import form, handlers

    ui = dict.fromkeys(form._UI_KEYS)
    ui.update(narration_pacing=True, contextual_pronunciation=True, emotional_continuity=True)
    cfg = form._build_config(ui)
    assert cfg.narration_pacing and cfg.contextual_pronunciation and cfg.emotional_continuity
    path = tmp_path / "generation_progress.json"
    path.write_text(json.dumps({"book_title": "B", "settings": {
        "narration_pacing": True, "contextual_pronunciation": True, "emotional_continuity": True,
    }, "chapters": []}), encoding="utf-8")
    restored = dict(zip(handlers._RESTORE_SLOTS, handlers.on_progress_upload_handler(str(path))))
    for key in ("narration_pacing", "contextual_pronunciation", "emotional_continuity"):
        assert restored[key]["value"] is True
    assert restored["narration_mode"]["value"] == "custom"
    path.write_text(json.dumps({"book_title": "Old", "settings": {}, "chapters": []}), encoding="utf-8")
    old = dict(zip(handlers._RESTORE_SLOTS, handlers.on_progress_upload_handler(str(path))))
    assert old["narration_pacing"]["value"] is False and old["emotional_continuity"]["value"] is False


def test_ui_reading_style_moves_controls_and_follows_the_engine():
    from ui import handlers

    def pick(mode, provider, state):
        values = handlers.on_reading_style(mode, provider, None, "English", "", state)
        return dict(zip(handlers._STYLE_SLOTS, values))

    picked = pick("expressive", "indextts", {"fish": {"dialogue_delivery": "off"}})
    assert picked["narration_pacing"]["value"] is True and "value" not in picked["verify_chunks"]
    assert picked["tts_options"] == {"fish": {"dialogue_delivery": "off"}, "indextts": {"emotion_mode": "directed"}}
    state, _, note = handlers.on_reading_engine("expressive", "fish", None, "English", "", picked["tts_options"])
    assert state["fish"] == {"dialogue_delivery": "directed"} and note == ""
    assert pick("classic", "indextts", state)["tts_options"]["indextts"] == {}
    untouched = pick("custom", "fish", state)
    assert "value" not in untouched["narration_pacing"] and "value" not in untouched["tts_options"]
    assert handlers.on_studio_control("studio")["value"] == "custom"
    assert "value" not in handlers.on_studio_control("natural")


@pytest.mark.parametrize("engine", ["indextts", "fish"])
def test_ui_hand_change_of_delivery_option_leaves_the_style(engine):
    from gradio.context import LocalContext

    from ui import handlers, page

    demo = page.build_app()
    config = demo.default_config
    token = LocalContext.blocks_config.set(config)
    try:
        demo.renderables[0].apply(engine, {})
    finally:
        LocalContext.blocks_config.reset(token)
    wired = [
        fn for fn in config.fns.values()
        if [event for _, event in fn.targets] == ["input"]
        and config.blocks[fn.targets[0][0]].key == f"opt-{engine}-{direction_option(engine)}"
    ]
    assert len(wired) == 1 and wired[0].fn() == handlers._PRESET_CUSTOM
    assert wired[0].outputs[0].label == "Reading style"


@pytest.mark.parametrize("given", ["emo_vector=0,0.8,0,0,0,0,0,0", "emo_audio_prompt={clip}"])
def test_cli_style_keeps_an_emotion_source_given_with_tts_option(given, tmp_path, capsys):
    (tmp_path / "angry.wav").write_bytes(b"RIFF")
    given = given.format(clip=tmp_path / "angry.wav")
    settings = _finish({"tts_provider_name": "indextts"}, "--narration-mode", "expressive", "--tts-option", given)
    assert "emotion_mode" not in settings["tts_options"] and given.split("=")[0] in settings["tts_options"]
    assert "emotion setting for this engine is kept" in capsys.readouterr().out


@pytest.mark.parametrize("mode,value", [("expressive", "off"), ("classic", "directed")])
def test_cli_tts_option_beats_the_style(mode, value):
    settings = _finish({"tts_provider_name": "fish"}, "--narration-mode", mode,
                       "--tts-option", f"dialogue_delivery={value}")
    assert settings["tts_options"]["dialogue_delivery"] == value


@pytest.mark.parametrize("engine", ["fish", "higgs", "kitten"])
def test_language_code_en_is_tagged_like_english(engine):
    from types import SimpleNamespace

    from audiobook_factory.chapter_text import _directed_styles

    options, note = mode_tts_options({"tts_provider_name": engine, "language": "en"}, True)
    config = AudiobookConfig(tts_provider_name=engine, language="en", tts_options=options)
    lines = [SimpleNamespace(text=text, paragraph_end=end, emphasis=[])
             for text, end in (('"Get out of my house,', False), ('and never come back!" she shouted.', True))]
    english = AudiobookConfig(tts_provider_name=engine, language="English", tts_options=options)
    assert note is None and _directed_styles(config, lines) == _directed_styles(english, lines) is not None


@pytest.mark.parametrize("engine", ["breeze", "chatterbox", "voxcpm", "f5tts", "kokoro"])
def test_reading_styles_direct_the_engines_with_their_own_controls(engine):
    from types import SimpleNamespace

    from audiobook_factory.chapter_text import _directed_styles

    options, note = mode_tts_options({"tts_provider_name": engine}, True)
    assert options == {"dialogue_delivery": "directed"} and note is None
    config = AudiobookConfig(tts_provider_name=engine, tts_options=options)
    lines = [SimpleNamespace(text=text, paragraph_end=end, emphasis=[])
             for text, end in (('"Get out of my house,', False), ('and never come back!" she shouted.', True))]
    assert _directed_styles(config, lines) == ["projected", "projected"]
    assert _directed_styles(AudiobookConfig(tts_provider_name=engine), lines) is None
    assert _directed_styles(AudiobookConfig(tts_provider_name=engine, tts_options=options,
                                            language="German"), lines) is None


def test_voxcpm_with_a_transcript_is_not_directed():
    from audiobook_factory.chapter_text import _directed_styles

    options, note = mode_tts_options({"tts_provider_name": "voxcpm", "voice_transcript": "Hello."}, True)
    assert options == {} and note
    config = AudiobookConfig(tts_provider_name="voxcpm", tts_options={"dialogue_delivery": "directed"},
                             voice_transcript="Hello.")
    assert _directed_styles(config, []) is None


def test_voxcpm_ignores_a_txt_beside_the_clip_like_the_book_run(tmp_path):
    """A book run hands the engine the clip as bytes, so the .txt never reaches it."""
    from types import SimpleNamespace

    from audiobook_factory.chapter_text import _directed_styles

    clip = tmp_path / "me.wav"
    clip.with_suffix(".txt").write_text("Hello.")
    options, note = mode_tts_options({"tts_provider_name": "voxcpm", "voice_file": str(clip)}, True)
    assert options == {"dialogue_delivery": "directed"} and note is None
    config = AudiobookConfig(tts_provider_name="voxcpm", tts_options=options, voice_file=str(clip))
    lines = [SimpleNamespace(text=text, paragraph_end=end, emphasis=[])
             for text, end in (('"Get out of my house,', False), ('and never come back!" she shouted.', True))]
    assert _directed_styles(config, lines) == ["projected", "projected"]


def test_ui_tells_that_voxcpm_cannot_direct_beside_a_typed_transcript():
    from ui import handlers

    state, _, note = handlers.on_reading_engine("expressive", "voxcpm", None, "English", "", {}, "Hello.")
    assert note and state["voxcpm"] == {}
