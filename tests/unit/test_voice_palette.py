"""The narrator's recorded voice styles in full-book runs."""
from __future__ import annotations

import dataclasses
import json
import logging
import queue
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from audiobook_factory import pipeline, voice_palette
from audiobook_factory import chapter_text, tts_preview
from audiobook_factory.config import AudiobookConfig
from audiobook_factory.narration_book import book_rows
from audiobook_factory.text_extractor import ExtractedChapter
from tests.fixtures.mock_provider import MockTTSProvider

_SOFT = '"Stay here," she whispered.'
_TENSE = '"Who is there?" he hissed.'
_ANGRY = '"Get out of my house!" he snapped.'
_PLAIN = "The rain fell on the quiet town all night long."
_FINGERPRINT = "a49487c0a6baae7e548124e1602f34eb5dac0572c1d9c8aeb127fa85830ae0bc"
_RENDER_FINGERPRINT = "3d988b9b07a57f018d625bfb30800807d0de2a318c43b96c3ca6b6b2100c4855"
_TEXT = "\n\n".join([_PLAIN, _SOFT, _ANGRY, "Morning came slowly over the hills."])


def _wav(path: Path, level: float) -> None:
    tone = level * np.sin(np.linspace(0, 2000, 24000))
    sf.write(path, tone.astype(np.float32), 24000, subtype="PCM_16")


def _palette(folder: Path, styles: tuple[str, ...] = ("neutral", "soft", "tense")) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for i, style in enumerate(styles):
        _wav(folder / f"{style}.wav", 0.1 + 0.1 * i)
        (folder / f"{style}.txt").write_text(f"words of {style}", encoding="utf-8")
    return folder


@pytest.fixture
def calls(monkeypatch):
    """Every spoken line as (text, transcript of the reference), grouped per engine call."""
    made: list[list[tuple[str, str, bytes]]] = []
    batch, single = MockTTSProvider.synthesize_batch, MockTTSProvider.synthesize

    def synthesize_batch(self, texts, voice_ref, **kw):
        made.append([(t, self.config.voice_transcript, voice_ref) for t in texts])
        return batch(self, texts, voice_ref, **kw)

    def synthesize(self, text, voice_ref, out_path=None, **kw):
        made.append([(text, self.config.voice_transcript, voice_ref)])
        return single(self, text, voice_ref, out_path, **kw)

    monkeypatch.setattr(MockTTSProvider, "synthesize_batch", synthesize_batch)
    monkeypatch.setattr(MockTTSProvider, "synthesize", synthesize)
    return made


def _config(tmp_path: Path, **kwargs) -> AudiobookConfig:
    values = dict(
        tts_provider_name="mock", output_dir=str(tmp_path / "book"), output_format="wav",
        pack_sentences=False, batch_size=8, verify_chunks="off",
    )
    values.update(kwargs)
    return AudiobookConfig(**values)


def _run(config: AudiobookConfig, text: str = _TEXT) -> list[str]:
    chapter = ExtractedChapter(num=1, title="One", text=text, sentences=[])
    return pipeline.run_pipeline(config, [chapter], queue.Queue(), queue.Queue())


def _spoken(calls) -> dict[str, str]:
    return {text: words for batch in calls for text, words, _ in batch}


def test_each_line_uses_the_recording_of_its_style(tmp_path, calls):
    folder = _palette(tmp_path / "palette")

    assert _run(_config(tmp_path, voice_palette=str(folder)))

    spoken = _spoken(calls)
    assert spoken[_PLAIN] == "words of neutral"
    assert spoken[_SOFT] == "words of soft"
    assert spoken[_ANGRY] == "words of tense"  # no angry.wav
    for batch in calls:
        assert len({(words, ref) for _, words, ref in batch}) == 1
        for _, words, ref in batch:
            assert ref == (folder / f"{words.split()[-1]}.wav").read_bytes()


def test_a_spanish_line_uses_the_recording_of_its_style(tmp_path):
    from audiobook_factory.chunk_planner import plan_chunks

    config = _config(tmp_path, language="Spanish", voice_palette=str(_palette(tmp_path / "narrator")))
    chunks = plan_chunks("La puerta se abrió.\n\n—Ven aquí —susurró Ana.", None, 300, 0.5, 1.2)
    used = [Path(path).name for path, _words, _wav in voice_palette.line_references(config, chunks)]
    assert used == ["neutral.wav", "soft.wav"]


def test_missing_styles_fall_back_to_neutral(tmp_path, calls):
    folder = _palette(tmp_path / "palette", ("neutral",))
    (folder / "shouting.wav").write_bytes(b"unknown files are ignored")

    _run(_config(tmp_path, voice_palette=str(folder)))

    assert set(_spoken(calls).values()) == {"words of neutral"}
    assert len(calls) == 1


def test_audio_stays_in_reading_order(tmp_path, calls):
    folder = _palette(tmp_path / "palette")

    _run(_config(tmp_path, voice_palette=str(folder), export_srt=True))

    subtitles = next((tmp_path / "book").glob("*.srt")).read_text(encoding="utf-8")
    positions = [subtitles.index(part) for part in ("The rain", "Stay here", "Get out", "Morning came")]
    assert positions == sorted(positions)


def test_palette_is_kept_in_the_book_folder_and_saved_settings(tmp_path, calls):
    folder = _palette(tmp_path / "palette")
    _wav(tmp_path / "clip.wav", 0.5)

    _run(_config(tmp_path, voice_palette=str(folder), voice_file=str(tmp_path / "clip.wav")))

    saved = json.loads((tmp_path / "book" / "generation_progress.json").read_text(encoding="utf-8"))
    stored = Path(saved["settings"]["voice_palette"])
    assert stored == tmp_path / "book" / "voice" / "palette"
    assert sorted(p.name for p in stored.iterdir()) == sorted(p.name for p in folder.iterdir())
    assert Path(saved["settings"]["voice_file"]).name == "clip.wav"
    assert Path(saved["voice_file"]).name == "clip.wav"


def test_retries_and_takes_keep_the_line_reference(tmp_path, calls):
    folder = _palette(tmp_path / "palette")
    rows = book_rows([(1, ExtractedChapter(num=1, title="One", text=_TEXT, sentences=[]))])
    for row in rows:
        if row["text"] == _SOFT:
            row.update(style="soft", takes=3)
        if row["text"] == _ANGRY:
            row["style"] = "angry"

    _run(_config(tmp_path, voice_palette=str(folder), narration_script=rows, seed=5))

    words = [(text, words) for batch in calls for text, words, _ in batch]
    assert [w for text, w in words if text == _SOFT] == ["words of soft"] * 3
    assert dict(words)[_ANGRY] == "words of tense"


def test_verification_repair_uses_the_line_reference(tmp_path, calls, monkeypatch):
    from audiobook_factory.chunk_verifier import ChunkVerdict, ChunkVerifier

    seen: set[str] = set()

    def check(self, text, audio, duration, device=None, **hints):
        if text not in seen:
            seen.add(text)
            return ChunkVerdict(False, "bad", 1.0)
        return ChunkVerdict(True, "", 0.0)

    monkeypatch.setattr(ChunkVerifier, "check", check)
    folder = _palette(tmp_path / "palette")

    _run(_config(tmp_path, voice_palette=str(folder), verify_chunks="duration"))

    repeats = [words for batch in calls for text, words, _ in batch if text == _SOFT]
    assert repeats == ["words of soft"] * 2


@pytest.mark.parametrize("change", ["wav", "txt"])
def test_reviewed_book_revoices_only_lines_of_the_changed_recording(tmp_path, calls, change):
    folder = _palette(tmp_path / "palette")
    rows = book_rows([(1, ExtractedChapter(num=1, title="One", text=_TEXT, sentences=[]))])
    for row in rows:
        row["style"] = {_SOFT: "soft", _ANGRY: "angry"}.get(row["text"], "neutral")
    config = _config(tmp_path, voice_palette=str(folder), narration_script=rows)
    _run(config)

    calls.clear()
    _run(config)
    assert not calls

    if change == "wav":
        _wav(folder / "soft.wav", 0.7)
    else:
        (folder / "soft.txt").write_text("new words of soft", encoding="utf-8")
    _run(config)
    assert set(_spoken(calls)) == {_SOFT}

    calls.clear()
    _wav(folder / "neutral.wav", 0.8)
    _run(config)
    assert set(_spoken(calls)) == {_PLAIN, "Morning came slowly over the hills."}


def test_palette_on_and_off_redoes_finished_chapters(tmp_path, calls):
    _wav(tmp_path / "clip.wav", 0.5)
    folder = _palette(tmp_path / "palette")
    plain = _config(tmp_path, voice_file=str(tmp_path / "clip.wav"), voice_transcript="clip words")
    with_styles = dataclasses.replace(plain, voice_palette=str(folder))
    _run(plain)  # a progress file from before palettes

    calls.clear()
    _run(with_styles)
    assert _spoken(calls)[_PLAIN] == "words of neutral"
    assert len(_spoken(calls)) == 4

    calls.clear()
    _run(with_styles)
    assert not calls

    (folder / "soft.txt").write_text("changed", encoding="utf-8")
    _run(with_styles)
    assert _spoken(calls)[_SOFT] == "changed"

    calls.clear()
    _run(plain)
    assert set(_spoken(calls).values()) == {"clip words"}
    assert len(_spoken(calls)) == 4


def test_empty_palette_keeps_todays_cache_keys(tmp_path):
    """The expected values were computed by the code before palettes existed."""
    voice = tmp_path / "clip.wav"
    voice.write_bytes(b"clip bytes")
    config = AudiobookConfig(voice_file=str(voice), voice_transcript="hello", narration_script=[])

    assert chapter_text._chunk_cache_fingerprint(config, ["a", "b"]) == _FINGERPRINT
    assert chapter_text._narration_keys(AudiobookConfig(), []) == {}
    chapter = ExtractedChapter(num=1, title="One", text=_TEXT, sentences=[])
    chunks = chapter_text._plan_chapter_chunks(config, chapter)[2]
    assert chapter_text._line_keys(config, chunks) is None

    from audiobook_factory.narration_render import _fingerprint
    assert _fingerprint(dataclasses.replace(config, voice_file="")) == _RENDER_FINGERPRINT


def test_subprocess_engine_receives_reference_and_transcript(tmp_path, monkeypatch):
    from audiobook_factory import engine_worker
    from audiobook_factory.chapter_pipeline import run_chapter_pipeline
    from audiobook_factory.gpu_pool import ProviderPool
    from audiobook_factory.tts_providers.remote_provider import RemoteProvider

    requests: list[dict] = []
    speaker = MockTTSProvider(AudiobookConfig())

    class Pipe:
        def write(self, line):
            requests.append(json.loads(line))

        def flush(self):
            pass

        def readline(self):
            request = requests[-1]
            texts = engine_worker.decode(request["args"])[0]
            made = speaker.synthesize_batch(texts, b"")
            return json.dumps({"ok": True, "result": engine_worker.encode(made)}) + "\n"

    process = SimpleNamespace(stdin=Pipe(), stdout=Pipe(), poll=lambda: None)
    config = _config(tmp_path)
    provider = RemoteProvider("mock", "python", {}, config, device="cpu")
    monkeypatch.setattr(provider, "_start", lambda: process)

    run_chapter_pipeline(
        sentences=["First line here.", "Second line here."], voice_ref=b"neutral",
        out_wav_path=str(tmp_path / "out.wav"), out_dir=str(tmp_path / "chunks"), chapter_index=1,
        config=config, pool=ProviderPool(lambda _: provider, ["cpu"], "mock"), cancel_token=pipeline.CancelToken(),
        log_callback=lambda _: None,
        chunk_voices=[("n.wav", "neutral words", b"neutral"), ("s.wav", "soft words", b"soft")],
    )

    got = sorted(
        (r["config"]["voice_file"], r["config"]["voice_transcript"], engine_worker.decode(r["args"])[1])
        for r in requests if r["method"] == "synthesize_batch"
    )
    assert got == [("n.wav", "neutral words", b"neutral"), ("s.wav", "soft words", b"soft")]


@pytest.mark.parametrize("values, message", [
    (dict(tts_provider_name="kokoro"), "cannot clone"),
    (dict(tts_provider_name="qwen", tts_model_name="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"), "Base"),
    (dict(tts_provider_name="qwen", tts_model_name="Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"), "Base"),
    (dict(tts_provider_name="qwen", voice_preset="saved.pt"), "voice preset"),
])
def test_engines_that_cannot_use_recordings_stop_before_speech(tmp_path, values, message):
    folder = _palette(tmp_path / "palette")

    with pytest.raises(ValueError, match=message):
        _run(_config(tmp_path, voice_palette=str(folder), **values))

    assert not (tmp_path / "book").exists()


@pytest.mark.parametrize("name, content", [
    ("neutral.wav", None), ("soft.wav", b""), ("tense.wav", b"not audio"), ("soft.txt", b"  "),
    ("soft.txt", b"\xff\xfe\xfa"),
])
def test_bad_palette_files_are_named(tmp_path, name, content):
    folder = _palette(tmp_path / "palette")
    if content is None:
        (folder / name).unlink()
    else:
        (folder / name).write_bytes(content)

    with pytest.raises(ValueError, match=name.replace(".", r"\.")):
        voice_palette.check(_config(tmp_path, voice_palette=str(folder)))


def test_engine_that_needs_transcripts_names_the_missing_one(tmp_path):
    folder = _palette(tmp_path / "palette")
    (folder / "soft.txt").unlink()

    with pytest.raises(ValueError, match=r"soft\.wav"):
        voice_palette.check(_config(tmp_path, tts_provider_name="breeze", voice_palette=str(folder)))


def test_different_speaker_is_reported_and_does_not_block(tmp_path, monkeypatch, caplog):
    from audiobook_factory import voice_similarity

    class Fake:
        def __init__(self, device="cpu"):
            pass

        def embed(self, wav, sr):
            return wav

        def similarity_to(self, reference, wav, sr):
            return 0.1

        def floor(self, configured):
            return configured

        def close(self):
            pass

    monkeypatch.setattr(voice_similarity, "VoiceSimilarity", Fake)
    monkeypatch.setattr(voice_similarity, "available", lambda: True)
    folder = _palette(tmp_path / "palette", ("neutral", "soft"))

    with caplog.at_level(logging.WARNING):
        voice_palette.compare(_config(tmp_path, voice_palette=str(folder)))

    assert "soft.wav" in caplog.text and "different speaker" in caplog.text


def test_recordings_are_measured_once_and_never_downloaded_for_this(tmp_path, monkeypatch, caplog):
    from audiobook_factory import review_report, voice_similarity

    loads = []

    class Fake:
        def __init__(self, device):
            loads.append(device)

        def embed(self, wav, sr):
            return 1.0

        def similarity_to(self, reference, wav, sr):
            return 0.6

        def floor(self, configured):
            return configured

        def close(self):
            pass

    monkeypatch.setattr(voice_similarity, "VoiceSimilarity", Fake)
    monkeypatch.setattr(voice_similarity, "available", lambda: False)
    config = _config(tmp_path, voice_palette=str(_palette(tmp_path / "palette", ("neutral", "soft"))))
    with caplog.at_level(logging.WARNING):
        voice_palette.compare(config)
        assert not loads and not review_report._palette_rows(config.output_dir)
        monkeypatch.setattr(voice_similarity, "available", lambda: True)
        voice_palette.compare(config)
        voice_palette.compare(config)

    assert loads == ["cpu"] and "different speaker" not in caplog.text
    assert review_report._palette_rows(config.output_dir) == [("soft.wav", "0.60", "fine")]

    (Path(config.voice_palette) / "soft.wav").unlink()  # the narrator dropped that style
    voice_palette.compare(config)
    assert not review_report._palette_rows(config.output_dir)


def test_report_ignores_old_scores_when_the_palette_is_off(tmp_path, calls):
    from audiobook_factory import review_report

    config = _config(tmp_path, verify_chunks="off")
    chapter = ExtractedChapter(num=1, title="One", text="She walked home before dark.", sentences=[])
    pipeline.run_pipeline(config, [chapter], queue.Queue(), queue.Queue())
    scores = Path(config.output_dir) / "voice" / "palette_scores.json"
    scores.parent.mkdir(parents=True, exist_ok=True)
    scores.write_text(json.dumps({"soft.wav": {"key": "k", "score": 0.1, "floor": 0.35}}))

    report = review_report.build_report(config.output_dir)

    assert report["palette"] == [] and not any("soft.wav" in line for line in report["worst"])


def test_preview_speaks_the_neutral_recording(tmp_path, calls):
    folder = _palette(tmp_path / "palette")
    tts_preview._cleanup_preview_provider()
    try:
        assert tts_preview.preview_tts("Hello there.", _config(tmp_path, voice_palette=str(folder)))
    finally:
        tts_preview._cleanup_preview_provider()

    assert _spoken(calls) == {"Hello there.": "words of neutral"}


def test_api_rejects_folders_outside_the_server_folders(tmp_path, monkeypatch):
    from api.worker import ConfigError, prepare_config
    from ui import shared

    folder = _palette(tmp_path / "private")
    monkeypatch.setenv("ABM_OUTPUT_BASE", str(tmp_path / "output"))
    base = {"tts_provider_name": "mock"}

    for value in (str(folder), "/etc", 5):
        with pytest.raises(ConfigError):
            prepare_config({**base, "voice_palette": value})
    stored = _palette(tmp_path / "output" / "book" / "voice" / "palette")
    assert prepare_config({**base, "voice_palette": str(stored)}).voice_palette == str(stored)
    uploaded = voice_palette.from_uploads([str(folder / "neutral.wav")], shared._ui_temp_dir())
    assert prepare_config({**base, "voice_palette": uploaded}).voice_palette == uploaded


def test_cli_sets_clears_and_restores_the_palette(tmp_path):
    from headless import arguments, run_settings

    folder = _palette(tmp_path / "palette")
    parse = arguments._build_parser().parse_args
    settings: dict = {}
    run_settings._finish_settings({}, settings, parse(["--voice-palette", str(folder)]), "", False)
    assert settings["voice_palette"] == str(folder)

    resumed = {"voice_palette": str(folder)}
    run_settings._finish_settings({}, resumed, parse([]), "", False)
    assert resumed["voice_palette"] == str(folder)

    run_settings._finish_settings({}, resumed, parse(["--voice-palette", ""]), "", False)
    assert resumed["voice_palette"] == ""


def test_uploads_are_stored_per_content_and_unknown_names_reported(tmp_path):
    source = _palette(tmp_path / "upload", ("neutral",))
    (source / "loud.wav").write_bytes(b"x")
    files = [str(p) for p in sorted(source.iterdir())]

    folder = Path(voice_palette.from_uploads(files, str(tmp_path / "ui")))

    assert sorted(p.name for p in folder.iterdir()) == ["neutral.txt", "neutral.wav"]
    assert "loud.wav" in voice_palette.upload_note(files)
    assert voice_palette.upload_note(files[1:]) == ""
    assert voice_palette.from_uploads(None, str(tmp_path / "ui")) == ""


def test_ui_builds_the_palette_folder_into_the_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("ABM_SKIP_ENGINE_CHECK", "1")
    from ui import form

    source = _palette(tmp_path / "upload")
    ui = {
        "tts_provider_name": "qwen", "tts_model_name": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "voice_palette": [str(p) for p in source.iterdir()], "book_title": "Palette book",
    }

    cfg = form._build_config(ui, output_dir=str(tmp_path / "out"))

    assert (Path(cfg.voice_palette) / "soft.wav").is_file()
    assert form._voice_problem(cfg) is None


def test_book_queue_keeps_its_own_copy_of_the_recordings(tmp_path):
    from audiobook_factory import ui_queue

    source = _palette(tmp_path / "upload", ("neutral",))
    (tmp_path / "stash").mkdir()

    copied = ui_queue._stash_upload([str(source / "neutral.wav")], str(tmp_path / "stash"))

    assert copied == [str(tmp_path / "stash" / "neutral.wav")]


def test_cli_rejects_a_voice_file_while_a_palette_is_active(tmp_path):
    from headless import arguments, console, run_settings

    folder = _palette(tmp_path / "palette")
    _wav(tmp_path / "new.wav", 0.5)
    parse = arguments._build_parser().parse_args
    new = ["--voice-file", str(tmp_path / "new.wav")]

    with pytest.raises(console._CliError, match="--voice-palette"):
        run_settings._finish_settings({}, {"voice_palette": str(folder)}, parse(new), "", False)

    settings = {"voice_palette": str(folder)}
    run_settings._finish_settings({}, settings, parse([*new, "--voice-palette", ""]), "", False)
    assert settings["voice_palette"] == "" and settings["voice_file"] == str(tmp_path / "new.wav")


def test_cli_summary_names_the_palette(tmp_path, capsys):
    folder = _palette(tmp_path / "palette")
    (tmp_path / "book.txt").write_text(_TEXT, encoding="utf-8")

    import cli

    cli.main(["--book", str(tmp_path / "book.txt"), "--provider", "mock", "--output-dir", str(tmp_path / "out"),
              "--voice-palette", str(folder), "--dry-run"])

    voice = next(line for line in capsys.readouterr().out.splitlines() if "Voice:" in line)
    assert str(folder) in voice


@pytest.mark.parametrize("model", ["mini", "nano", "pico"])
def test_small_kitten_models_cannot_use_a_palette(tmp_path, model):
    folder = _palette(tmp_path / "palette")
    values = dict(tts_provider_name="kitten", voice_palette=str(folder))

    with pytest.raises(ValueError, match="built-in"):
        voice_palette.check(_config(tmp_path, tts_model_name=f"KittenML/kitten-tts-2-{model}", **values))

    voice_palette.check(_config(tmp_path, tts_model_name="KittenML/kitten-tts-2", **values))


def test_rebuild_needs_no_palette_recordings(tmp_path, calls):
    folder = _palette(tmp_path / "palette")
    config = _config(tmp_path, voice_palette=str(folder))
    _run(config)
    stored = tmp_path / "book" / "voice" / "palette"
    shutil.rmtree(stored)
    calls.clear()

    files = _run(dataclasses.replace(config, voice_palette=str(stored), redo_chunks={1: []}, para_pause=1.5))

    assert files and Path(files[0]).is_file()
    assert not calls


def test_a_palette_without_neutral_is_not_ready_in_the_ui(tmp_path, monkeypatch):
    monkeypatch.setenv("ABM_SKIP_ENGINE_CHECK", "1")
    from ui import form

    folder = _palette(tmp_path / "palette", ("soft",))

    problem = form._voice_problem(_config(tmp_path, voice_palette=str(folder)))

    assert problem and "neutral.wav" in problem


@pytest.mark.parametrize("engine, styled_change", [("qwen", True), ("mock", False)])
def test_a_new_neutral_recording_changes_styled_lines_only_where_it_is_heard(tmp_path, engine, styled_change):
    """Qwen takes the identity of every line from neutral.wav; other engines use each recording alone."""
    folder = _palette(tmp_path / "palette")
    config = _config(tmp_path, voice_palette=str(folder), tts_provider_name=engine)
    chunks = chapter_text._plan_chapter_chunks(config, ExtractedChapter(num=1, title="One", text=_TEXT, sentences=[]))[2]
    before = chapter_text._line_keys(config, chunks)
    _wav(folder / "neutral.wav", 0.7)
    after = chapter_text._line_keys(config, chunks)
    assert [old != new for old, new in zip(before, after)] == [True, styled_change, styled_change, True]


def test_a_line_that_lost_the_narrators_voice_is_said_again_from_neutral(tmp_path, calls, monkeypatch):
    from audiobook_factory.chunk_verifier import VOICE_DIFFERS, ChunkVerdict, ChunkVerifier

    folder = _palette(tmp_path / "palette")
    heard: list[str] = []

    def check(self, text, *args, **kwargs):
        heard.append(text)
        lost = text == _SOFT and heard.count(_SOFT) == 1
        return ChunkVerdict(not lost, f"{VOICE_DIFFERS} (similarity 0.31, floor 0.43)" if lost else "", float(lost))

    monkeypatch.setattr(ChunkVerifier, "check", check)
    _run(_config(tmp_path, voice_palette=str(folder), verify_chunks="duration"))

    soft = [(words, ref) for batch in calls for text, words, ref in batch if text == _SOFT]
    assert [words for words, _ in soft] == ["words of soft", "words of neutral"]
    assert soft[1][1] == (folder / "neutral.wav").read_bytes()
    assert _spoken(calls)[_ANGRY] == "words of tense"  # the next recording is not disturbed
