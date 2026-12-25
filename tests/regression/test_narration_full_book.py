"""Exercise reviewed narration through the real book pipeline with CPU mock audio."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import queue
import shutil
import subprocess
from types import SimpleNamespace

import pytest
import soundfile as sf

from audiobook_factory import chapter_pipeline, chunk_store, pipeline
from audiobook_factory import chapter_text, tts_preview
from audiobook_factory.config import AudiobookConfig, CancelToken
from audiobook_factory.gpu_pool import GPUPoolManager, ProviderPool
from audiobook_factory.narration_book import book_rows
from audiobook_factory.progress_io import read_progress_file
from audiobook_factory.text_extractor import ExtractedChapter
from tests.fixtures.mock_provider import MockTTSProvider

_REPEAT = "Lead stayed in the box."
_NEXT = "Mira locked the door."
_LAST = "The clock struck midnight."
_VOICE = Path(__file__).resolve().parents[1] / "fixtures/audio/synthetic_voice_reference.wav"
pytestmark = pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="ffmpeg and ffprobe are required for book mastering",
)


class _RecordingProvider(MockTTSProvider):
    """Record actual renders and cancel when the second chunk is requested."""

    def __init__(self, config: AudiobookConfig) -> None:
        super().__init__(config)
        self.texts: list[str] = []
        self.cancel_on: tuple[str, CancelToken] | None = None

    def _generate_synthetic_waveform(self, text, sample_rate=24000):
        if self.cancel_on and text == self.cancel_on[0]:
            self.cancel_on[1].cancel()
            raise pipeline.CancelledError()
        self.texts.append(text)
        return super()._generate_synthetic_waveform(text, sample_rate)


@pytest.fixture
def book(tmp_path, monkeypatch):
    temp_dir = tmp_path / "working"
    temp_dir.mkdir()
    monkeypatch.setattr(tts_preview, "_TEMP_DIR", temp_dir)
    monkeypatch.setattr(pipeline, "notify", lambda *args: None)
    # The synthetic provider needs no Transformers installation.
    monkeypatch.setattr("audiobook_factory.preflight.run_preflight_checks",
                        lambda **kwargs: SimpleNamespace(recommended_dtype="float32"))
    monkeypatch.setenv("ABM_SESSION_GUARD", "0")
    chapters = [
        ExtractedChapter(1, "The box", f"{_REPEAT}\n\n{_REPEAT}\n\n{_NEXT}", []),
        ExtractedChapter(2, "Midnight", _LAST, []),
    ]
    cfg = AudiobookConfig(
        book_title="Reviewed book", voice_file=str(_VOICE),
        output_dir=str(tmp_path / "out"), output_format="wav", tts_provider_name="mock",
        device="cpu", batch_size=1, verify_chunks="off", export_srt=True, export_lrc=False,
        resume_incomplete_chunks=True, retry_failed_at_end=False, max_chapter_retries=0,
        narration_script=book_rows([(chapter.num, chapter) for chapter in chapters]),
    )
    provider = _RecordingProvider(cfg)
    pool = ProviderPool(lambda device: provider, ["cpu"], "mock")
    monkeypatch.setitem(GPUPoolManager.instance()._pools, "mock", pool)
    yield cfg, chapters, provider
    pool.cleanup()


def _run(cfg, chapters, cancel=None):
    logs = queue.Queue()
    files = pipeline.run_pipeline(cfg, chapters, logs, queue.Queue(), cancel=cancel)
    return [Path(path) for path in files], "\n".join(logs.queue)


def test_interrupted_review_resumes_missing_chunks(book):
    cfg, chapters, provider = book
    cancel = CancelToken()
    provider.cancel_on = (_NEXT, cancel)
    files, logs = _run(cfg, chapters, cancel)
    assert files == [] and cancel.is_cancelled, logs
    assert provider.texts == [_REPEAT, _REPEAT]
    progress_path = Path(cfg.output_dir) / "generation_progress.json"
    saved = read_progress_file(progress_path)
    assert saved["settings"]["narration_script"] == cfg.narration_script
    assert saved["chapters"][0]["completed_chunks"] == [0, 1]

    provider.cancel_on = None
    provider.texts.clear()
    resumed = AudiobookConfig.from_dict(saved["settings"])
    files, logs = _run(resumed, chapters)
    assert len(files) == 2, logs
    assert provider.texts == [_NEXT, _LAST]
    assert [chapter["status"] for chapter in read_progress_file(progress_path)["chapters"]] == [
        "completed", "completed"
    ]


def test_combined_book_reuses_audio_for_pause_and_resynthesizes_only_edited_speech(book):
    cfg, chapters, provider = book
    cfg.single_file_mode = True
    files, logs = _run(cfg, chapters)
    assert len(files) == 1, logs
    assert provider.texts == [_REPEAT, _REPEAT, _NEXT, _LAST]
    output = files[0]
    subtitle = output.with_suffix(".srt")
    original_timing = subtitle.read_text(encoding="utf-8")
    original_frames = sf.info(output).frames

    provider.texts.clear()
    rows = [dict(row) for row in cfg.narration_script]
    rows[0]["pause_after_ms"] += 1200
    paused = replace(cfg, narration_script=rows)
    files, logs = _run(paused, chapters)
    assert files == [output], logs
    assert provider.texts == []
    assert sf.info(output).frames > original_frames
    assert subtitle.read_text(encoding="utf-8") != original_timing

    rows[1]["spoken_text"] = "Led stayed in the box."
    files, logs = _run(paused, chapters)
    assert files == [output], logs
    assert provider.texts == [rows[1]["spoken_text"]]
    captions = subtitle.read_text(encoding="utf-8")
    assert captions.count(_REPEAT) == 2
    assert rows[1]["spoken_text"] not in captions
    assert captions.index(_NEXT) < captions.index(_LAST)

    provider.texts.clear()
    classic = replace(cfg, narration_script=None)
    files, logs = _run(classic, chapters)
    assert files == [output], logs
    assert _REPEAT in provider.texts and rows[1]["spoken_text"] not in provider.texts
    progress_path = Path(cfg.output_dir) / "generation_progress.json"
    saved = read_progress_file(progress_path)
    assert saved["settings"]["narration_script"] is None
    assert all("narration_key" not in chapter for chapter in saved["chapters"])


def test_subset_reselects_cached_take_and_retains_rest_of_script(book):
    cfg, chapters, provider = book
    cfg.narration_script[1].update(takes=2)
    cfg.narration_script[-1]["spoken_text"] = "It was midnight."
    files, logs = _run(cfg, chapters)
    assert len(files) == 2, logs
    assert provider.texts == [_REPEAT] * 3 + [_NEXT, "It was midnight."]

    provider.texts.clear()
    cfg.narration_script = cfg.narration_script[:3]
    cfg.narration_script[1]["take"] = 2
    files, logs = _run(cfg, chapters[:1])
    assert len(files) == 1, logs
    assert not provider.texts
    saved = read_progress_file(Path(cfg.output_dir) / "generation_progress.json")
    assert saved["settings"]["narration_script"][-1]["spoken_text"] == "It was midnight."
    assert saved["settings"]["narration_script"][1]["take"] == 2

    cfg.narration_script[1]["spoken_text"] = "Led stayed in the box."
    files, logs = _run(cfg, chapters[:1])
    assert len(files) == 1, logs
    assert provider.texts == ["Led stayed in the box."] * 2


def test_secondary_split_keeps_one_subtitle_per_source_row(book, monkeypatch):
    cfg, chapters, provider = book
    monkeypatch.setattr("audiobook_factory.chapter_pipeline._chunk",
                        lambda text, limit: ["Mira", "locked the door."] if text == _NEXT else [text])
    files, logs = _run(cfg, chapters[:1])
    assert len(files) == 1, logs
    # Workers can synthesize long pieces first. Only assembly is ordered.
    assert sorted(provider.texts) == sorted([_REPEAT, _REPEAT, "Mira", "locked the door."])
    captions = files[0].with_suffix(".srt").read_text(encoding="utf-8")
    assert captions.count(_NEXT) == 1
    assert captions.count("-->") == 3


@pytest.mark.parametrize("fmt", ["mp3", "m4b"])
def test_encoded_review_has_narrator_chapters_and_matching_subtitles(book, fmt):
    cfg, chapters, provider = book
    cfg.output_format = fmt
    cfg.narrator = "One Reader"
    cfg.single_file_mode = True
    cfg.narration_script[1]["spoken_text"] = "Led stayed in the box."
    files, logs = _run(cfg, chapters)
    assert len(files) == 1, logs
    assert "Led stayed in the box." in provider.texts
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_chapters", "-show_format", "-of", "json", files[0],
    ]))
    tags = probe["format"]["tags"]
    assert tags["composer"] == cfg.narrator and tags["title"] == cfg.book_title
    assert [c["tags"]["title"] for c in probe["chapters"]] == [c.title for c in chapters]
    captions = files[0].with_suffix(".srt").read_text(encoding="utf-8").strip().split("\n\n")
    assert [cue.splitlines()[-1] for cue in captions] == [_REPEAT, _REPEAT, _NEXT, _LAST]
    start = captions[-1].splitlines()[1].split()[0]
    hours, minutes, seconds = start.replace(",", ".").split(":")
    cue_time = 3600 * int(hours) + 60 * int(minutes) + float(seconds)
    assert cue_time == pytest.approx(float(probe["chapters"][1]["start_time"]), abs=0.001)


def test_missing_reference_allows_remaster_but_never_replays_changed_take(book, tmp_path):
    cfg, chapters, provider = book
    cfg.narration_script[1]["takes"] = 2
    files, logs = _run(cfg, chapters[:1])
    assert len(files) == 1, logs
    files[0].unlink()
    provider.texts.clear()
    remake = replace(cfg, voice_file=str(tmp_path / "gone.wav"), redo_chunks={1: []})
    rebuilt, logs = _run(remake, chapters[:1])
    assert rebuilt == files and files[0].is_file(), logs
    assert not provider.texts
    files[0].unlink()
    candidates = Path(pipeline._chapter_temp_dir(cfg, 1)) / "narration_takes" / "1"
    cached = {p: p.read_bytes() for p in candidates.glob("*.wav")}
    assert len(cached) == 2
    remake.narration_script[1]["spoken_text"] = "This line is different."
    _run(remake, chapters[:1])
    assert not files[0].exists()
    assert not provider.texts
    assert all(p.read_bytes() == data for p, data in cached.items())


def test_partly_reviewed_book_resumes_without_respeaking_or_losing_rows(book):
    cfg, chapters, provider = book
    rows, cfg.narration_script = cfg.narration_script, None
    _run(cfg, chapters)
    provider.texts.clear()
    rows[-1]["spoken_text"] = "It was midnight."
    files, logs = _run(replace(cfg, narration_script=rows[-1:]), chapters[1:])
    assert len(files) == 1 and provider.texts == ["It was midnight."], logs

    provider.texts.clear()
    progress_path = Path(cfg.output_dir) / "generation_progress.json"
    resumed = AudiobookConfig.from_dict(read_progress_file(progress_path)["settings"])
    files, logs = _run(resumed, chapters)
    assert len(files) == 2 and provider.texts == [], logs

    # Classic work on another chapter must not drop the reviewed one.
    _run(replace(cfg, redo_chapters=[1]), chapters[:1])
    assert read_progress_file(progress_path)["settings"]["narration_script"] == rows[-1:]


def test_interrupted_redo_does_not_resume_with_old_takes(book):
    cfg, chapters, provider = book
    cfg.narration_script[2]["takes"] = 2
    _run(cfg, chapters[:1])
    cancel = CancelToken()
    provider.cancel_on = (_NEXT, cancel)
    _run(replace(cfg, redo_chapters=[1]), chapters[:1], cancel)
    provider.cancel_on = None
    provider.texts.clear()
    files, logs = _run(cfg, chapters[:1])
    assert len(files) == 1, logs
    assert provider.texts == [_NEXT, _NEXT]


def test_flags_survive_an_interrupted_chapter(book, monkeypatch):
    cfg, chapters, provider = book
    render = chapter_pipeline.run_chapter_pipeline

    def flag_first(*args, chunk_flagged_cb, **kwargs):
        chunk_flagged_cb(0, "too short")
        return render(*args, chunk_flagged_cb=chunk_flagged_cb, **kwargs)

    monkeypatch.setattr(chapter_pipeline, "run_chapter_pipeline", flag_first)
    cancel = CancelToken()
    provider.cancel_on = (_NEXT, cancel)
    _run(cfg, chapters[:1], cancel)
    progress_path = Path(cfg.output_dir) / "generation_progress.json"
    flags = read_progress_file(progress_path)["chapters"][0].get("flagged_chunks")
    assert [(f["chunk"], f["reason"]) for f in flags or []] == [(0, "too short")]

    monkeypatch.setattr(chapter_pipeline, "run_chapter_pipeline", render)
    provider.cancel_on = None
    files, logs = _run(cfg, chapters[:1])
    assert len(files) == 1, logs
    assert read_progress_file(progress_path)["chapters"][0]["flagged_chunks"] == flags


def test_edited_chunk_keeps_the_reviewed_style(book, monkeypatch):
    cfg, chapters, _ = book
    cfg.narration_script[1]["style"] = "soft"
    for module in (pipeline, chapter_text):
        monkeypatch.setattr(module, "_directed_styles", lambda config, chunks: [c.style for c in chunks])
    _run(cfg, chapters[:1])
    spoken = {}
    share = chapter_pipeline._WorkShare

    def capture(*args, **kwargs):
        spoken["share"] = share(*args, **kwargs)
        return spoken["share"]

    monkeypatch.setattr(chapter_pipeline, "_WorkShare", capture)
    progress = str(Path(cfg.output_dir) / "generation_progress.json")
    chunk_store.save_edit(progress, 1, 1, _REPEAT, "My own words.", max_len=cfg.max_len, pause=cfg.pause)
    _run(replace(cfg, redo_chunks={1: [1]}), chapters[:1])
    assert spoken["share"].styles[1] == "soft"
