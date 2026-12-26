"""Short preview chapters are spoken together and still end up as separate chapters."""
from __future__ import annotations

import dataclasses
import os
import queue
import threading
import time

import numpy as np
import pytest
import soundfile as sf

from audiobook_factory import chunk_store, pipeline
from audiobook_factory.config import AudiobookConfig
from audiobook_factory.progress_io import read_progress_file
from audiobook_factory.text_extractor import ExtractedChapter
from tests.fixtures.mock_provider import MockTTSProvider

_LINES = {
    1: ["The rain fell on the quiet town all night long.", "Nobody was out."],
    2: ["Morning came slowly over the hills and the river."],
    3: ["A door closed somewhere below.", "Then the house was still.", "She waited for a while."],
}


@pytest.fixture
def batches(monkeypatch):
    """The texts of every engine call."""
    made: list[list[str]] = []
    batch, single = MockTTSProvider.synthesize_batch, MockTTSProvider.synthesize

    def synthesize_batch(self, texts, voice_ref, **kw):
        made.append(list(texts))
        return batch(self, texts, voice_ref, **kw)

    def synthesize(self, text, voice_ref, out_path=None, **kw):
        made.append([text])
        return single(self, text, voice_ref, out_path, **kw)

    monkeypatch.setattr(MockTTSProvider, "synthesize_batch", synthesize_batch)
    monkeypatch.setattr(MockTTSProvider, "synthesize", synthesize)
    return made


def _config(folder, **kwargs) -> AudiobookConfig:
    values = dict(tts_provider_name="mock", output_dir=str(folder), output_format="wav", pack_sentences=False,
                  batch_size=8, verify_chunks="off", speak_together=True, max_chapter_retries=0,
                  retry_failed_at_end=False)
    return AudiobookConfig(**{**values, **kwargs})


def _chapters(lines=None) -> list[ExtractedChapter]:
    return [ExtractedChapter(num=n, title=f"Part {n}", text="\n\n".join(text), sentences=[])
            for n, text in (lines or _LINES).items()]


def _run(config, chapters=None, cancel=None) -> list[str]:
    return pipeline.run_pipeline(config, chapters or _chapters(), queue.Queue(), queue.Queue(), cancel)


def _seconds(files: list[str]) -> list[float]:
    return [round(sf.info(f).duration, 3) for f in files]


def _entries(folder) -> dict[int, dict]:
    return {e["num"]: e for e in read_progress_file(os.path.join(folder, "generation_progress.json"))["chapters"]}


def test_lines_of_all_chapters_share_one_batch(tmp_path, batches):
    files = _run(_config(tmp_path / "book"))

    assert [sorted(b) for b in batches] == [sorted(sum(_LINES.values(), []))]
    assert [os.path.basename(f) for f in files] == [f"Chapter {n} - Part {n}.wav" for n in _LINES]
    entries = _entries(tmp_path / "book")
    assert {e["status"] for e in entries.values()} == {"completed"}


def test_each_chapter_is_as_long_as_when_spoken_alone(tmp_path):
    together = _run(_config(tmp_path / "a"))
    alone = _run(_config(tmp_path / "b", speak_together=False))
    assert _seconds(together) == _seconds(alone)
    assert len(set(_seconds(together))) == 3


def test_an_ordinary_book_is_spoken_chapter_by_chapter(tmp_path, batches):
    _run(_config(tmp_path / "book", speak_together=False))
    assert sorted(map(sorted, batches)) == sorted(map(sorted, _LINES.values()))


def test_nothing_is_left_beside_the_chunks(tmp_path):
    _run(_config(tmp_path / "book"))
    left = [name for _, dirs, _ in os.walk(tmp_path / "book") for name in dirs]
    assert not [name for name in left if name.startswith("together_")]


def test_a_finished_preview_is_reused_and_one_changed_chapter_speaks_alone(tmp_path, batches):
    folder = tmp_path / "book"
    _run(_config(folder))
    progress = os.path.join(folder, "generation_progress.json")

    def _again():
        for n in _LINES:
            pipeline.update_chapter_status(progress, n, "pending")
        batches.clear()

    _again()
    assert len(_run(_config(folder))) == 3 and batches == []
    _again()
    changed = {**_LINES, 2: ["Evening came slowly over the hills."]}
    assert len(_run(_config(folder), _chapters(changed))) == 3
    assert batches == [["Evening came slowly over the hills."]]


def test_keeping_no_chunks_from_earlier_runs_still_speaks_every_line_once(tmp_path, batches):
    files = _run(_config(tmp_path / "book", resume_incomplete_chunks=False))
    assert len(files) == 3
    assert len(sum(batches, [])) == 6


def test_a_chapter_without_text_does_not_hold_up_the_others(tmp_path, batches):
    files = _run(_config(tmp_path / "book"), _chapters({**_LINES, 4: [""]}))
    assert len(files) == 3
    assert len(batches) == 1


def test_a_failed_shared_pass_falls_back_to_each_chapter(tmp_path, monkeypatch, batches):
    tried: list[int] = []

    def _broken(**kwargs):
        tried.append(len(kwargs["sentences"]))
        raise RuntimeError("engine fell over")

    monkeypatch.setattr("audiobook_factory.shared_speech.run_chapter_pipeline", _broken)
    files = _run(_config(tmp_path / "book"))
    assert tried == [6]
    assert len(files) == 3
    assert sorted(map(sorted, batches)) == sorted(map(sorted, _LINES.values()))


def test_lines_spoken_before_a_failure_are_not_spoken_again(tmp_path, monkeypatch):
    spoken: list[str] = []
    failed = threading.Event()
    batch = MockTTSProvider.synthesize_batch

    def _fails_once(self, texts, voice_ref, **kw):
        if spoken and not failed.is_set():
            failed.set()
            raise RuntimeError("out of luck")
        spoken.extend(texts)
        return batch(self, texts, voice_ref, **kw)

    monkeypatch.setattr(MockTTSProvider, "synthesize_batch", _fails_once)
    files = _run(_config(tmp_path / "book", batch_size=2))
    assert failed.is_set() and len(files) == 3
    assert sorted(spoken) == sorted(sum(_LINES.values(), []))


def test_flags_land_on_the_line_of_the_right_chapter(tmp_path, monkeypatch):
    from audiobook_factory.chunk_verifier import ChunkVerdict, ChunkVerifier

    bad = _LINES[3][1]
    monkeypatch.setattr(ChunkVerifier, "check", lambda self, text, *a, **k: ChunkVerdict(
        text != bad, "sounds wrong" if text == bad else "", 1.0 if text == bad else 0.0))
    _run(_config(tmp_path / "book", verify_chunks="duration", verify_max_retries=0))

    flags = {n: e.get("flagged_chunks") or [] for n, e in _entries(tmp_path / "book").items()}
    assert flags[1] == flags[2] == []
    assert [(f["chunk"], f["text"]) for f in flags[3]] == [(1, bad)]


def test_cancelling_ends_every_waiting_chapter(tmp_path, monkeypatch):
    cancel = pipeline.CancelToken()
    batch = MockTTSProvider.synthesize_batch

    def _cancels(self, texts, voice_ref, **kw):
        cancel.cancel()
        return batch(self, texts, voice_ref, **kw)

    monkeypatch.setattr(MockTTSProvider, "synthesize_batch", _cancels)
    done: list[list[str]] = []
    run = threading.Thread(target=lambda: done.append(_run(_config(tmp_path / "book"), cancel=cancel)), daemon=True)
    run.start()
    run.join(timeout=60)
    assert done == [[]]
    # What was already spoken is kept for the next run.
    assert any(chunk_store.is_chunk_file(name, 3) for _, _, names in os.walk(tmp_path / "book") for name in names)


def test_two_gpus_share_the_lines_of_all_chapters(tmp_path, monkeypatch):
    from audiobook_factory.gpu_pool import GPUPoolManager, ProviderPool

    spoken: dict[str, list[str]] = {"dev0": [], "dev1": []}
    batch = MockTTSProvider.synthesize_batch

    def _noted(self, texts, voice_ref, **kw):
        spoken[self.device].extend(texts)
        time.sleep(0.2)
        return batch(self, texts, voice_ref, **kw)

    monkeypatch.setattr(MockTTSProvider, "synthesize_batch", _noted)
    config = _config(tmp_path / "book", batch_size=3)
    manager = GPUPoolManager.instance()
    before = manager._pools.get("mock")
    manager._pools["mock"] = ProviderPool(lambda dev: MockTTSProvider(config, device=dev), list(spoken), "mock")
    try:
        assert len(_run(config)) == 3
    finally:
        manager._pools.pop("mock", None)
        if before is not None:
            manager._pools["mock"] = before
    assert [len(lines) for lines in spoken.values()] == [3, 3]


def test_reviewed_lines_keep_their_words_and_their_recording(tmp_path, monkeypatch):
    from audiobook_factory.narration_book import book_rows

    folder = tmp_path / "voices"
    folder.mkdir()
    for i, style in enumerate(("neutral", "soft")):
        sf.write(folder / f"{style}.wav", np.full(24000, 0.1 + 0.1 * i, dtype=np.float32), 24000)
        (folder / f"{style}.txt").write_text(f"words of {style}", encoding="utf-8")
    rows = book_rows([(c.num, c) for c in _chapters()])
    soft = _LINES[3][2]
    for row in rows:
        row["style"] = "soft" if row["text"] == soft else "neutral"
        if row["text"] == _LINES[2][0]:
            row["spoken_text"] = "Dawn came."
    made: list[tuple[str, list[str]]] = []
    batch = MockTTSProvider.synthesize_batch

    def _noted(self, texts, voice_ref, **kw):
        made.append((self.config.voice_transcript, sorted(texts)))
        return batch(self, texts, voice_ref, **kw)

    monkeypatch.setattr(MockTTSProvider, "synthesize_batch", _noted)
    files = _run(_config(tmp_path / "book", voice_palette=str(folder), narration_script=rows))
    assert len(files) == 3
    assert sorted(made) == [
        ("words of neutral", sorted([*_LINES[1], "Dawn came.", *_LINES[3][:2]])), ("words of soft", [soft])]


def test_preview_settings_ask_for_it_and_books_do_not():
    from audiobook_factory.preview_passages import preview_config

    assert AudiobookConfig().speak_together is False
    assert preview_config(AudiobookConfig(output_dir="x"), None).speak_together is True
    with pytest.raises(ValueError, match="speak_together"):
        pipeline._validate_config(dataclasses.replace(AudiobookConfig(), speak_together="yes"))
