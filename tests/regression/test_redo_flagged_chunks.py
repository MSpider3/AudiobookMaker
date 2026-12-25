"""
test_redo_flagged_chunks.py
===========================
A chapter that finishes with chunks flagged by verification keeps its chunk
cache, and ``redo_flagged`` re-synthesizes only those chunks, re-masters the
chapter from the cache and rewrites it. A chapter without flags is pruned as
before; a missing or stale cache is reported instead of redoing the whole
chapter. CPU only: mock provider, duration verifier.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import sys
import tempfile

import numpy as np
import pytest
import soundfile as sf

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from audiobook_factory import pipeline as pipeline_module
from audiobook_factory import chapter_text
from audiobook_factory.chapter_pipeline import _expand_chunks
from audiobook_factory.gpu_pool import GPUPoolManager, ProviderPool
from audiobook_factory.pipeline import AudiobookConfig, run_pipeline
from audiobook_factory.text_extractor import ExtractedChapter
from tests.fixtures.mock_provider import MockTTSProvider

_VOICE = os.path.join(_ROOT, "tests", "fixtures", "audio", "synthetic_voice_reference.wav")
_BAD = "zanzibar"
_TEXT = "\n\n".join([
    "The first paragraph is calm and entirely ordinary.",
    f"The second paragraph mentions {_BAD} and runs far too long.",
    "The third paragraph closes the chapter quietly.",
])
# One paragraph, mostly Latin: plan_chunks packs the two Han sentences under the
# paragraph's limit, and the chapter pipeline splits that chunk again under the
# lower limit of Han text, so it has one chunk more than the plan.
_HAN = "我们在海边的小镇上度过了一个安静的夏天" * 2 + "。"
_MIXED = (
    "The harbour lay quiet under a grey sky while the fishermen mended their nets by the old pier. "
    "Nobody on the quay expected a letter from the lighthouse keeper before the winter storms came. "
    + _HAN + _HAN
)


class _BadMarkerProvider(MockTTSProvider):
    """Runs eight times too long on any text containing ``_BAD`` while ``broken``; records every text."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.broken = True
        self.texts: list[str] = []

    def _generate_synthetic_waveform(self, text, sample_rate=24000):
        signal, duration = super()._generate_synthetic_waveform(text, sample_rate)
        if self.broken and _BAD in text:
            return np.tile(signal, 8), duration * 8
        return signal, duration

    def synthesize(self, text, voice_ref, out_path=None, *, return_bytes=False):
        self.texts.append(text)
        return super().synthesize(text, voice_ref, out_path, return_bytes=return_bytes)

    def synthesize_batch(self, texts, voice_ref, *, return_bytes=True):
        self.texts.extend(texts)
        return super().synthesize_batch(texts, voice_ref, return_bytes=return_bytes)


def _config(out_dir: str, **overrides) -> AudiobookConfig:
    settings = dict(
        book_title="FlagBook",
        voice_file=_VOICE,
        output_dir=out_dir,
        output_format="wav",
        tts_provider_name="mock",
        export_lrc=False,
        max_chapter_retries=0,
        retry_failed_at_end=False,
        verify_chunks="duration",
        verify_max_retries=1,
    )
    settings.update(overrides)
    return AudiobookConfig(**settings)


def _chapter(num: int, text: str | None = None) -> ExtractedChapter:
    text = text or (
        f"This is the opening line of part {num}. It is followed by a second sentence.\n\n"
        f"A new paragraph begins here in part {num}. And it ends with this one."
    )
    return ExtractedChapter(num=num, title=f"Part {num}", text=text, sentences=[])


def _run(cfg: AudiobookConfig, chapters: list[ExtractedChapter]) -> tuple[list[str], list[str]]:
    log_q: queue.Queue = queue.Queue()
    files = run_pipeline(cfg, chapters, log_q, queue.Queue())
    logs = []
    while not log_q.empty():
        logs.append(log_q.get())
    return files, logs


def _install_provider(cfg: AudiobookConfig) -> _BadMarkerProvider:
    pool = ProviderPool(lambda dev: _BadMarkerProvider(cfg, device=dev), ["cpu"], "mock")
    GPUPoolManager.instance()._pools["mock"] = pool
    return pool.get_provider_for_device("cpu")


def _progress(out_dir: str) -> dict:
    with open(os.path.join(out_dir, "generation_progress.json"), encoding="utf-8") as fh:
        return json.load(fh)


def _cache_dir(out_dir: str, num: int = 1) -> str:
    return os.path.join(out_dir, ".temp_chunks", f"abm_ch{num:03d}")


def _flagged_run(td: str) -> tuple[_BadMarkerProvider, list[str]]:
    """First run: chunk 1 of chapter 1 fails verification and is kept."""
    provider = _install_provider(_config(td))
    files, _ = _run(_config(td), [_chapter(1, _TEXT)])
    assert len(files) == 1
    provider.broken = False
    provider.texts.clear()
    return provider, files


@pytest.fixture(autouse=True)
def _fresh_pool():
    GPUPoolManager.instance().shutdown()
    yield
    GPUPoolManager.instance().shutdown()


class TestChunkCacheKept:

    def test_flagged_chapter_keeps_its_chunk_cache(self):
        with tempfile.TemporaryDirectory() as td:
            _flagged_run(td)
            entry = _progress(td)["chapters"][0]
            assert entry["status"] == "completed"
            assert [item["chunk"] for item in entry["flagged_chunks"]] == [1]
            assert _BAD in entry["flagged_chunks"][0]["text"]
            assert sorted(os.listdir(_cache_dir(td))) == [
                "chunk_cache.key", "chunk_cache_novoice.key", "chunk_ch_1_0.flac", "chunk_ch_1_1.flac", "chunk_ch_1_2.flac",
            ]

    def test_chapter_without_flags_keeps_its_chunks(self):
        # Changed with the chunk editor: chunks are always kept (as FLAC) until "Finish book".
        with tempfile.TemporaryDirectory() as td:
            _install_provider(_config(td))
            files, _ = _run(_config(td), [_chapter(1)])
            assert len(files) == 1
            assert _progress(td)["chapters"][0]["flagged_chunks"] == []
            kept = sorted(os.listdir(_cache_dir(td)))
            assert "chunk_cache.key" in kept and any(name.endswith(".flac") for name in kept)
            assert not any(name.endswith((".part", ".wav")) for name in kept)


class TestRedoFlagged:

    def test_only_the_flagged_chunk_is_resynthesized(self):
        with tempfile.TemporaryDirectory() as td:
            provider, files = _flagged_run(td)
            before = sf.info(files[0]).duration

            redone, logs = _run(_config(td, redo_flagged=True), [_chapter(1, _TEXT)])

            assert redone == files
            assert len(provider.texts) == 1 and _BAD in provider.texts[0]
            assert sf.info(redone[0]).duration < before, "the long take must be replaced"
            entry = _progress(td)["chapters"][0]
            assert entry["status"] == "completed" and entry["flagged_chunks"] == []
            assert os.path.exists(_cache_dir(td)), "chunks are kept for the chunk editor, flags or not"
            assert any("Re-synthesizing flagged chunk(s) [1]" in line for line in logs)

    def test_redo_flagged_is_not_saved_to_the_progress_file(self):
        with tempfile.TemporaryDirectory() as td:
            _flagged_run(td)
            _run(_config(td, redo_flagged=True), [_chapter(1, _TEXT)])
            assert _progress(td)["settings"]["redo_flagged"] is False

    def test_chunk_that_still_fails_stays_flagged_and_cached(self):
        with tempfile.TemporaryDirectory() as td:
            provider, _ = _flagged_run(td)
            provider.broken = True
            _run(_config(td, redo_flagged=True), [_chapter(1, _TEXT)])
            assert all(_BAD in text for text in provider.texts) and provider.texts
            assert [item["chunk"] for item in _progress(td)["chapters"][0]["flagged_chunks"]] == [1]
            assert os.path.exists(os.path.join(_cache_dir(td), "chunk_ch_1_0.flac"))

    def test_redo_resumes_even_when_chunk_resume_is_off(self):
        with tempfile.TemporaryDirectory() as td:
            provider = _install_provider(_config(td, resume_incomplete_chunks=False))
            _run(_config(td, resume_incomplete_chunks=False), [_chapter(1, _TEXT)])
            provider.broken = False
            provider.texts.clear()
            _run(_config(td, resume_incomplete_chunks=False, redo_flagged=True), [_chapter(1, _TEXT)])
            assert len(provider.texts) == 1 and _BAD in provider.texts[0]
            assert _progress(td)["chapters"][0]["flagged_chunks"] == []

    def test_chapters_without_flags_are_skipped(self):
        with tempfile.TemporaryDirectory() as td:
            provider = _install_provider(_config(td))
            _run(_config(td), [_chapter(1, _TEXT), _chapter(2)])
            provider.broken = False
            provider.texts.clear()
            _, logs = _run(_config(td, redo_flagged=True), [_chapter(1, _TEXT), _chapter(2)])
            assert len(provider.texts) == 1
            assert sum("Already completed" in line for line in logs) == 1


class TestRedoUnavailable:

    def test_missing_cache_is_reported_and_nothing_is_redone(self):
        with tempfile.TemporaryDirectory() as td:
            provider, files = _flagged_run(td)
            shutil.rmtree(_cache_dir(td))
            redone, logs = _run(_config(td, redo_flagged=True), [_chapter(1, _TEXT)])
            assert provider.texts == [], "the whole chapter must not be redone"
            assert redone == files
            assert any("chunk cache is gone" in line and "--redo 1" in line for line in logs)
            assert [item["chunk"] for item in _progress(td)["chapters"][0]["flagged_chunks"]] == [1]

    def test_changed_settings_are_reported_and_nothing_is_redone(self):
        with tempfile.TemporaryDirectory() as td:
            provider, _ = _flagged_run(td)
            _, logs = _run(_config(td, redo_flagged=True, temperature=0.9), [_chapter(1, _TEXT)])
            assert provider.texts == []
            assert any("settings changed" in line for line in logs)


class TestMixedScript:

    def test_flag_indices_follow_the_chapter_pipeline_split(self, tmp_path):
        cfg = _config(str(tmp_path), max_len=200)
        chapter = _chapter(1, _MIXED)
        tts_jobs = [c.text for c in chapter_text._plan_chapter_chunks(cfg, chapter)[2]]
        chunks = _expand_chunks(tts_jobs, cfg.max_len, cfg.pause)[0]
        assert len(chunks) > len(tts_jobs), "precondition: the chapter pipeline splits a mixed-script job again"

        cache = _cache_dir(str(tmp_path))
        os.makedirs(cache)
        with open(os.path.join(cache, "chunk_cache.key"), "w", encoding="utf-8") as fh:
            fh.write(chapter_text._chunk_cache_fingerprint(cfg, tts_jobs))
        last = len(chunks) - 1
        for i in range(last):
            sf.write(os.path.join(cache, f"chunk_ch_1_{i}.wav"), np.full(24000, 0.1, dtype=np.float32), 24000)

        assert pipeline_module._flagged_redo_problem(cfg, chapter, 1, [last]) is None
        os.remove(os.path.join(cache, "chunk_ch_1_0.wav"))
        assert pipeline_module._flagged_redo_problem(cfg, chapter, 1, [last]) == "1 cached chunk(s) are missing"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not available")
class TestSingleFile:

    @staticmethod
    def _flagged_book(td: str) -> tuple[AudiobookConfig, _BadMarkerProvider, list[ExtractedChapter], list[str]]:
        cfg = _config(td, single_file_mode=True, output_format="mp3")
        provider = _install_provider(cfg)
        chapters = [_chapter(1, _TEXT), _chapter(2)]
        first, _ = _run(cfg, chapters)
        assert len(first) == 1
        provider.texts.clear()
        return cfg, provider, chapters, first

    def test_up_to_date_book_with_kept_chapter_files_is_not_rebuilt(self):
        with tempfile.TemporaryDirectory() as td:
            cfg, provider, chapters, first = self._flagged_book(td)
            book_mtime = os.path.getmtime(first[0])
            second, logs = _run(cfg, chapters)
            assert second == first and provider.texts == []
            assert os.path.getmtime(first[0]) == book_mtime, "the book must not be re-encoded"
            assert any("Already complete:" in line for line in logs)
            assert any("1 chunk(s) are flagged" in line and "--redo-flagged" in line for line in logs)

    def test_book_older_than_a_chapter_file_is_combined_again(self):
        with tempfile.TemporaryDirectory() as td:
            cfg, provider, chapters, first = self._flagged_book(td)
            newer = os.path.getmtime(first[0]) + 10
            chapter_file = next(os.path.join(td, f) for f in os.listdir(td) if f.startswith("Chapter 1 "))
            os.utime(chapter_file, (newer, newer))
            second, logs = _run(cfg, chapters)
            assert second == first and provider.texts == []
            assert any("Combined file created" in line for line in logs)
            assert not any("Already complete:" in line for line in logs)

    def test_combined_book_is_rebuilt_with_the_redone_chapter(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = _config(td, single_file_mode=True, output_format="mp3")
            provider = _install_provider(cfg)
            chapters = [_chapter(1, _TEXT), _chapter(2)]
            first, logs = _run(cfg, chapters)
            assert len(first) == 1
            assert any("Chapter files kept" in line for line in logs)
            assert [f for f in os.listdir(td) if f.startswith("Chapter ")], "kept to rebuild the book later"

            provider.broken = False
            provider.texts.clear()
            second, logs = _run(_config(td, single_file_mode=True, output_format="mp3", redo_flagged=True), chapters)
            assert second == first
            assert len(provider.texts) == 1 and _BAD in provider.texts[0]
            assert any("Combined file created" in line for line in logs)
            assert not [f for f in os.listdir(td) if f.startswith("Chapter ")], "no flags left, chapter files go"

    def test_redo_without_chapter_files_or_chunks_does_not_resynthesize_the_book(self):
        """rev-c: chunks deleted ("Finish book", archive without chunks) and chapter files gone:
        the redo used to re-synthesize every chapter of the combined book."""
        with tempfile.TemporaryDirectory() as td:
            cfg, provider, chapters, first = self._flagged_book(td)
            for name in os.listdir(td):
                if name.startswith("Chapter "):
                    os.remove(os.path.join(td, name))
            shutil.rmtree(os.path.join(td, ".temp_chunks"))
            book_mtime = os.path.getmtime(first[0])
            provider.broken = False

            second, logs = _run(_config(td, single_file_mode=True, output_format="mp3", redo_flagged=True), chapters)

            assert provider.texts == [], "no chapter may be synthesized again"
            assert second == first and os.path.getmtime(first[0]) == book_mtime
            assert any("Can't remake chunks" in line and "1, 2" in line for line in logs)
