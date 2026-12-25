"""
test_sampler.py
===============
CPU-only tests of the Sampler tab's logic (no Gradio, no models): what is read
and with what, and that a running book refuses the sample.
"""

from __future__ import annotations

import os
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import ui_sampler
from audiobook_factory.chunk_verifier import expected_seconds
from audiobook_factory.engine_trial import TrialRefused, TrialVariant

_BOOK = ("The old lighthouse keeper climbed the stairs every evening. " * 10 + "\n\n") * 60
_CURRENT = TrialVariant("qwen", "current", {"temperature": 0.3})


class _Guard:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_book_start_is_about_two_minutes_with_the_current_settings():
    text, items = ui_sampler.plan_sample(ui_sampler.MODE_BOOK, _BOOK, ["higgs"], _CURRENT)
    assert 120 <= expected_seconds(text) <= 180 and items == [_CURRENT]


def test_engine_mode_reads_one_paragraph_in_each_engine_by_name():
    text, items = ui_sampler.plan_sample(ui_sampler.MODE_ENGINES, _BOOK, ["qwen", "higgs", "qwen"], _CURRENT)
    assert items == ["qwen", "higgs"] and "\n" not in text and text.startswith("The old lighthouse")


def test_engine_mode_needs_an_engine():
    with pytest.raises(ValueError):
        ui_sampler.plan_sample(ui_sampler.MODE_ENGINES, _BOOK, [], _CURRENT)


def test_run_sample_passes_the_planned_items_to_the_trial_inside_the_guard():
    seen = {}

    def trial(items, voice, transcript, text, out, language, device, log=None):
        seen.update(items=items, text=text)
        return []

    ui_sampler.run_sample(ui_sampler.MODE_ENGINES, _BOOK, ["qwen"], _CURRENT, "v.wav", "", "out",
                          trial=trial, guard=_Guard)
    assert seen["items"] == ["qwen"]


def test_sample_is_refused_while_a_book_generates(monkeypatch):
    import audiobook_factory.gpu_pool as gpu_pool

    class Busy:
        def busy_providers(self):
            return ["qwen"]

    monkeypatch.setattr(gpu_pool.GPUPoolManager, "instance", classmethod(lambda cls: Busy()))
    with pytest.raises(TrialRefused):
        ui_sampler.run_sample(ui_sampler.MODE_BOOK, _BOOK, [], _CURRENT, "v.wav", "", "out",
                              trial=lambda *a, **k: pytest.fail("trial must not run"))


# ── Takes go through Test Voice (rev-c): with the API backend up (run.sh and
# the notebooks start it) the tab used to refuse every trial.

def _wav_bytes() -> bytes:
    import io

    import numpy as np
    import soundfile as sf

    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(2400, dtype="float32"), 24000, format="WAV")
    return buffer.getvalue()


def test_preview_trial_keeps_the_book_settings_and_adds_the_take_overrides(tmp_path):
    from audiobook_factory.config import AudiobookConfig

    cfg = AudiobookConfig(tts_provider_name="qwen", tts_model_name="Qwen/Qwen3-TTS-12Hz-0.6B-Base",
                          tts_options={"keep": 1, "cfg": 2.0})
    seen, released = [], []

    def synthesize(take_cfg, text):
        seen.append(take_cfg)
        if take_cfg.temperature == 0.9:
            raise RuntimeError("engine fell over")
        return _wav_bytes()

    trial = ui_sampler.preview_trial(synthesize, cfg, lambda: released.append(True))
    results = trial([TrialVariant("qwen", "a", {"temperature": 0.2, "tts_options": {"cfg": 3.0}}),
                     TrialVariant("qwen", "b", {"temperature": 0.9})],
                    "v.wav", "", "Some text.", str(tmp_path / "out"), "English", "cuda:0")

    assert seen[0].tts_model_name == cfg.tts_model_name and seen[0].temperature == 0.2
    assert seen[0].tts_options == {"keep": 1, "cfg": 3.0}
    assert results[0].ok and os.path.isfile(results[0].wav_path) and results[0].audio_seconds == 0.1
    assert not results[1].ok and "fell over" in results[1].error
    assert released == [True], "the local preview model is freed before scoring"


class _App:
    def __init__(self, healthy, tasks=None, fail=False):
        self.healthy, self.tasks, self.fail = healthy, tasks or [], fail

    def is_api_healthy(self):
        return self.healthy

    def _api_request(self, method, path, **kwargs):
        if self.fail:
            raise OSError("down")
        tasks = self.tasks

        class R:
            status_code = 200

            def json(self):
                return {"tasks": tasks}
        return R()


def test_backend_up_and_idle_allows_the_trial():
    assert ui_sampler.backend_problem(_App(False)) == ""
    assert ui_sampler.backend_problem(_App(True, [{"status": "completed"}])) == ""


def test_backend_generating_or_unreadable_refuses_the_trial():
    assert "generating" in ui_sampler.backend_problem(_App(True, [{"status": "running"}]))
    assert "generating" in ui_sampler.backend_problem(_App(True, [{"status": "queued"}]))
    assert ui_sampler.backend_problem(_App(True, fail=True))


def test_preview_trial_stops_when_the_backend_becomes_busy_and_still_releases(tmp_path):
    from audiobook_factory.config import AudiobookConfig

    cfg = AudiobookConfig(tts_provider_name="qwen")
    made, released = [], []
    answers = iter(["", "⚠️ The backend is generating a book."])

    def synthesize(take_cfg, text):
        made.append(1)
        return _wav_bytes()

    trial = ui_sampler.preview_trial(synthesize, cfg, lambda: released.append(True), lambda: next(answers))
    with pytest.raises(TrialRefused, match="Stopped: The backend is generating"):
        trial([TrialVariant("qwen", "a", {}), TrialVariant("qwen", "b", {})],
              "v.wav", "", "Text.", str(tmp_path / "o"), "English", "cuda:0")
    assert made == [1] and released == [True]


class _BookApp:
    def __init__(self, chapters=(), problem="", boom=False):
        self.chapters, self.problem, self.boom = list(chapters), problem, boom

    def _file_path(self, f):
        return f

    def _selection_inputs(self, *a):
        return ["sel"], "", self.problem

    def _extract_chapters(self, path, selection, page_ranges, ocr, cache, language="English"):
        if self.boom:
            raise RuntimeError("bad file")
        return self.chapters, cache, False

    def _extraction_message(self, exc):
        return f"extraction failed: {exc}"


_BOOK_VALS = ("book.epub", None, "", False, None, [], [], "English")


def test_auto_tune_text_is_chapter_one_not_the_textbox():
    from types import SimpleNamespace as NS
    text, problem = ui_sampler.chapter_one_text(
        _BookApp([NS(text="Chapter one text."), NS(text="Chapter two text.")]), _BOOK_VALS)
    assert (text, problem) == ("Chapter one text.", "")


def test_chapter_one_text_explains_what_is_missing():
    from types import SimpleNamespace as NS
    assert "Upload a book" in ui_sampler.chapter_one_text(_BookApp(), ("",) + _BOOK_VALS[1:])[1]
    assert ui_sampler.chapter_one_text(_BookApp(problem="pick chapters"), _BOOK_VALS) == ("", "pick chapters")
    assert "extraction failed" in ui_sampler.chapter_one_text(_BookApp(boom=True), _BOOK_VALS)[1]
    assert "no text" in ui_sampler.chapter_one_text(_BookApp([NS(text="  ")]), _BOOK_VALS)[1]


def _story() -> list:
    from audiobook_factory.text_extractor import ExtractedChapter
    plain = "\n\n".join(f"The road went on past field number {n}, and nobody spoke for a while." for n in range(40))
    texts = (plain, plain + "\n\n“Run!” he shouted. “They are at the gate!”\n\n" + plain,
             plain + "\n\nDr. Hale paid 1,250 dollars to NASA in 1969.")
    return [ExtractedChapter(num=n, title=f"Chapter {n}", text=t, sentences=[]) for n, t in enumerate(texts, 1)]


def test_varied_text_comes_from_all_over_the_book_and_is_read_whole():
    text, message = ui_sampler.sample_text(_BookApp(_story()), _BOOK_VALS, True)
    assert "he shouted" in text and "Dr. Hale" in text and "picked from the selected chapters" in message
    spoken, _ = ui_sampler.plan_sample(ui_sampler.MODE_BOOK, text, [], _CURRENT)
    assert spoken.split() == text.split()  # nothing is cut off the end


def test_start_text_is_the_start_and_problems_leave_the_box_alone():
    text, message = ui_sampler.sample_text(_BookApp(_story()), _BOOK_VALS, False)
    assert text.startswith("The road went on past field number 0") and "start of the book" in message
    assert ui_sampler.sample_text(_BookApp(problem="pick chapters"), _BOOK_VALS, True) == ("", "pick chapters")
    assert "no text" in ui_sampler.sample_text(_BookApp(), _BOOK_VALS, True)[1]


def test_a_new_sample_folder_replaces_the_previous_one_of_its_kind(monkeypatch, tmp_path):
    monkeypatch.setattr(ui_sampler.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(ui_sampler, "_LAST_DIR", {})
    monkeypatch.setattr(ui_sampler, "_SWEPT", [True])
    first = ui_sampler._fresh_dir("abm_sample_")
    tune = ui_sampler._fresh_dir("abm_tune_")
    second = ui_sampler._fresh_dir("abm_sample_")
    assert not os.path.exists(first) and os.path.isdir(second) and os.path.isdir(tune)


def test_sweep_removes_only_old_folders_with_the_exact_prefixes(monkeypatch, tmp_path):
    monkeypatch.setattr(ui_sampler.tempfile, "tempdir", str(tmp_path))
    old, fresh, other = (tmp_path / n for n in ("abm_tune_old", "abm_sample_new", "abm_other_old"))
    for folder in (old, fresh, other):
        folder.mkdir()
    long_ago = os.path.getmtime(old) - 2 * ui_sampler._STALE_DIR_SEC
    os.utime(old, (long_ago, long_ago))
    os.utime(other, (long_ago, long_ago))
    ui_sampler._sweep_stale_dirs()
    assert not old.exists() and fresh.exists() and other.exists()
