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
