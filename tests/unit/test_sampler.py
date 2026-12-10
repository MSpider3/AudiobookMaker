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
