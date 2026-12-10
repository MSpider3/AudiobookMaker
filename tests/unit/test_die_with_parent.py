"""
test_die_with_parent.py
=======================
The shared ``preexec_fn`` that makes engine CLI programs (CrispASR, nemo-speech) die with the app.
"""

from __future__ import annotations

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from audiobook_factory.tts_providers import base_tts_provider as base


class _FakeLibc:
    def __init__(self):
        self.calls = []

    def prctl(self, *args):
        self.calls.append(args)


def test_sets_pdeathsig_to_sigkill_when_libc_is_loaded(monkeypatch):
    libc = _FakeLibc()
    monkeypatch.setattr(base, "_LIBC", libc)
    base.die_with_parent()
    assert libc.calls == [(1, 9)]


def test_is_a_no_op_without_libc(monkeypatch):
    monkeypatch.setattr(base, "_LIBC", None)
    base.die_with_parent()   # must not raise


def test_libc_is_not_loaded_off_linux(monkeypatch):
    monkeypatch.setattr(base.sys, "platform", "win32")
    assert base._load_libc() is None


def test_subprocess_hook_is_the_helper_on_linux_and_none_elsewhere():
    expected = base.die_with_parent if base._LIBC is not None else None
    assert base.CHILD_PREEXEC_FN is expected
