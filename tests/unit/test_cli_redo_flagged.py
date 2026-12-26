"""
test_cli_redo_flagged.py
========================
``--redo-flagged`` reaches the config only from the command line, and
``--dry-run`` lists the flagged chunks of each chapter. No model is loaded.
"""

from __future__ import annotations

import json
import os
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import cli  # noqa: E402
from headless import arguments, run_settings
from audiobook_factory.pipeline import _CONFIG_SCHEMA_VERSION  # noqa: E402

_VOICE = os.path.join(_ROOT, "tests", "fixtures", "audio", "synthetic_voice_reference.wav")
_LONG_TEXT = "The lighthouse keeper counted every wave until the morning came. " * 3
_FLAGGED = {"chunk": 3, "reason": "too long (9.0s for ~2.0s of text)", "text": _LONG_TEXT[:120]}


def _job(tmp_path, chapters: list[dict], **settings) -> str:
    """Writes a progress JSON with its output directory next to it; returns its path."""
    job = tmp_path / "job"
    job.mkdir(exist_ok=True)
    merged = {
        "config_version": _CONFIG_SCHEMA_VERSION,
        "tts_provider_name": "mock",
        "output_dir": str(job / "out"),
        "export_lrc": False,
    }
    merged.update(settings)
    data = {"book_title": "Flag Book", "voice_file": _VOICE, "settings": merged, "chapters": chapters}
    path = job / "generation_progress.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


def _chapter(num: int, **extra) -> dict:
    text = f"Chapter {num} has one short sentence of text."
    return {"num": num, "title": f"Chapter {num}", "status": "pending", "text": text, "sentences": [text], **extra}


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    monkeypatch.setenv("ABM_SKIP_GPU_WARMUP", "1")
    monkeypatch.delenv("ABM_API_SECRET", raising=False)
    monkeypatch.setenv("ABM_API_URL", "http://127.0.0.1:9")


@pytest.fixture
def no_pipeline(monkeypatch):
    def _forbidden(*args, **kwargs):
        raise AssertionError("the pipeline must not run in this test")
    monkeypatch.setattr(cli, "_run_local", _forbidden)
    monkeypatch.setattr(cli, "_run_via_api", _forbidden)
    from audiobook_factory.gpu_pool import GPUPoolManager
    monkeypatch.setattr(GPUPoolManager, "get_pool", _forbidden)


class TestRedoFlaggedFlag:

    def test_flag_is_parsed(self, tmp_path):
        path = _job(tmp_path, [_chapter(1)])
        assert arguments._build_parser().parse_args([path, "--redo-flagged"]).redo_flagged is True
        assert arguments._build_parser().parse_args([path]).redo_flagged is False

    def test_flag_reaches_the_config(self, tmp_path):
        args = arguments._build_parser().parse_args([_job(tmp_path, [_chapter(1)]), "--redo-flagged"])
        meta, settings, _, _ = run_settings._load_config(args)
        assert run_settings._build_audiobook_config(meta, settings, write_cover=False).redo_flagged is True

    def test_saved_value_is_not_applied(self, tmp_path):
        """A one-shot instruction left in the JSON must not redo chunks on every resume."""
        args = arguments._build_parser().parse_args([_job(tmp_path, [_chapter(1)], redo_flagged=True)])
        meta, settings, _, _ = run_settings._load_config(args)
        assert run_settings._build_audiobook_config(meta, settings, write_cover=False).redo_flagged is False


class TestDryRunListing:

    def test_lists_chapter_chunk_reason_and_text_start(self, tmp_path, capsys, no_pipeline):
        path = _job(tmp_path, [
            _chapter(1, status="completed", flagged_chunks=[_FLAGGED]),
            _chapter(2, status="completed"),
        ])
        assert cli.main([path, "--dry-run"]) == 0
        text = capsys.readouterr().out
        listing = text.split("Flagged chunks (1)")[1]
        line = next(row for row in listing.splitlines() if "chunk" in row and "too long" in row)
        assert line.split()[0] == "1" and "chunk    3" in line
        assert _LONG_TEXT[:60] in line and _LONG_TEXT[:61] not in line
        assert "--redo-flagged" in listing

    def test_redo_flagged_counts_the_flagged_chunks_as_work(self, tmp_path, capsys, no_pipeline):
        path = _job(tmp_path, [
            _chapter(1, status="completed", flagged_chunks=[_FLAGGED]),
            _chapter(2, status="completed"),
        ])
        assert cli.main([path, "--dry-run", "--redo-flagged", "--speed", "1.0"]) == 0
        text = capsys.readouterr().out
        assert "redo chunks" in text
        # 120 stored characters at 15 per second; chapter 2 adds nothing.
        assert "0:00:08 still to generate" in text

    def test_nothing_is_listed_without_flags(self, tmp_path, capsys, no_pipeline):
        path = _job(tmp_path, [_chapter(1, status="completed")])
        assert cli.main([path, "--dry-run"]) == 0
        assert "Flagged chunks" not in capsys.readouterr().out
