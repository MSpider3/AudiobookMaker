"""
Tests for audiobook_factory/config.py: validate(), coerce_option() and the
names pipeline.py still re-exports.
"""
from __future__ import annotations

import ast
import dataclasses
import os
import sys
from types import SimpleNamespace

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from audiobook_factory import config  # noqa: E402
from audiobook_factory.config import AudiobookConfig, coerce_option, validate  # noqa: E402


# ── validate ─────────────────────────────────────────────────────────────────

# What the UI sends with every control moved off its default (see test_app_config).
_UI_TYPICAL: dict = {
    "output_format": "m4b", "lufs": -20, "temperature": 0.7, "top_p": 0.9, "top_k": 30,
    "repetition_penalty": 1.2, "seed": 7, "speed": 1.25, "pause": 0.3, "para_pause": 0.9,
    "max_len": 250, "verify_chunks": "asr", "verify_max_retries": 4, "verify_max_wer": 0.5,
    "batch_size": 3, "gpu_count": 1, "vram_headroom_gb": 3.5, "max_chapter_retries": 4,
    "parallel_mode": "chapters", "quantization": "int8", "sample_rate": 44100,
    "bitrate_kbps": 128, "channels": 2, "true_peak": -2.0,
}
# What the CLI flags in test_cli_config produce.
_CLI_TYPICAL: dict = {
    "speed": 1.2, "temperature": 0.5, "top_p": 0.9, "seed": 7, "bitrate_kbps": 96,
    "sample_rate": 44100, "channels": 2, "pause": 0.3, "para_pause": 0.9, "max_len": 250,
    "batch_size": 4, "gpu_count": 2, "verify_chunks": "off", "output_format": "wav",
    "parallel_mode": "chunks",
}


class TestValidate:

    def test_defaults_are_valid(self):
        validate(AudiobookConfig())

    @pytest.mark.parametrize("values", [_UI_TYPICAL, _CLI_TYPICAL], ids=["ui", "cli"])
    def test_typical_configs_are_valid(self, values):
        validate(AudiobookConfig(**values))

    @pytest.mark.parametrize("name, value", [
        ("speed", 0.5), ("speed", 2.0), ("temperature", 0.0), ("top_p", 0.0), ("top_p", 1.0),
        ("top_k", 0), ("max_len", 1), ("pause", 0), ("para_pause", 0.0), ("lufs", -70),
        ("lufs", -5), ("true_peak", 0.0), ("bitrate_kbps", 320), ("sample_rate", 16000),
        ("batch_size", 0), ("gpu_count", 0), ("vram_headroom_gb", 0), ("channels", 1),
        ("max_len", 300.0), ("verify_chunks", "ASR"),
    ])
    def test_edge_values_are_accepted(self, name, value):
        validate(AudiobookConfig(**{name: value}))

    @pytest.mark.parametrize("name, value", [
        ("speed", 0.49), ("speed", 2.5), ("speed", 0),
        ("temperature", -0.1),
        ("top_p", -0.1), ("top_p", 1.5),
        ("top_k", -1),
        ("repetition_penalty", -1.0),
        ("max_len", 0), ("max_len", -5),
        ("narration_pacing", "false"), ("contextual_pronunciation", 1),
        ("pause", -0.1), ("para_pause", -1),
        ("lufs", -99), ("lufs", 0),
        ("true_peak", 1.0), ("true_peak", -10),
        ("bitrate_kbps", 0), ("bitrate_kbps", 9999),
        ("sample_rate", 0), ("sample_rate", 1_000_000),
        ("channels", 0), ("channels", 3),
        ("gpu_count", -1), ("batch_size", -1), ("vram_headroom_gb", -0.5),
        ("max_chapter_retries", -1), ("verify_max_retries", -1), ("verify_max_wer", -0.1),
    ])
    def test_out_of_range_values_are_rejected_by_name(self, name, value):
        with pytest.raises(ValueError, match=name):
            validate(AudiobookConfig(**{name: value}))

    @pytest.mark.parametrize("name, value", [
        ("sample_rate", "x"), ("sample_rate", None), ("speed", "1.5"), ("max_len", True),
        ("temperature", float("nan")), ("top_p", float("inf")), ("channels", "2"), ("channels", True),
        ("max_len", 10**400), ("lufs", -(10**400)),
    ])
    def test_non_numbers_are_rejected(self, name, value):
        with pytest.raises(ValueError, match=name):
            validate(AudiobookConfig(**{name: value}))

    @pytest.mark.parametrize("name, value, message", [
        ("quantization", "fp4", "Invalid quantization mode 'fp4'"),
        ("quantization", ["none"], "Invalid quantization mode"),
        ("output_format", "exe", "Invalid output_format 'exe'"),
        ("verify_chunks", "maybe", "Invalid verify_chunks 'maybe'"),
        ("parallel_mode", "everything", "Invalid parallel_mode 'everything'"),
    ])
    def test_choice_fields_keep_their_messages(self, name, value, message):
        with pytest.raises(ValueError, match=message):
            validate(AudiobookConfig(**{name: value}))

    def test_a_config_without_a_numeric_field_is_still_checked_for_the_rest(self):
        partial = SimpleNamespace(quantization="none", output_format="mp3", parallel_mode="auto", max_len=0)
        with pytest.raises(ValueError, match="max_len"):
            validate(partial)


# ── coerce_option ────────────────────────────────────────────────────────────

def _option(kind: str, choices: tuple = ()) -> SimpleNamespace:
    return SimpleNamespace(key="opt", kind=kind, choices=choices)


class TestCoerceOption:

    @pytest.mark.parametrize("kind, raw, expected", [
        ("bool", "yes", True), ("bool", " Off ", False), ("bool", "", False), ("bool", 1, True),
        ("int", "3", 3), ("int", 4, 4),
        ("float", "0.25", 0.25), ("float", 2, 2.0),
        ("choice", "b", "b"),
        ("text", "  keep spaces ", "  keep spaces "),
    ])
    def test_valid_values_cast_the_same_in_both_modes(self, kind, raw, expected):
        option = _option(kind, ("a", "b"))
        assert coerce_option(option, raw, strict=True) == expected
        assert coerce_option(option, raw, strict=False) == expected

    @pytest.mark.parametrize("kind, raw, lenient", [
        ("bool", "maybe", False),
        ("int", "2.7", 2),
        ("int", "x", None),
        ("float", "fast", None),
        ("choice", "z", None),
    ])
    def test_strict_raises_where_lenient_falls_back(self, kind, raw, lenient):
        option = _option(kind, ("a", "b"))
        assert coerce_option(option, raw, strict=False) == lenient
        with pytest.raises(ValueError, match=repr(raw)):
            coerce_option(option, raw, strict=True)

    def test_none_stays_none(self):
        for kind in ("bool", "int", "float", "choice", "file", "text"):
            assert coerce_option(_option(kind), None, strict=True) is None
            assert coerce_option(_option(kind), None) is None

    def test_choice_without_declared_choices_accepts_any_text(self):
        assert coerce_option(_option("choice"), "anything", strict=True) == "anything"

    def test_strict_file_must_exist_and_is_made_absolute(self, tmp_path, monkeypatch):
        clip = tmp_path / "clip.wav"
        clip.write_bytes(b"RIFF")
        monkeypatch.chdir(tmp_path)
        assert coerce_option(_option("file"), "clip.wav", strict=True) == os.path.join(os.getcwd(), "clip.wav")
        assert coerce_option(_option("file"), "  ", strict=True) == ""
        with pytest.raises(ValueError, match="file not found"):
            coerce_option(_option("file"), "missing.wav", strict=True)

    def test_lenient_file_passes_the_path_through(self):
        assert coerce_option(_option("file"), "/gone/clip.wav") == "/gone/clip.wav"


# ── Old import paths ─────────────────────────────────────────────────────────

_MOVED_NAMES: tuple[str, ...] = (
    "AudiobookConfig", "CancelToken", "_CONFIG_SCHEMA_VERSION", "_RETIRED_PROVIDERS",
    "_VALID_OUTPUT_FORMATS", "_VALID_PARALLEL_MODES", "_VALID_QUANTIZATION_MODES",
    "_VALID_VERIFY_MODES", "_MIN_SPEED", "_MAX_SPEED",
)


def test_pipeline_re_exports_the_moved_names():
    from audiobook_factory import pipeline

    for name in _MOVED_NAMES:
        assert getattr(pipeline, name) is getattr(config, name), name
    assert pipeline._validate_config is config.validate


def test_pipeline_re_exports_the_moved_helpers():
    from audiobook_factory import chunk_planner, pipeline, utils

    assert pipeline._chunk is chunk_planner._chunk
    assert pipeline._check_rust is utils._check_rust
    assert pipeline._cleanup_chunk_files is utils._cleanup_chunk_files
    assert pipeline._format_hms is utils.format_hms


def test_chapter_pipeline_no_longer_imports_pipeline():
    """The pipeline <-> chapter_pipeline cycle is gone."""
    path = os.path.join(_ROOT, "audiobook_factory", "chapter_pipeline.py")
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    imported = {
        node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
    } | {
        alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names
    }
    assert "audiobook_factory.pipeline" not in imported


def test_every_numeric_range_names_a_config_field():
    names = {f.name for f in dataclasses.fields(AudiobookConfig)}
    assert set(config._NUMERIC_RANGES) <= names
