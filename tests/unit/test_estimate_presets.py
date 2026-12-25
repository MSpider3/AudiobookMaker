"""
test_estimate_presets.py
========================
CPU-only tests for the run-time estimate (estimate.py, the --dry-run line,
the preview note in the UI) and the quality presets (config.QUALITY_PRESETS,
--preset, the UI preset mapping).
"""

from __future__ import annotations

import dataclasses
import json
import os
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from headless import arguments, dry_run, run_settings
from audiobook_factory.config import OUTPUT_PRESETS, QUALITY_PRESETS, AudiobookConfig, apply_preset, validate
from audiobook_factory.estimate import (
    NO_ESTIMATE, estimate_wall_seconds, format_estimate, speed_factor,
)
from audiobook_factory.text_extractor import ExtractedChapter
from audiobook_factory.tts_providers.registry import ENGINE_SPEED_T4, provider_names


def _parse(*argv):
    return arguments._build_parser().parse_args([str(a) for a in argv])


# ── Estimate ──────────────────────────────────────────────────────────────────

class TestEstimate:

    def test_two_gpus_use_the_measured_readme_speed(self):
        assert speed_factor("qwen", 2) == pytest.approx(3.3)
        # 3300 s of audio at 3.3x is 1000 s of synthesis
        assert estimate_wall_seconds(3300.0, "qwen", 2) == pytest.approx(1000.0)

    def test_one_gpu_is_two_gpu_speed_divided_by_the_gain(self):
        assert speed_factor("qwen", 1) == pytest.approx(3.3 / 1.6)
        assert speed_factor("ming", 1) == pytest.approx(0.44)

    def test_more_gpus_add_the_gain_each(self):
        assert speed_factor("qwen", 4) == pytest.approx(3.3 / 1.6 * (1 + 3 * 0.6))

    def test_alias_resolves_to_the_engine(self):
        assert speed_factor("qwen3-tts", 2) == speed_factor("qwen", 2)

    def test_unknown_engine_has_no_estimate(self):
        assert estimate_wall_seconds(100.0, "mock", 2) is None
        assert format_estimate(100.0, "mock", 2) == NO_ESTIMATE
        assert format_estimate(100.0, "not-an-engine", 2) == NO_ESTIMATE

    def test_no_audio_left_is_not_a_minute(self):
        assert format_estimate(0.0, "qwen", 2) == "nothing left to generate"

    def test_engine_without_a_gain_only_has_the_two_gpu_figure(self):
        assert speed_factor("f5tts", 2) == pytest.approx(1.9)
        assert speed_factor("f5tts", 1) is None
        assert "1 GPU" in format_estimate(100.0, "f5tts", 1)

    def test_no_gpu_has_no_estimate(self):
        assert "no estimate" in format_estimate(100.0, "qwen", 0)

    def test_format_is_labelled_rough(self):
        # 3 h 18 min of audio at 3.3x on two T4s: 1 h exactly
        assert format_estimate(3 * 3600 + 18 * 60, "qwen", 2) == "≈ 1 h 0 min on 2× T4, rough"
        assert format_estimate(330.0, "qwen", 2) == "≈ 2 min on 2× T4, rough"

    def test_every_listed_engine_is_a_registered_engine(self):
        assert set(ENGINE_SPEED_T4) <= set(provider_names())


class TestDryRunEstimate:

    @staticmethod
    def _dry_run(capsys, provider, devices):
        text = "x" * 4950  # 330 s of audio at 15 characters per second
        chapter = ExtractedChapter(num=1, title="One", text=text, sentences=[text])
        cfg = AudiobookConfig(tts_provider_name=provider)
        dry_run._print_dry_run(cfg, {}, [(1, chapter)], {}, devices)
        return capsys.readouterr().out

    def test_prints_the_estimate_for_a_known_engine(self, capsys):
        out = self._dry_run(capsys, "qwen", ["cuda:0", "cuda:1"])
        assert "Estimated run time:" in out
        assert "≈ 2 min on 2× T4, rough" in out

    def test_says_so_for_an_engine_without_a_number(self, capsys):
        out = self._dry_run(capsys, "mock", ["cuda:0", "cuda:1"])
        # The label is bold (ANSI codes), so check the label and the value separately.
        assert "Estimated run time:" in out
        assert NO_ESTIMATE in out

    def test_cpu_only_has_no_estimate(self, capsys):
        assert "no estimate without a GPU" in self._dry_run(capsys, "qwen", ["cpu"])


# ── Presets ───────────────────────────────────────────────────────────────────

class TestPresets:

    @pytest.mark.parametrize("name", sorted(QUALITY_PRESETS))
    def test_values_pass_validate(self, name):
        cfg = AudiobookConfig()
        for key, value in QUALITY_PRESETS[name]["settings"].items():
            assert hasattr(cfg, key), f"{name} sets unknown field {key}"
            setattr(cfg, key, value)
        validate(cfg)

    @pytest.mark.parametrize("name", sorted(QUALITY_PRESETS))
    def test_every_preset_has_a_one_line_description(self, name):
        description = QUALITY_PRESETS[name]["description"]
        assert description and "\n" not in description

    def test_balanced_is_the_shipped_default(self):
        defaults = AudiobookConfig()
        for key, value in QUALITY_PRESETS["balanced"]["settings"].items():
            assert getattr(defaults, key) == value

    def test_fills_unset_fields(self):
        settings = apply_preset("best", {})
        assert settings["verify_chunks"] == "asr"

    def test_explicit_values_win(self):
        settings = apply_preset("best", {"verify_chunks": "off"}, explicit={"verify_chunks"})
        assert settings["verify_chunks"] == "off"
        assert settings["max_chapter_retries"] == 3

    def test_unknown_preset_is_refused(self):
        with pytest.raises(ValueError, match="Unknown preset"):
            apply_preset("turbo", {})

    def test_presets_leave_engine_sampling_alone(self):
        sampling = {"temperature", "top_p", "top_k", "repetition_penalty"}
        for preset in QUALITY_PRESETS.values():
            assert not sampling & set(preset["settings"])


class TestPresetFlag:

    def test_parses_each_preset_and_defaults_to_none(self):
        for name in QUALITY_PRESETS:
            assert _parse("p.json", "--preset", name).preset == name
        assert _parse("p.json").preset is None

    def test_rejects_an_unknown_name(self):
        with pytest.raises(SystemExit):
            _parse("p.json", "--preset", "turbo")

    def test_help_lists_every_preset_with_its_description(self):
        help_text = " ".join(arguments._build_parser().format_help().split())
        for name, preset in QUALITY_PRESETS.items():
            assert f"{name}: {preset['description']}" in help_text

    @staticmethod
    def _settings(tmp_path, saved, *argv):
        job = tmp_path / "job"
        job.mkdir()
        path = job / "generation_progress.json"
        path.write_text(json.dumps({
            "book_title": "Preset Book", "settings": saved,
            "chapters": [{"num": 1, "title": "C", "status": "pending", "text": "Some text.", "sentences": ["Some text."]}],
        }), encoding="utf-8")
        _meta, settings, _chapters, _path = run_settings._load_config(_parse(path, *argv))
        return settings

    def test_preset_overrides_the_saved_json_but_not_a_flag(self, tmp_path):
        settings = TestPresetFlag._settings(
            tmp_path, {"verify_chunks": "duration", "max_chapter_retries": 0},
            "--preset", "best", "--verify", "off",
        )
        assert settings["verify_chunks"] == "off"       # the flag beats the preset
        assert settings["max_chapter_retries"] == 3     # the preset beats the saved value
        assert settings["verify_max_retries"] == 3


# ── UI mapping ────────────────────────────────────────────────────────────────

class TestUiPreset:

    def test_maps_a_preset_to_control_values(self):
        from ui import handlers
        assert handlers.preset_updates("fast") == QUALITY_PRESETS["fast"]["settings"]

    def test_custom_and_unknown_change_nothing(self):
        from ui import handlers
        assert handlers.preset_updates("custom") == {}
        assert handlers.preset_updates(None) == {}

    def test_handler_returns_one_update_per_slot(self):
        from ui import handlers
        updates = handlers.on_preset_change("fast")
        assert len(updates) == len(handlers._PRESET_SLOTS)
        by_slot = dict(zip(handlers._PRESET_SLOTS, updates))
        assert by_slot["verify_chunks"]["value"] == "off"
        assert "value" not in by_slot["verify_max_retries"]  # fast does not set it

    def test_every_preset_field_has_a_control_slot(self):
        from ui import handlers
        for preset in QUALITY_PRESETS.values():
            assert set(preset["settings"]) <= set(handlers._PRESET_SLOTS)


class TestOutputPresets:
    @pytest.fixture(autouse=True)
    def _handlers(self):
        global handlers
        from ui import handlers

    @pytest.mark.parametrize("name", list(OUTPUT_PRESETS))
    def test_values_pass_validate_and_fit_the_ui_controls(self, name):
        from ui import shared

        values = OUTPUT_PRESETS[name]["settings"]
        validate(AudiobookConfig(**values))
        assert set(values) <= set(handlers._OUTPUT_PRESET_SLOTS)
        choices = {"output_format": shared._OUTPUT_FORMATS, "bitrate_kbps": shared._BITRATES,
                   "sample_rate": shared._SAMPLE_RATES, "channels": shared._CHANNELS}
        for key, value in values.items():
            if key in choices:
                assert value in choices[key]
            if key in ("lufs", "true_peak"):
                low, high, _step = shared._RANGES[key]
                assert low <= value <= high

    def test_retail_stays_inside_the_retail_check_limits(self):
        from audiobook_factory import retail_check as rc

        values = OUTPUT_PRESETS["retail"]["settings"]
        assert values["true_peak"] < rc._PEAK_MAX_DB and rc._RMS_MIN_DB < values["lufs"] < rc._RMS_MAX_DB
        assert values["bitrate_kbps"] >= rc._MP3_MIN_KBPS and values["sample_rate"] == rc._MP3_SAMPLE_RATE

    def test_a_typed_flag_beats_the_preset_and_the_preset_beats_the_saved_json(self, tmp_path):
        settings = TestPresetFlag._settings(
            tmp_path, {"bitrate_kbps": 64, "true_peak": -1.0},
            "--output-preset", "retail", "--bitrate", "256",
        )
        assert settings["bitrate_kbps"] == 256 and settings["true_peak"] == -3.5
        assert settings["retail_check"] is True

    def test_review_report_flag_and_saved_value(self, tmp_path):
        assert TestPresetFlag._settings(tmp_path, {}, "--review-report")["review_report"] is True
        assert AudiobookConfig.from_dict({"review_report": True}).review_report is True
        assert AudiobookConfig.from_dict({}).review_report is False

    def test_handler_clears_what_an_earlier_preset_set(self):
        """Picking another preset must not keep retail's credits, check or loudness."""
        updates = dict(zip(handlers._OUTPUT_PRESET_SLOTS, handlers.on_output_preset_change("archive")))
        assert updates["output_format"]["value"] == "flac"
        base = AudiobookConfig()
        for key in handlers._OUTPUT_PRESET_SLOTS:
            if key != "output_format":
                assert updates[key]["value"] == getattr(base, key), key
        assert all("value" not in u for u in handlers.on_output_preset_change("custom"))
