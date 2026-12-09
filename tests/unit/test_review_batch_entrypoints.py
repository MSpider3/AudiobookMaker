"""
test_review_batch_entrypoints.py
================================
CPU-only tests: the CLI and the engine trial apply an engine's recommended
sampling settings unless the user set a key, and the CLI help does not name
a parallel-mode default.
"""

from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import cli
from audiobook_factory.pipeline import _CONFIG_SCHEMA_VERSION

_RECOMMENDED = {"temperature": 0.31, "top_p": 0.42}


def _fake_info(monkeypatch):
    from audiobook_factory.tts_providers import registry

    real = registry.provider_info

    def fake(name):
        if str(name).lower() == "qwen":
            return SimpleNamespace(recommended_settings=dict(_RECOMMENDED))
        return real(name)

    monkeypatch.setattr(registry, "provider_info", fake)


def _write(tmp_path, settings):
    job = tmp_path / "job"
    job.mkdir()
    data = {"book_title": "T", "settings": {"config_version": _CONFIG_SCHEMA_VERSION, **settings}, "chapters": []}
    path = job / "generation_progress.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _parse(*argv):
    return cli._build_parser().parse_args([str(a) for a in argv])


def test_cli_applies_recommended_settings_when_not_set(monkeypatch, tmp_path):
    _fake_info(monkeypatch)
    path = _write(tmp_path, {"tts_provider_name": "qwen"})

    _, settings, _, _ = cli._load_config(_parse(path))

    assert settings["temperature"] == 0.31
    assert settings["top_p"] == 0.42


def test_cli_keeps_keys_the_json_sets(monkeypatch, tmp_path):
    _fake_info(monkeypatch)
    path = _write(tmp_path, {"tts_provider_name": "qwen", "temperature": 0.9})

    _, settings, _, _ = cli._load_config(_parse(path))

    assert settings["temperature"] == 0.9
    assert settings["top_p"] == 0.42


def test_cli_keeps_keys_the_command_line_sets(monkeypatch, tmp_path):
    _fake_info(monkeypatch)
    path = _write(tmp_path, {"tts_provider_name": "qwen"})

    _, settings, _, _ = cli._load_config(_parse(path, "--top-p", "0.77"))

    assert settings["top_p"] == 0.77
    assert settings["temperature"] == 0.31


def test_parallel_mode_help_does_not_claim_chunks_default():
    help_text = cli._build_parser().format_help()

    assert "all GPUs share one chapter (default)" not in " ".join(help_text.split())


def test_engine_trial_applies_recommended_settings(monkeypatch, tmp_path):
    from audiobook_factory import engine_trial
    import audiobook_factory.tts_providers as providers

    seen = {}

    class _Provider:
        def ensure_ready(self):
            raise RuntimeError("stop here")

        def cleanup(self):
            pass

    def fake_get(engine, config, device="cpu"):
        seen["config"] = config
        return _Provider()

    monkeypatch.setattr(providers, "get_tts_provider", fake_get)
    monkeypatch.setattr(
        providers, "apply_recommended_settings",
        lambda name, settings, explicit=None: {**settings, "temperature": 0.31},
    )
    monkeypatch.setattr(engine_trial, "_free_gpu", lambda: None)
    voice = tmp_path / "v.wav"
    voice.write_bytes(b"RIFF")

    engine_trial.try_engines(["qwen"], str(voice), "hi", "Hello there.", str(tmp_path / "out"),
                             device="cpu", log=lambda _m: None)

    assert seen["config"].temperature == 0.31
    assert seen["config"].seed == 7
