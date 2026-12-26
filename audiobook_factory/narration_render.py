"""Render an editable narration plan to a chapter WAV in a standalone process."""
from __future__ import annotations

import argparse
import json
import tempfile
from collections.abc import Callable
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

from .config import AudiobookConfig, retake_config, validate
from .narration_delivery import delivery_scope, stresses_words, with_emphasis
from .narration_rules import REGIONS, STYLES
from .narration_plan import plan_file
from .voice_palette import palette_file, sidecar_words

_INVALID = {"analysis_unavailable", "missing_audio", "unreadable_audio", "empty_audio", "nonfinite_audio", "silent"}


def read_script(source: Path, script: Path | None = None) -> list[dict]:
    """Bind edits to the exact source sequence. Never trust supplied IDs as paths."""
    rows = [dict(row) for row in plan_file(source)]
    if not rows:
        raise ValueError("No spoken paragraphs")
    if script is None:
        return rows
    edits = [json.loads(line) for line in script.read_text(encoding="utf-8-sig").splitlines()
             if line.strip()]
    return validate_rows(rows, edits)


def validate_rows(rows: list[dict], edits: list[dict]) -> list[dict]:
    """Apply supported edits to a fresh source plan in exact reading order."""
    if len(edits) != len(rows):
        raise ValueError("Script length differs from source")
    for row, edit in zip(rows, edits):
        if not isinstance(edit, dict) or any(edit.get(k) != row[k] for k in ("id", "text")):
            raise ValueError(f"Script differs from source at {row['id']}")
        for key in ("style", "pause_after_ms", "takes", "take", "spoken_text", "speaker", "region"):
            if key in edit:
                row[key] = edit[key]
        if "emphasis" in edit:
            spans = edit["emphasis"]
            if not isinstance(spans, (list, tuple)) or not all(
                    isinstance(s, (list, tuple)) and len(s) == 2 and all(type(n) is int for n in s)
                    and 0 <= s[0] < s[1] <= len(row["text"]) for s in spans):
                raise ValueError(f"Invalid emphasis at {row['id']}")
            row["emphasis"] = spans
        if "region" in edit and edit["region"] not in REGIONS:
            raise ValueError(f"Invalid region at {row['id']}")
        if row["style"] not in STYLES or not isinstance(row.get("speaker", ""), str):
            raise ValueError(f"Invalid direction at {row['id']}")
        for key, low, high in (("pause_after_ms", 0, 10000), ("takes", 1, 3),
                               ("take", 1, row.get("takes", 1))):
            if key in row and (type(row[key]) is not int or not low <= row[key] <= high):
                raise ValueError(f"Invalid {key} at {row['id']}")
        if "spoken_text" in row:
            spoken = row["spoken_text"]
            if not isinstance(spoken, str) or not spoken.strip():
                raise ValueError(f"Invalid pronunciation at {row['id']}")
    return rows


def _voice(base: AudiobookConfig, palette: Path | None, style: str) -> AudiobookConfig:
    palette = palette or (Path(base.voice_palette) if base.voice_palette else None)
    if palette is not None:
        if base.tts_provider_name == "qwen" and not base.tts_model_name.lower().endswith("-base"):
            raise ValueError("Use Qwen Base for a reference palette")
        if not (palette / "neutral.wav").is_file():
            raise ValueError("Missing neutral.wav in palette")
        if style not in STYLES:
            raise ValueError("Unknown palette style")
        wav = palette_file(palette, style)
        base = replace(base, voice_preset="", voice_palette="", voice_file=str(wav), voice_transcript="")
    if base.voice_file and not base.voice_transcript and (words := sidecar_words(Path(base.voice_file))):
        return replace(base, voice_transcript=words)
    return base


def _fingerprint(config: AudiobookConfig) -> str:
    # The key already contains the final spoken text of this paragraph.
    voice = replace(config, narration_script=None, narration_dictionary=[], contextual_pronunciation=False)
    settings = asdict(voice)
    # Newer settings that change no sound here (the palette recording is voice_file by now): old takes stay valid.
    for name in ("voice_palette", "review_report", "emotional_continuity", "audio_repair", "room_tone", "voice_polish",
                 "redo_takes", "extended_pronunciation", "series_dictionary", "speak_together"):
        settings.pop(name)
    digest = sha256(json.dumps(settings, sort_keys=True).encode())
    for name in (config.voice_file, config.voice_preset, config.tts_options.get("emo_audio_prompt")):
        if name and Path(name).is_file():
            with Path(name).open("rb") as handle:
                for block in iter(lambda: handle.read(65536), b""):
                    digest.update(block)
    return digest.hexdigest()


def _take(path: Path, generate: Callable, inspect: Callable) -> dict:
    if path.is_file():
        report = inspect(path)
        if not _INVALID.intersection(report["flags"]):
            return report
    audio = generate()
    if not audio:
        raise ValueError("Provider returned no audio")
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / "take.wav"
        staged.write_bytes(audio)
        report = inspect(staged)
        if _INVALID.intersection(report["flags"]):
            raise ValueError(f"Unusable audio for {path.name}: {report['flags']}")
        staged.replace(path)
    return report


def render(rows: list[dict], settings: dict, work: Path, *, palette: Path | None = None,
           synth: Callable | None = None, inspect: Callable | None = None) -> list[dict]:
    """Cache speech per paragraph and take. Keep assembly timing outside speech keys."""
    from .chapter_text import _prepare_speech_text
    from .tts_providers.registry import canonical_name

    if inspect is None:
        from .narration_quality import inspect_clip
        inspect = inspect_clip
    base = AudiobookConfig.from_dict(settings)
    validate(base)
    stressed = ((base.tts_options or {}).get("dialogue_delivery") == "directed"
                and stresses_words(canonical_name(base.tts_provider_name)))
    if synth is None:
        if base.voice_transcript and palette is None:
            from .voice_inputs import _resolve_voice_transcript
            import logging
            _resolve_voice_transcript(base, logging.getLogger(__name__).warning)
        from .tts_preview import preview_tts
        synth = preview_tts
    if "voicedesign" in base.tts_model_name.lower() and any(r.get("takes", 1) > 1 for r in rows):
        raise ValueError("Use a fixed voice or clone for multiple takes")
    work.mkdir(parents=True, exist_ok=True)
    voices: dict[str, tuple[AudiobookConfig, str]] = {}
    reports = []
    for row in rows:
        style = row["style"]
        if style not in voices:
            voice = _voice(base, palette, style)
            voices[style] = voice, _fingerprint(voice)
        config, fingerprint = voices[style]
        text = _prepare_speech_text(row.get("spoken_text", row["text"]), config,
                                    contextual="spoken_text" not in row)
        candidates = []
        direction = style
        if stressed:
            direction = with_emphasis(style, row["text"], row.get("emphasis") or ())
        with delivery_scope(direction):
            for take in range(1, row.get("takes", 1) + 1):
                key = json.dumps(["v1", row["id"], text, direction, fingerprint, take])
                path = work / (sha256(key.encode()).hexdigest() + ".wav")
                attempt = config
                if take > 1 and config.seed is not None and int(config.seed) >= 0:
                    attempt = retake_config(config, take=take)
                report = _take(path, lambda: synth(text, attempt), inspect)
                candidates.append(dict(report, path=str(path), take=take))
        # Prefer a clean take. Artistic choices belong to the listener.
        chosen = (candidates[row["take"] - 1] if "take" in row else
                  min(candidates, key=lambda item: len(item["flags"])))
        reports.append({**chosen, "flags": list(chosen["flags"]), "id": row["id"],
                        "pause_after_ms": row["pause_after_ms"], "candidates": candidates})
    return reports


def main() -> None:
    """Render one source with a flat settings JSON or a saved progress file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("settings", type=Path)
    parser.add_argument("output", type=Path)
    for option in ("script", "palette", "room-tone", "work"):
        parser.add_argument("--" + option, type=Path)
    parser.add_argument("--master", action="store_true")
    parser.add_argument("--check", action="store_true", help="validate without TTS")
    args = parser.parse_args()
    rows = read_script(args.source, args.script)
    raw = json.loads(args.settings.read_text(encoding="utf-8-sig"))
    settings = raw.get("settings", raw)
    base = AudiobookConfig.from_dict(settings)
    validate(base)
    for style in {row["style"] for row in rows}:
        _voice(base, args.palette, style)
    if args.output.suffix.lower() != ".wav":
        parser.error("output must end in .wav")
    work = args.work or args.output.with_suffix(".takes")
    protected = [args.source, args.settings, args.script, args.room_tone, base.voice_file,
                 base.voice_preset, base.tts_options.get("emo_audio_prompt")]
    if args.palette:
        protected.extend(args.palette / f"{style}.wav" for style in STYLES)
    targets = {args.output.resolve(), (work / "report.json").resolve()}
    if any(Path(path).resolve() in targets for path in protected if path):
        parser.error("use separate files for inputs, output and work report")
    if args.check:
        print(f"Validated {len(rows)} paragraphs")
        return
    from .narration_quality import continuity
    from .narration_studio import assemble
    args.output.parent.mkdir(parents=True, exist_ok=True)
    reports = render(rows, settings, work, palette=args.palette)
    continuity(reports)
    (work / "report.json").write_text(json.dumps(reports, indent=2, allow_nan=False),
                                      encoding="utf-8")
    assemble([(Path(r["path"]), r["pause_after_ms"]) for r in reports], args.output,
             room_tone=args.room_tone, master=args.master)


if __name__ == "__main__":
    main()
