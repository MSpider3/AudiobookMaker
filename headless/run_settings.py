"""Turns a progress JSON, a book file and the flags into one checked AudiobookConfig."""
from __future__ import annotations

import base64
import dataclasses
import json
import os
import re
from typing import Any, Iterable

from audiobook_factory.config import (
    _FALSE_WORDS, _TRUE_WORDS, DIRECTED_NARRATION_MODES, NARRATION_MODES, OUTPUT_PRESETS, QUALITY_PRESETS, AudiobookConfig, apply_preset,
)
from audiobook_factory.progress_io import read_progress_file
from headless.console import _CliError, _info, _warn
from headless.engines import _canonical_provider, _parse_tts_options, _provider_info


_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PROGRESS_FILE_NAME: str = "generation_progress.json"
_DEFAULT_OUTPUT_ROOT: str = os.path.join(_ROOT, "audiobook_output")

# Only these names, and only next to the output, the JSON and the book.
_COVER_FILE_NAMES: tuple[str, ...] = ("cover.jpg", "cover.jpeg", "cover.png", "cover.webp")

# Settings that are a one-off instruction, not a property of the book. They
# are honoured from the command line only: a JSON that carries them (the
# pipeline writes the last run's settings back) would otherwise wipe or redo
# finished chapters on every resume.
_ONE_SHOT_SETTINGS: tuple[str, ...] = ("force_reprocess", "redo_chapters", "redo_flagged", "redo_chunks", "redo_takes")

# argparse destination → AudiobookConfig field, for flags that simply replace a value.
_VALUE_FLAGS: tuple[tuple[str, str], ...] = (
    ("output_format", "output_format"),
    ("parallel_mode", "parallel_mode"),
    ("device", "device"),
    ("tts_model_name", "tts_model_name"),
    ("quantization", "quantization"),
    ("language", "language"),
    ("voice_transcript", "voice_transcript"),
    ("speed", "speed"),
    ("temperature", "temperature"),
    ("top_p", "top_p"),
    ("seed", "seed"),
    ("bitrate", "bitrate_kbps"),
    ("sample_rate", "sample_rate"),
    ("channels", "channels"),
    ("pause", "pause"),
    ("para_pause", "para_pause"),
    ("max_len", "max_len"),
    ("batch_size", "batch_size"),
    ("gpu_count", "gpu_count"),
    ("verify", "verify_chunks"),
    ("extended_pronunciation", "extended_pronunciation"),
    ("min_voice_similarity", "verify_min_voice_similarity"),
    ("footnotes", "footnotes"),
    ("contextual_pronunciation", "contextual_pronunciation"),
    ("narration_pacing", "narration_pacing"),
    ("emotional_continuity", "emotional_continuity"),
    ("audio_repair", "audio_repair"),
    ("room_tone", "room_tone"),
    ("voice_polish", "voice_polish"),
)

# argparse destination → (AudiobookConfig field, value set when the flag is present).
_SWITCH_FLAGS: tuple[tuple[str, str, bool], ...] = (
    ("force_reprocess", "force_reprocess", True),
    ("no_resume_chunks", "resume_incomplete_chunks", False),
    ("no_pack_sentences", "pack_sentences", False),
    ("no_normalize_text", "normalize_speech_text", False),
    ("no_pdf_cleanup", "pdf_cleanup", False),
    ("single_file", "single_file_mode", True),
    ("redo_flagged", "redo_flagged", True),
    ("book_credits", "book_credits", True),
    ("retail_check", "retail_check", True),
    ("review_report", "review_report", True),
    ("verify_voice", "verify_voice", True),
    ("no_series_dictionary", "series_dictionary", False),
)

# Settings allowlist for the progress JSON (BUG-R4-C1-A4-H1).
_ALLOWED_QWEN_MODELS: set[str] = {
    "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
    "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
    "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
    "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
}
_SCALAR_TYPES: tuple[type, ...] = (str, int, float, bool, type(None))


class _UntrustedOutputDir(ValueError):
    """The progress JSON names an output_dir outside the allowed directories."""


def _validate_loaded_settings(settings: dict, args: Any, path: str) -> None:
    """Validate untrusted configuration loaded from progress JSON (BUG-R4-C1-A4-H1)."""
    # 1. Provider validation
    from audiobook_factory.tts_providers.registry import canonical_name, is_known_provider, provider_names

    provider = str(settings.get("tts_provider_name", "qwen")).lower().strip()
    if not is_known_provider(provider):
        raise ValueError(
            f"Untrusted or invalid tts_provider_name '{provider}' in progress JSON settings. "
            f"Known engines: {', '.join(provider_names())}."
        )
    provider = canonical_name(provider)

    # 2. Model name validation
    model = str(settings.get("tts_model_name", "Qwen/Qwen3-TTS-12Hz-1.7B-Base")).strip()
    if provider == "qwen":
        if not (model in _ALLOWED_QWEN_MODELS or model.startswith("Qwen/Qwen3-TTS-")):
            raise ValueError(f"Untrusted or invalid tts_model_name '{model}' for Qwen provider in config settings.")
    # Every other provider only loads ids listed in its ProviderInfo.models
    # (BaseTTSProvider.resolve_model_id), so a foreign model name is ignored.

    # 3. Provider options: a flat mapping of scalars, nothing a provider could
    # be made to traverse or execute.
    options = settings.get("tts_options", {})
    if options is None:
        options = {}
    if not isinstance(options, dict):
        raise ValueError("Invalid tts_options in progress JSON settings: expected an object of KEY: VALUE pairs.")
    for key, value in options.items():
        if not isinstance(key, str) or not isinstance(value, _SCALAR_TYPES):
            raise ValueError(
                f"Invalid tts_options entry {key!r} in progress JSON settings: "
                "values must be strings, numbers, booleans or null."
            )

    # 4. Output dir validation
    # If not explicitly overridden by the user via CLI --output-dir, ensure output_dir stays within safe bounds
    if settings.get("output_dir") and not getattr(args, "output_dir", None):
        out_dir = str(settings["output_dir"])
        norm_out = os.path.realpath(os.path.abspath(out_dir))
        allowed_roots = [os.path.realpath(os.path.abspath(_DEFAULT_OUTPUT_ROOT))]
        if path:
            allowed_roots.append(os.path.realpath(os.path.abspath(os.path.dirname(path))))
        if not any(norm_out == r or norm_out.startswith(r + os.sep) for r in allowed_roots):
            raise _UntrustedOutputDir(
                f"Untrusted output_dir '{out_dir}' in progress JSON: path outside allowed output directories."
            )


def _existing_file_arg(value: str, flag: str) -> str:
    """Absolute path of a file given on the command line; fails if it is missing."""
    path = os.path.abspath(os.path.expanduser(value))
    if not os.path.isfile(path):
        raise _CliError(f"{flag}: file not found: {path}")
    return path


def _read_dictionary(value: str) -> list[dict]:
    """Entries of one ``--narration-dictionary`` file."""
    from audiobook_factory.narration_pronunciation import validate_entries

    path = _existing_file_arg(value, "--narration-dictionary")
    try:
        with open(path, encoding="utf-8-sig") as fh:
            entries = json.load(fh)
        validate_entries(entries)
    except (OSError, ValueError) as exc:
        raise _CliError(f"--narration-dictionary: '{path}': {exc}") from exc
    return entries


def _apply_cli_overrides(meta: dict, settings: dict, args: Any) -> None:
    """Writes every flag given on the command line into *meta* / *settings*.

    Uses ``getattr`` throughout so a namespace from an older or partial
    parser still works.
    """
    # One-off instructions never come from the file (see _ONE_SHOT_SETTINGS).
    if settings.get("force_reprocess") and not getattr(args, "force_reprocess", False):
        print(_info(
            "  ℹ️  'force_reprocess' saved in the JSON is not applied, so a resume keeps its "
            "progress — pass --force-reprocess to regenerate everything."
        ))
    for name in _ONE_SHOT_SETTINGS:
        settings.pop(name, None)

    book = getattr(args, "book_path", None) or (
        getattr(args, "book", None) if getattr(args, "config_json", None) else None
    )
    if book:
        meta["book_path"] = settings["book_path"] = _existing_file_arg(book, "--book-path")
    if getattr(args, "voice_file", None):
        meta["voice_file"] = settings["voice_file"] = _existing_file_arg(args.voice_file, "--voice-file")
    if getattr(args, "voice_preset", None):
        settings["voice_preset"] = _existing_file_arg(args.voice_preset, "--voice-preset")
    palette = getattr(args, "voice_palette", None)
    if palette is not None:
        folder = os.path.abspath(os.path.expanduser(palette)) if palette else ""
        if folder and not os.path.isdir(folder):
            raise _CliError(f"--voice-palette: folder not found: {folder}")
        settings["voice_palette"] = folder
    if getattr(args, "voice_file", None) and settings.get("voice_palette"):
        raise _CliError(
            "--voice-file is not used while a voice palette is active. "
            'Add --voice-palette "" to switch the palette off.'
        )
    if getattr(args, "cover_image", None):
        settings["cover_image"] = _existing_file_arg(args.cover_image, "--cover-image")
        # An explicit cover wins over the one embedded in the JSON.
        settings.pop("cover_image_b64", None)
        meta["cover_image_b64"] = ""
    if getattr(args, "output_dir", None):
        settings["output_dir"] = os.path.abspath(os.path.expanduser(args.output_dir))
    # The export writes (and replaces) files there, so a shared JSON must not
    # choose it (same reasoning as output_dir, BUG-R4-C1-A4-H1).
    saved_library = str(settings.pop("abs_library_dir", "") or "").strip()
    if getattr(args, "abs_library_dir", None):
        settings["abs_library_dir"] = os.path.abspath(os.path.expanduser(args.abs_library_dir))
    elif saved_library:
        print(_warn(
            f"  ⚠️  The Audiobookshelf library folder saved in the JSON ({saved_library}) is not used; "
            "pass --abs-library-dir to export there."
        ))

    transcript_file = getattr(args, "voice_transcript_file", None)
    if transcript_file:
        path = _existing_file_arg(transcript_file, "--voice-transcript-file")
        with open(path, encoding="utf-8-sig", errors="replace") as fh:
            settings["voice_transcript"] = fh.read().strip()

    if getattr(args, "narration_dictionary", None):
        settings["narration_dictionary"] = [
            entry for value in args.narration_dictionary for entry in _read_dictionary(value)
        ]
    if getattr(args, "narration_script", None):
        from audiobook_factory.narration_book import read_book_script
        path = _existing_file_arg(args.narration_script, "--narration-script")
        try:
            settings["narration_script"] = read_book_script(path)
        except (OSError, ValueError) as exc:
            raise _CliError(f"--narration-script: could not read '{path}': {exc}") from exc
    elif getattr(args, "no_narration_script", False):
        settings.pop("narration_script", None)

    provider = getattr(args, "provider", None)
    if provider:
        previous = settings.get("tts_provider_name", "qwen")
        if _canonical_provider(previous) != _canonical_provider(provider):
            # The model id and the options were saved for the other engine.
            if settings.get("tts_options"):
                print(_info(
                    f"  ℹ️  Engine changed ({previous} → {provider}): "
                    "engine options saved in the JSON are not carried over."
                ))
            settings.pop("tts_options", None)
            settings.pop("tts_model_name", None)
        settings["tts_provider_name"] = provider

    for dest, field_name in _VALUE_FLAGS:
        value = getattr(args, dest, None)
        if value is not None:
            settings[field_name] = value
    for dest, field_name, value in _SWITCH_FLAGS:
        if getattr(args, dest, False):
            settings[field_name] = value
    if getattr(args, "redo", None):
        settings["redo_chapters"] = list(args.redo)


def _apply_mode_delivery(settings: dict, mode: str | None) -> None:
    """Sets the engine option of the reading style."""
    if not mode:
        return
    from audiobook_factory.narration_delivery import mode_tts_options

    options, note = mode_tts_options(settings, mode in DIRECTED_NARRATION_MODES)
    if options or "tts_options" in settings:
        settings["tts_options"] = options
    if note:
        print(_info(f"  ℹ️  {note}"))


def _finish_settings(
    meta: dict,
    settings: dict,
    args: Any,
    path: str,
    fallback_output_dir: bool,
) -> None:
    """Applies the command line to loaded settings, then validates them."""
    saved_keys = set(settings)
    saved_provider = settings.get("tts_provider_name", "qwen")
    _apply_cli_overrides(meta, settings, args)
    # Whatever the file or the command line carries is the user's choice ...
    explicit = set(settings)
    if _canonical_provider(settings.get("tts_provider_name", "qwen")) != _canonical_provider(saved_provider):
        # ... except sampling values saved for the engine we switched away from.
        explicit = (explicit - saved_keys) | {
            field for dest, field in _VALUE_FLAGS if getattr(args, dest, None) is not None
        }

    # Validate settings against allowlists to prevent settings poisoning
    try:
        _validate_loaded_settings(settings, args, path)
    except _UntrustedOutputDir as exc:
        if not fallback_output_dir:
            raise
        # Typically a JSON exported on another machine: its absolute path
        # means nothing here. The path is never used; the default is.
        print(_warn(f"  ⚠️  {exc}"))
        print(_warn("      Using the default output directory instead (override with --output-dir)."))
        settings.pop("output_dir", None)
        _validate_loaded_settings(settings, args, path)

    settings["tts_provider_name"] = _canonical_provider(settings.get("tts_provider_name", "qwen"))
    # Same engine defaults as the UI; keys the user set stay as they are.
    from audiobook_factory.tts_providers.registry import apply_recommended_settings
    chosen = [(getattr(args, dest, None), presets) for dest, presets in
              (("preset", QUALITY_PRESETS), ("output_preset", OUTPUT_PRESETS), ("narration_mode", NARRATION_MODES))]
    if any(name for name, _ in chosen):
        # Over values saved in the JSON, under flags typed now. Before the engine
        # defaults (the two touch different fields).
        flagged = {f for d, f in _VALUE_FLAGS if getattr(args, d, None) is not None}
        flagged |= {f for d, f, _ in _SWITCH_FLAGS if getattr(args, d, False)}
        for name, presets in chosen:
            if name:
                apply_preset(name, settings, flagged, presets)
    apply_recommended_settings(settings["tts_provider_name"], settings, explicit)
    pairs = getattr(args, "tts_option", None)
    typed = _parse_tts_options(settings["tts_provider_name"], list(pairs)) if pairs else {}
    if typed:
        settings["tts_options"] = {**(settings.get("tts_options") or {}), **typed}
    # The style sees what was typed, so it keeps an emotion source given there ...
    _apply_mode_delivery(settings, getattr(args, "narration_mode", None))
    if typed:
        # ... and a typed value still wins over the style.
        settings["tts_options"] = {**(settings.get("tts_options") or {}), **typed}


def _load_config(args: Any, *, fallback_output_dir: bool = False) -> tuple[dict, dict, list[dict], str]:
    """
    Returns (meta, settings, chapters_raw, path).
    meta     — top-level keys: book_title, book_path, voice_file
    settings — the 'settings' sub-dict, with the command line applied
    chapters_raw — the 'chapters' list (may include text/sentences)
    path     — absolute path to the loaded progress JSON

    With ``fallback_output_dir`` an ``output_dir`` outside the allowed
    directories is dropped with a warning (the default directory is used)
    instead of raising.
    """
    path = os.path.abspath(args.config_json)
    try:
        data = read_progress_file(path)
    except FileNotFoundError:
        raise _CliError(f"Config JSON not found: {path}") from None
    except ValueError as exc:
        raise _CliError(str(exc)) from None
    except Exception as exc:
        raise _CliError(f"Failed to read config JSON '{path}': {exc}") from None
    if not isinstance(data, dict):
        raise _CliError(f"Config JSON '{path}' does not contain a JSON object.")

    settings = data.get("settings") or {}
    if not isinstance(settings, dict):
        raise _CliError(f"'settings' in '{path}' is not a JSON object.")
    settings = dict(settings)
    chapters_raw = data.get("chapters") or []
    if not isinstance(chapters_raw, list):
        raise _CliError(f"'chapters' in '{path}' is not a list.")
    chapters_raw = [c for c in chapters_raw if isinstance(c, dict)]

    meta = {
        "book_title":  data.get("book_title") or settings.get("book_title") or "Audiobook",
        "book_path":   data.get("book_path", "") or "",
        "voice_file":  data.get("voice_file", "") or "",
        "cover_image_b64": data.get("cover_image_b64", "") or "",
        "_json_dir":   os.path.dirname(path),
    }

    _finish_settings(meta, settings, args, path, fallback_output_dir)
    return meta, settings, chapters_raw, path


def _load_book_settings(args: Any) -> tuple[dict, dict, list[dict], str]:
    """Builds (meta, settings, chapters_raw, path) for a ``--book`` run with no JSON.

    Settings are the defaults plus the command line; the chapter list is
    empty, so the chapters are extracted from the book.
    """
    book = _existing_file_arg(args.book, "--book")
    title = ""
    author = ""
    span = (0, 0)
    try:
        from audiobook_factory.credits import chapter_span
        from audiobook_factory.text_extractor import scan
        # Same cleanup as the extraction, so a PDF's chapter numbers agree.
        scanned = scan(book, pdf_cleanup=not getattr(args, "no_pdf_cleanup", False))
        title = (scanned.title or "").strip()
        author = (scanned.author or "").strip()
        span = chapter_span(scanned.chapters)
    except Exception as exc:
        print(_warn(f"  ⚠️  Could not read the book's metadata ({exc}); using the file name as title."))
    if not title:
        title = os.path.splitext(os.path.basename(book))[0]

    meta = {
        "book_title": title,
        "book_path": book,
        "voice_file": "",
        "cover_image_b64": "",
        "_json_dir": "",
    }
    from audiobook_factory.config import _CONFIG_SCHEMA_VERSION
    settings: dict = {"book_path": book, "config_version": _CONFIG_SCHEMA_VERSION}
    # Credits go round the whole book only, not round a --chapters selection.
    settings["book_first_chapter"], settings["book_last_chapter"] = span
    if author:
        settings["author"] = author
    from audiobook_factory.book_metadata import read_epub_metadata
    settings.update(read_epub_metadata(book))
    _finish_settings(meta, settings, args, "", False)
    # --book is the book of this run, whatever --book-path says.
    meta["book_path"] = settings["book_path"] = book
    return meta, settings, [], ""


def _coerce_setting(name: str, value: Any, default: Any) -> Any:
    """Converts a JSON value to the type of the config field's default."""
    if name == "narration_script" and (
        not isinstance(value, list) or any(not isinstance(row, dict) for row in value)
    ):
        raise ValueError("Invalid narration_script in settings: expected a list of JSON objects.")
    if isinstance(default, bool):
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        if isinstance(value, str):
            low = value.strip().lower()
            if low in _TRUE_WORDS:
                return True
            if low in _FALSE_WORDS:
                return False
        raise ValueError(f"Invalid value for '{name}' in settings: {value!r} is not a boolean.")
    try:
        if isinstance(default, int):
            if isinstance(value, bool):
                return int(value)
            return value if isinstance(value, int) else int(float(value))
        if isinstance(default, float):
            return float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"Invalid value for '{name}' in settings: {value!r} is not a number.") from None
    if isinstance(default, str):
        if not isinstance(value, _SCALAR_TYPES):
            raise ValueError(f"Invalid value for '{name}' in settings: expected text.")
        return str(value)
    if isinstance(default, (list, dict)):
        if not isinstance(value, type(default)):
            raise ValueError(
                f"Invalid value for '{name}' in settings: expected a {type(default).__name__}."
            )
        return value
    return value


def _coerce_settings(settings: dict) -> dict:
    """Returns the AudiobookConfig fields found in *settings*, with corrected types.

    ``AudiobookConfig.from_dict`` keeps values as they are; a hand-edited or
    older JSON may hold ``"2"`` or ``2.0`` where an int is expected. ``null``
    means "use the default".
    """
    coerced: dict = {}
    for f in dataclasses.fields(AudiobookConfig):
        if f.name not in settings or settings[f.name] is None:
            continue
        if f.default is not dataclasses.MISSING:
            default = f.default
        elif f.default_factory is not dataclasses.MISSING:
            default = f.default_factory()
        else:
            default = None
        coerced[f.name] = _coerce_setting(f.name, settings[f.name], default)
    return coerced


def _first_usable_path(candidates: Iterable[Any]) -> str:
    """The first candidate that is an existing file, else the first non-empty one."""
    named = [str(c) for c in candidates if c]
    for candidate in named:
        if os.path.isfile(candidate):
            return os.path.abspath(candidate)
    return named[0] if named else ""


def _default_output_dir(book_title: str) -> str:
    """``audiobook_output/<title>`` under the project root."""
    safe_title = re.sub(r'[\\/\*\?:"<>|\x00-\x1f]', "", str(book_title)).strip().strip(".")
    return os.path.join(_DEFAULT_OUTPUT_ROOT, safe_title or "Audiobook")


def _find_cover_file(directory: str | None) -> str | None:
    """A ``cover.*`` image directly inside *directory*, if there is one."""
    if not directory or not os.path.isdir(directory):
        return None
    for name in _COVER_FILE_NAMES:
        candidate = os.path.join(directory, name)
        if os.path.isfile(candidate):
            return candidate
    return None


def _write_cover(data: bytes, output_dir: str) -> str:
    """Saves cover bytes into the output directory; returns the file path."""
    extension = ".png" if data[:8] == b"\x89PNG\r\n\x1a\n" else ".jpg"
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "cover" + extension)
    with open(path, "wb") as fh:
        fh.write(data)
    return path


def _resolve_cover_image(
    meta: dict,
    settings: dict,
    output_dir: str,
    book_path: str,
    write: bool = True,
) -> tuple[str | None, str]:
    """Finds the cover for this book; returns ``(path, where it came from)``.

    Looked for, in order: the configured file; the image embedded in the
    JSON; a ``cover.*`` file in the output directory, next to the JSON; the
    cover inside the book file; a ``cover.*`` file next to the book. Nothing
    else is searched — in particular not the current directory, where the
    first image or EPUB found would belong to whatever book lives there.

    With ``write=False`` nothing is saved to disk, and a cover that would
    have to be written first is reported with a ``None`` path.
    """
    explicit = settings.get("cover_image")
    if explicit and os.path.isfile(str(explicit)):
        return os.path.abspath(str(explicit)), "configured file"

    cover_b64 = settings.get("cover_image_b64") or meta.get("cover_image_b64")
    if cover_b64:
        try:
            data = base64.b64decode(cover_b64)
            if not data:
                raise ValueError("empty image data")
            if not write:
                return None, "embedded in the JSON (saved when the run starts)"
            return _write_cover(data, output_dir), "embedded in the JSON"
        except Exception as exc:
            print(_warn(f"  ⚠️  Could not decode the cover image embedded in the JSON: {exc}"))

    for directory, label in ((output_dir, "output directory"), (meta.get("_json_dir"), "next to the JSON")):
        found = _find_cover_file(directory)
        if found:
            return found, label

    if book_path and os.path.isfile(book_path):
        try:
            from audiobook_factory.text_extractor import scan
            data = scan(book_path).cover_data
        except Exception:
            data = None
        if data:
            if not write:
                return None, "inside the book file (saved when the run starts)"
            return _write_cover(data, output_dir), "inside the book file"
        found = _find_cover_file(os.path.dirname(os.path.abspath(book_path)))
        if found:
            return found, "next to the book file"

    return None, ""


def _build_audiobook_config(meta: dict, settings: dict, write_cover: bool = True) -> AudiobookConfig:
    """Builds the run's AudiobookConfig.

    Every field comes from ``AudiobookConfig.from_dict(settings)``, so a
    field added to the config later round-trips without a change here. Only
    what depends on this machine is resolved on top: the title, the book /
    voice / cover paths and the output directory.
    """
    from audiobook_factory.config import _CONFIG_SCHEMA_VERSION

    cfg = AudiobookConfig.from_dict(_coerce_settings(settings))
    # from_dict has applied the migrations; what is written back is current.
    cfg.config_version = _CONFIG_SCHEMA_VERSION
    # The CLI's preview is --dry-run; a "preview" flag left in an exported
    # JSON must not turn a real run into one that generates nothing.
    cfg.preview_mode = False

    cfg.book_title = str(meta.get("book_title") or cfg.book_title or "Audiobook")
    cfg.book_path = _first_usable_path([settings.get("book_path"), meta.get("book_path")])
    cfg.voice_file = _first_usable_path([settings.get("voice_file"), meta.get("voice_file")])

    if settings.get("output_dir"):
        cfg.output_dir = os.path.abspath(os.path.expanduser(str(settings["output_dir"])))
    else:
        cfg.output_dir = _default_output_dir(cfg.book_title)

    for name in ("voice_preset", "voice_palette"):
        value = getattr(cfg, name, "")
        if value:
            setattr(cfg, name, os.path.abspath(os.path.expanduser(str(value))))

    # The model id is only honoured when the engine lists it; show (and save)
    # what will really be loaded.
    try:
        info = _provider_info(cfg.tts_provider_name)
    except Exception:
        info = None
    if info is not None and info.models and cfg.tts_model_name not in info.models:
        if "tts_model_name" in settings:
            print(_warn(
                f"  ⚠️  Model '{cfg.tts_model_name}' is not offered by engine "
                f"'{cfg.tts_provider_name}'; using its default '{info.default_model}'."
            ))
        cfg.tts_model_name = info.default_model

    cfg.cover_image, source = _resolve_cover_image(
        meta, settings, cfg.output_dir, cfg.book_path, write=write_cover
    )
    meta["_cover_source"] = source
    return cfg
