"""
audiobook_factory/config.py
===========================
The run configuration shared by the pipeline, the UI, the CLI and the API.

* ``AudiobookConfig`` — every setting of a run, with ``from_dict`` migration.
* ``validate`` — rejects values the pipeline cannot use, with one clear
  message; every entry point calls it, so they all reject the same input.
* ``coerce_option`` — casts an engine option (``tts_options``) value to the
  kind its provider declares.
* ``CancelToken`` — the flag a Cancel button sets to stop a run.

``audiobook_factory.pipeline`` re-exports these names for older imports.
"""
from __future__ import annotations

import logging
import math
import os
import threading
from dataclasses import MISSING, dataclass, field, fields, replace
from typing import Any

logger = logging.getLogger(__name__)

_CONFIG_SCHEMA_VERSION: int = 8
# Increment this integer whenever AudiobookConfig fields are added,
# removed, or renamed. Used to detect stale generation_progress.json
# files from older versions.

_RETIRED_PROVIDERS: frozenset[str] = frozenset({"vibevoice", "vibe-voice", "vibevoice-1.5b"})
# Providers that existed in earlier releases; configs naming them still load.

_VALID_QUANTIZATION_MODES: frozenset[str] = frozenset({"none", "int8"})
_VALID_OUTPUT_FORMATS: tuple[str, ...] = (
    "mp3", "wav", "flac", "m4b", "m4a", "aac", "ogg", "webm", "mp4", "mov"
)
_VALID_VERIFY_MODES: tuple[str, ...] = ("off", "duration", "asr", "difficult")
_VALID_FOOTNOTE_MODES: tuple[str, ...] = ("skip", "inline", "end")
_VALID_ROOM_TONE_MODES: tuple[str, ...] = ("off", "auto")
_VALID_VOICE_POLISH_MODES: tuple[str, ...] = ("off", "light")
# chunks: one chapter at a time, every GPU shares its chunks.
# chapters: one chapter per GPU.
# auto: each chapter gets as many GPUs as it has batches to fill (default).
_VALID_PARALLEL_MODES: tuple[str, ...] = ("chunks", "chapters", "auto")

# Range of FFmpeg's atempo filter in a single stage.
_MIN_SPEED: float = 0.5
_MAX_SPEED: float = 2.0

# Numeric fields and their accepted (low, high) range; None = unbounded.
# Sources: speed = the atempo clamp above; lufs / true_peak = the ranges of
# FFmpeg's loudnorm filter (I, TP); sample_rate / bitrate_kbps = what the
# encoders accept; top_p is a probability; the rest only need to be >= 0
# (or >= 1 for max_len, which the chunk planner floors at 1).
_NUMERIC_RANGES: dict[str, tuple[float | None, float | None]] = {
    "speed": (_MIN_SPEED, _MAX_SPEED),
    "temperature": (0.0, None),
    "top_p": (0.0, 1.0),
    "top_k": (0, None),
    "repetition_penalty": (0.0, None),
    "max_len": (1, None),
    "pause": (0.0, None),
    "para_pause": (0.0, None),
    "lufs": (-70, -5),
    "true_peak": (-9.0, 0.0),
    "bitrate_kbps": (8, 512),
    "sample_rate": (8000, 192000),
    "gpu_count": (0, None),
    "batch_size": (0, None),
    "vram_headroom_gb": (0.0, None),
    "max_chapter_retries": (0, None),
    "verify_max_retries": (0, None),
    "verify_max_wer": (0.0, None),
    "verify_min_voice_similarity": (-1.0, 1.0),
}
_VALID_CHANNELS: tuple[int, ...] = (1, 2)

# Named bundles of existing config fields (no new fields). Only the fields a
# preset lists are touched. "balanced" is the shipped default. None sets
# sampling values (temperature ...): those belong to the engine's
# recommended_settings, so presets and engine defaults never compete.
# batch_size stays 0 (size from free VRAM) in every preset.
QUALITY_PRESETS: dict[str, dict[str, Any]] = {
    "fast": {
        "description": "No chunk check and one chapter retry: quickest, for drafts.",
        "settings": {"verify_chunks": "off", "max_chapter_retries": 1},
    },
    "balanced": {
        "description": "Duration/silence check, two retries: the default.",
        "settings": {"verify_chunks": "duration", "verify_max_retries": 2, "max_chapter_retries": 2},
    },
    "best": {
        "description": "Whisper transcript check, more retries: slowest, fewest misreadings.",
        "settings": {"verify_chunks": "asr", "verify_max_retries": 3, "max_chapter_retries": 3},
    },
}


# Ready-made output settings, same shape as QUALITY_PRESETS.
OUTPUT_PRESETS: dict[str, dict[str, Any]] = {
    "phone": {
        "description": "Small M4B with chapters, mono, 64 kbps.",
        "settings": {"output_format": "m4b", "single_file_mode": True, "channels": 1, "bitrate_kbps": 64},
    },
    "natural": {
        "description": "MP3 128 kbps, gentle -18 LUFS, -2 dBTP.",
        "settings": {"output_format": "mp3", "bitrate_kbps": 128, "lufs": -18, "true_peak": -2.0},
    },
    "archive": {
        "description": "Lossless FLAC.",
        "settings": {"output_format": "flac"},
    },
    "retail": {
        "description": "MP3 192 kbps, 44.1 kHz mono, retail check and credits on.",
        # -20 LUFS puts speech near -20 dBFS RMS, inside retail_check's -23 to -18 window;
        # -3.5 dBTP leaves room for MP3 overshoot under its -3 dB peak limit.
        "settings": {
            "output_format": "mp3", "bitrate_kbps": 192, "sample_rate": 44100, "channels": 1,
            "lufs": -20, "true_peak": -3.5, "single_file_mode": False, "retail_check": True, "book_credits": True,
        },
    },
}


# How the book is read, same shape again. The engine's own per-line delivery
# (a tts_options entry, not a field) goes with the DIRECTED_NARRATION_MODES:
# see narration_delivery.mode_tts_options.
NARRATION_MODES: dict[str, dict[str, Any]] = {
    "classic": {
        "description": "Plain reading, as before.",
        "settings": {"narration_pacing": False, "contextual_pronunciation": False, "emotional_continuity": False},
    },
    "natural": {
        "description": "Pauses that follow the text, and clear English words said the right way.",
        "settings": {"narration_pacing": True, "contextual_pronunciation": True, "emotional_continuity": False},
    },
    "expressive": {
        "description": "Natural, plus mood carried over lines and the engine's own delivery of dialogue.",
        "settings": {"narration_pacing": True, "contextual_pronunciation": True, "emotional_continuity": True},
    },
    "studio": {
        "description": "Expressive, plus a Whisper check, a review report, click and silence repair "
                       "and a light voice polish. Slowest.",
        "settings": {"narration_pacing": True, "contextual_pronunciation": True, "emotional_continuity": True,
                     "verify_chunks": "asr", "review_report": True, "audio_repair": True, "voice_polish": "light"},
    },
}
DIRECTED_NARRATION_MODES: frozenset[str] = frozenset({"expressive", "studio"})


# Engines retry a cut-off line with seed + 1, + 2, ... on their own, so the next take starts well past those.
_TAKE_SEED_STEP: int = 1000


def retake_config(config: AudiobookConfig, *, attempt: int = 0, take: int = 1) -> AudiobookConfig:
    """*config* with the fixed seed of another attempt or take; ``narrator_seed`` keeps an invented voice the same."""
    return replace(
        config, seed=int(config.seed) + attempt + (take - 1) * _TAKE_SEED_STEP,
        tts_options={**(config.tts_options or {}), "narrator_seed": int(config.seed)},
    )


def apply_preset(
    name: str, settings: dict, explicit: set[str] | None = None,
    presets: dict[str, dict[str, Any]] = QUALITY_PRESETS,
) -> dict:
    """Fills *settings* with the preset's values (mutated and returned).

    Keys in *explicit* (what the user set on purpose) are never overwritten.
    Call it before ``registry.apply_recommended_settings``; the two touch
    disjoint fields, so the order only matters if a preset ever gains one.

    Raises
    ------
    ValueError
        If *name* is not in *presets*.
    """
    if name not in presets:
        raise ValueError(f"Unknown preset '{name}'. Supported options: {sorted(presets)}")
    for key, value in presets[name]["settings"].items():
        if key not in (explicit or ()):
            settings[key] = value
    return settings


# Words accepted for a boolean engine option (and CLI setting).
_TRUE_WORDS: frozenset[str] = frozenset({"1", "true", "yes", "on", "y"})
_FALSE_WORDS: frozenset[str] = frozenset({"0", "false", "no", "off", "n", ""})


@dataclass
class AudiobookConfig:
    # ── Config version ────────────────────────────────────────────────────────
    config_version:      int   = _CONFIG_SCHEMA_VERSION

    # ── Book metadata ─────────────────────────────────────────────────────────
    book_title:          str   = "Audiobook"
    author:              str   = "Unknown Author"
    language:            str   = "English"
    cover_image:         str | None = None
    book_path:           str   = ""
    narrator:            str   = ""
    series:              str   = ""
    series_index:        str   = ""       # a string so "1.5" works
    year:                str   = ""
    description:         str   = ""
    abs_library_dir:     str   = ""       # Audiobookshelf library folder; empty = no export

    # ── Output ────────────────────────────────────────────────────────────────
    output_dir:          str   = "./output"
    output_format:       str   = "mp3"    # mp3 | flac | wav | m4b

    # ── Voice ─────────────────────────────────────────────────────────────────
    voice_file:          str   = ""       # path to cloning WAV
    voice_transcript:    str   = ""       # optional text transcript of reference voice for prompt-based cloning

    # ── TTS ───────────────────────────────────────────────────────────────────
    tts_provider_name:   str   = "qwen"   # "qwen" (Qwen3-TTS)
    temperature:         float = 0.3
    top_p:               float = 0.8
    max_len:             int   = 399      # max chars per TTS chunk

    # ── Pacing ────────────────────────────────────────────────────────────────
    pause:               float = 0.5     # seconds between sentences
    para_pause:          float = 1.2     # seconds between paragraphs

    # ── Audio mastering & Encoding ────────────────────────────────────────────
    lufs:                int   = -18
    true_peak:           float = -1.5
    bitrate_kbps:        int   = 64       # Audio encoding bitrate (kbps)
    channels:            int   = 1        # Audio channels (1 = mono, 2 = stereo)

    # ── Studio sound (applied while the chunks are joined; see studio_sound.py) ─
    audio_repair:        bool  = False    # fix clicks, shorten overlong silences, even out chunk loudness
    room_tone:           str   = "off"    # "off" | "auto": fill pauses with the recording's own quiet floor
    voice_polish:        str   = "off"    # "off" | "light": gentle high-pass, de-esser and compression

    # ── Optional extras (both off by default) ─────────────────────────────────
    book_credits:        bool  = False    # speak opening and closing credits as extra chapters
    retail_check:        bool  = False    # write an ACX-style "<Book> - retail check.txt" report (never blocks)
    review_report:       bool  = False    # write "<Book> - review.html" (see review_report.py)
    # Numbers of the book's first and last chapter (0 = unknown: a run counts as the
    # whole book). Credits only go round the whole book, never round a selection.
    book_first_chapter:  int   = 0
    book_last_chapter:   int   = 0

    # ── Parallelism & Hardware Optimization ───────────────────────────────────
    parallel_mode:       str   = "auto"   # "chunks" | "chapters" | "auto"
    gpu_count:           int   = 0       # 0 = auto-detect at runtime
    vram_headroom_gb:    float = 2.0     # GB reserved VRAM headroom for dynamic batching

    # ── Multi-Model Qwen3 ─────────────────────────────────────────────────────
    device:              str   = "cuda"
    tts_model_name:      str   = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
    tts_instruct:        str   = ""       # Natural-language style / voice-design prompt
    tts_timbre:          str   = ""       # Built-in preset speaker (providers with preset voices)
    voice_preset:        str   = ""       # Saved provider voice preset file; replaces voice_file when set
    voice_palette:       str   = ""       # Folder of the narrator's recorded styles (neutral.wav, soft.wav, ...)
    # Provider-specific settings, keyed by ProviderOption.key (see tts_providers/).
    tts_options:         dict  = field(default_factory=dict)

    # ── Modes ─────────────────────────────────────────────────────────────────
    preview_mode:        bool  = False   # show stats, no TTS
    export_text:         bool  = False   # write .txt per chapter
    export_lrc:          bool  = True    # write .lrc timed lyrics
    export_srt:          bool  = False   # write .srt subtitles
    export_vtt:          bool  = False   # write .webvtt subtitles
    single_file_mode:    bool  = False   # combine all into one big file

    # ── Retries & Resilience ──────────────────────────────────────────────────
    max_chapter_retries: int   = 2       # Max retry attempts per chapter on failure
    retry_failed_at_end: bool  = True    # Run a final pass for remaining failed chapters at end of pipeline

    # ── Misc ──────────────────────────────────────────────────────────────────
    force_reprocess:          bool  = False  # When True, forces re-extraction & re-synthesis of all chunks from scratch
    resume_incomplete_chunks: bool  = True   # When True, resumes mid-chapter from last completed chunk using disk cache
    regen_missing:            bool  = True   # When True, regenerates missing/failed chapter audio
    sample_rate:              int   = 24000
    repetition_penalty:       float = 1.05
    top_k:                    int   = 50
    speed:                    float = 1.0
    nfe_step:                 int   = 32
    seed:                     int   = -1
    torch_compile:            bool  = False
    quantization:             str   = "none"   # "none" | "int8"
    selected_chapters:        list  = field(default_factory=list) # Selected chapter titles/labels
    redo_chapters:            list  = field(default_factory=list) # Chapter numbers to regenerate even if completed
    redo_flagged:             bool  = False    # Re-synthesize only the chunks flagged by verification, from the kept chunk cache
    redo_chunks:              dict  = field(default_factory=dict)  # One-shot, from the chunk editor: {chapter: [chunk indices]} to remake; [] rebuilds the chapter from its chunks
    redo_takes:               int   = 0        # One-shot, with redo_chunks: 2 or 3 keeps those chunks' audio and speaks takes up to this many
    batch_size:               int   = 0        # TTS chunks per forward pass; 0 = size from free VRAM

    # ── Narration quality ─────────────────────────────────────────────────────
    pack_sentences:           bool  = True     # Speak a paragraph's sentences together (up to max_len) for natural prosody
    narration_pacing:         bool  = False    # Apply context-aware narration pauses
    emotional_continuity:     bool  = False    # Carry a speaker's mood over the next lines
    speak_together:           bool  = False    # Speak the lines of all chapters in shared batches (short previews)
    normalize_speech_text:    bool  = True     # Rewrite numerals, currency, dates, abbreviations into speakable form
    verify_chunks:            str   = "duration"  # "off" | "duration" | "asr" | "difficult" — check each chunk and re-synthesize failures
    verify_max_retries:       int   = 2        # Re-synthesis attempts for a chunk that fails verification
    verify_asr_model:         str   = "openai/whisper-large-v3-turbo"  # Whisper model for verify_chunks="asr"
    verify_max_wer:           float = 0.3      # Transcript error rate above which a chunk is rejected
    verify_voice:             bool  = False    # Reject chunks that do not sound like the narrator clip (speaker embedding)
    verify_min_voice_similarity: float = 0.5   # Cosine floor for verify_voice; provisional, to be calibrated on Kaggle

    # ── Book text cleanup ─────────────────────────────────────────────────────
    footnotes:                str  = "skip"    # "skip" | "inline" (read after its sentence) | "end" (read under "Notes." at chapter end)
    pdf_cleanup:              bool = True      # PDF: drop page numbers/running headers, join hyphenated words and broken paragraphs

    # ── Pronunciation fixes ───────────────────────────────────────────────────
    # { regex_pattern: replacement }  applied before TTS
    pronunciation_map:   dict  = field(default_factory=dict)
    narration_script: list[dict] | None = field(default=None, repr=False)
    contextual_pronunciation: bool = False
    narration_dictionary: list[dict] = field(default_factory=list, repr=False)
    extended_pronunciation: bool = False  # More two-way words (tear, bow, live ...); needs contextual_pronunciation
    series_dictionary: bool = True        # Use "<series>.dictionary.json" when contextual pronunciation is on

    @classmethod
    def from_dict(cls, data: dict) -> "AudiobookConfig":
        """Constructs AudiobookConfig from a dict, tolerating unknown and
        missing keys.

        Unknown keys are silently dropped. Missing keys use the field's
        default value. A version mismatch logs a warning but does not raise.

        Migration notes: every field added since schema version 1 has a
        default, so older files load unchanged. Version 7 added
        ``voice_preset``, ``tts_options``, ``redo_chapters``, ``batch_size``,
        ``pack_sentences``, ``normalize_speech_text`` and the ``verify_*``
        fields, and retired the ``vibevoice`` provider, which is mapped back
        to the default engine here. Version 8 added ``narration_pacing``.
        If omitted it defaults to false, even for older files. An explicit
        value is kept regardless of the saved schema version.

        Args:
            data: Dict from generation_progress.json settings section.

        Returns:
            Populated AudiobookConfig instance.
        """
        known_fields = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in known_fields}

        if str(filtered.get("tts_provider_name", "")).lower().strip() in _RETIRED_PROVIDERS:
            logger.warning(
                "TTS provider '%s' was removed; falling back to the default engine.",
                filtered["tts_provider_name"],
            )
            filtered["tts_provider_name"] = "qwen"
            filtered.pop("tts_model_name", None)
        if not isinstance(filtered.get("tts_options", {}), dict):
            filtered["tts_options"] = {}
        # Free-text book tags from a hand-edited JSON or an API request: always text.
        for key in _BOOK_TAG_FIELDS:
            if key in filtered and not isinstance(filtered[key], str):
                filtered[key] = "" if filtered[key] is None else str(filtered[key])

        # Version check
        incoming_version = data.get("config_version", 0)
        if incoming_version < _CONFIG_SCHEMA_VERSION:
            filtered["config_version"] = _CONFIG_SCHEMA_VERSION
            logger.warning(
                "generation_progress.json was created with config schema "
                "version %d, current version is %d. Some settings may use "
                "defaults. Re-export config JSON to update.",
                incoming_version,
                _CONFIG_SCHEMA_VERSION,
            )

        return cls(**filtered)

    @classmethod
    def field_summary(cls) -> str:
        """Returns a human-readable summary of all config fields and defaults.

        Used in --dry-run output and error messages to show users what
        settings are available and what their current defaults are.

        Returns:
            Multi-line string, one field per line: "field_name: default_value"
        """
        lines = []
        for f in fields(cls):
            if f.name.startswith("_"):
                continue
            default = f.default if f.default is not MISSING else (
                f.default_factory() if f.default_factory is not MISSING
                else "<required>"
            )
            lines.append(f"  {f.name}: {default!r}")
        return "\n".join(lines)


def _check_range(name: str, value: Any) -> None:
    """Raises ValueError unless *value* is a finite number inside the field's range."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Invalid {name} {value!r}: must be a number.")
    try:
        finite = math.isfinite(value)
    except OverflowError:   # an int too large for a float; its repr may be too long to print
        raise ValueError(f"Invalid {name}: the number is too large.") from None
    if not finite:
        raise ValueError(f"Invalid {name} {value!r}: must be a number.")
    low, high = _NUMERIC_RANGES[name]
    if (low is not None and value < low) or (high is not None and value > high):
        bounds = f"at least {low:g}" if high is None else f"between {low:g} and {high:g}"
        raise ValueError(f"Invalid {name} {value!r}: must be {bounds}.")


def validate(config: AudiobookConfig) -> None:
    """Rejects a config the pipeline cannot run.

    Checks the choice fields (quantization, output_format, verify_chunks,
    parallel_mode, channels) and the numeric ranges in ``_NUMERIC_RANGES``.
    Fields a config object does not have are skipped.

    Raises
    ------
    ValueError
        Naming the first invalid field, its value and what is accepted.
    """
    if getattr(config, "narration_script", None) is not None and not isinstance(config.narration_script, list):
        raise ValueError("narration_script must be a list of reviewed rows")
    for name in ("contextual_pronunciation", "narration_pacing", "emotional_continuity", "audio_repair",
                 "extended_pronunciation", "series_dictionary", "speak_together"):
        if type(getattr(config, name, False)) is not bool:
            raise ValueError(f"{name} must be a boolean")
    if getattr(config, "narration_dictionary", []) != []:
        from .narration_pronunciation import validate_entries
        validate_entries(config.narration_dictionary)
    if not isinstance(config.quantization, str) or config.quantization not in _VALID_QUANTIZATION_MODES:
        raise ValueError(
            f"Invalid quantization mode '{config.quantization}'. "
            f"Supported options: {sorted(_VALID_QUANTIZATION_MODES)}"
        )
    if config.output_format not in _VALID_OUTPUT_FORMATS:
        raise ValueError(
            f"Invalid output_format '{config.output_format}'. "
            f"Supported options: {sorted(_VALID_OUTPUT_FORMATS)}"
        )
    if str(getattr(config, "verify_chunks", "duration")).lower() not in _VALID_VERIFY_MODES:
        raise ValueError(
            f"Invalid verify_chunks '{config.verify_chunks}'. "
            f"Supported options: {list(_VALID_VERIFY_MODES)}"
        )
    if getattr(config, "footnotes", "skip") not in _VALID_FOOTNOTE_MODES:
        raise ValueError(
            f"Invalid footnotes '{config.footnotes}'. Supported options: {list(_VALID_FOOTNOTE_MODES)}"
        )
    for name, modes in (("room_tone", _VALID_ROOM_TONE_MODES), ("voice_polish", _VALID_VOICE_POLISH_MODES)):
        if getattr(config, name, "off") not in modes:
            raise ValueError(f"Invalid {name} '{getattr(config, name)}'. Supported options: {list(modes)}")
    if config.parallel_mode not in _VALID_PARALLEL_MODES:
        raise ValueError(
            f"Invalid parallel_mode '{config.parallel_mode}'. "
            f"Supported options: {sorted(_VALID_PARALLEL_MODES)}"
        )
    channels = getattr(config, "channels", 1)
    if isinstance(channels, bool) or channels not in _VALID_CHANNELS:
        raise ValueError(f"Invalid channels {channels!r}: must be 1 (mono) or 2 (stereo).")
    for name in _NUMERIC_RANGES:
        if hasattr(config, name):
            _check_range(name, getattr(config, name))


def coerce_option(option: Any, value: Any, strict: bool = False) -> Any:
    """Casts an engine option value to the kind its ``ProviderOption`` declares.

    Parameters
    ----------
    option : ProviderOption
        Declares ``key``, ``kind`` (bool | int | float | choice | file | text)
        and ``choices``.
    value : Any
        The raw value (a string from the command line, or a UI value).
    strict : bool
        True (CLI): an unusable value raises ValueError, ints must be written
        as ints and a file must exist. False (UI): an unusable value gives
        None, an unknown boolean word is False and ``"2.7"`` is the int 2.

    Returns
    -------
    Any
        The typed value; None for None, or for an unusable value when not strict.
    """
    if value is None:
        return None
    kind = option.kind
    text = value.strip() if isinstance(value, str) else value
    try:
        if kind == "bool":
            if not isinstance(value, str):
                return bool(value)
            if text.lower() in _TRUE_WORDS:
                return True
            if text.lower() in _FALSE_WORDS or not strict:
                return False
            raise ValueError(f"{value!r} is not a boolean (use true or false).")
        if kind == "int":
            return int(text) if strict else int(float(text))
        if kind == "float":
            return float(text)
    except (TypeError, ValueError, OverflowError):
        if strict:
            raise ValueError(f"{value!r} is not a valid {kind}.") from None
        return None
    if kind == "choice":
        choices = [str(c) for c in (option.choices or ())]
        if not choices or str(text) in choices:
            return str(text)
        if strict:
            raise ValueError(f"{value!r} is not one of {', '.join(choices)}.")
        return None
    if kind == "file" and strict:
        if not text:
            return ""
        path = os.path.abspath(os.path.expanduser(str(text)))
        if not os.path.isfile(path):
            raise ValueError(f"file not found: {path}")
        return path
    return str(value)


_BOOK_TAG_FIELDS: tuple[str, ...] = (
    "narrator", "series", "series_index", "year", "description", "abs_library_dir",
)


class CancelToken:
    """Shared flag — the UI Cancel button sets this to stop mid-pipeline."""
    def __init__(self):
        self._cancelled = threading.Event()
        self.reason = ""   # "session": stopped by the session guard, not by a person

    def cancel(self):
        self._cancelled.set()

    @property
    def is_cancelled(self) -> bool:
        return self._cancelled.is_set()
