"""
audiobook_factory/config.py
===========================
The run configuration shared by the pipeline, the UI, the CLI and the API.

* ``AudiobookConfig`` — every setting of a run, with ``from_dict`` migration.
* ``validate`` — rejects values the pipeline cannot use, with one clear
  message.
* ``CancelToken`` — the flag a Cancel button sets to stop a run.

``audiobook_factory.pipeline`` re-exports these names for older imports.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import MISSING, dataclass, field, fields

logger = logging.getLogger(__name__)

_CONFIG_SCHEMA_VERSION: int = 7
# Increment this integer whenever AudiobookConfig fields are added,
# removed, or renamed. Used to detect stale generation_progress.json
# files from older versions.

_RETIRED_PROVIDERS: frozenset[str] = frozenset({"vibevoice", "vibe-voice", "vibevoice-1.5b"})
# Providers that existed in earlier releases; configs naming them still load.

_VALID_QUANTIZATION_MODES: frozenset[str] = frozenset({"none", "int8"})
_VALID_OUTPUT_FORMATS: tuple[str, ...] = (
    "mp3", "wav", "flac", "m4b", "m4a", "aac", "ogg", "webm", "mp4", "mov"
)
_VALID_VERIFY_MODES: tuple[str, ...] = ("off", "duration", "asr")
# chunks: one chapter at a time, every GPU shares its chunks.
# chapters: one chapter per GPU.
# auto: each chapter gets as many GPUs as it has batches to fill (default).
_VALID_PARALLEL_MODES: tuple[str, ...] = ("chunks", "chapters", "auto")

# Range of FFmpeg's atempo filter in a single stage.
_MIN_SPEED: float = 0.5
_MAX_SPEED: float = 2.0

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
    batch_size:               int   = 0        # TTS chunks per forward pass; 0 = size from free VRAM

    # ── Narration quality ─────────────────────────────────────────────────────
    pack_sentences:           bool  = True     # Speak a paragraph's sentences together (up to max_len) for natural prosody
    normalize_speech_text:    bool  = True     # Rewrite numerals, currency, dates, abbreviations into speakable form
    verify_chunks:            str   = "duration"  # "off" | "duration" | "asr" — check each chunk and re-synthesize failures
    verify_max_retries:       int   = 2        # Re-synthesis attempts for a chunk that fails verification
    verify_asr_model:         str   = "openai/whisper-large-v3-turbo"  # Whisper model for verify_chunks="asr"
    verify_max_wer:           float = 0.3      # Transcript error rate above which a chunk is rejected

    # ── Pronunciation fixes ───────────────────────────────────────────────────
    # { regex_pattern: replacement }  applied before TTS
    pronunciation_map:   dict  = field(default_factory=dict)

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
        to the default engine here.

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

        # Version check
        incoming_version = data.get("config_version", 0)
        if incoming_version < _CONFIG_SCHEMA_VERSION:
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


def validate(config: AudiobookConfig) -> None:
    """Rejects a config the pipeline cannot run.

    Raises
    ------
    ValueError
        Naming the first invalid field, its value and what is accepted.
    """
    if config.quantization not in _VALID_QUANTIZATION_MODES:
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
    if config.parallel_mode not in _VALID_PARALLEL_MODES:
        raise ValueError(
            f"Invalid parallel_mode '{config.parallel_mode}'. "
            f"Supported options: {sorted(_VALID_PARALLEL_MODES)}"
        )


class CancelToken:
    """Shared flag — the UI Cancel button sets this to stop mid-pipeline."""
    def __init__(self):
        self._cancelled = threading.Event()

    def cancel(self):
        self._cancelled.set()

    @property
    def is_cancelled(self) -> bool:
        return self._cancelled.is_set()
