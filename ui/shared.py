"""Constants, temp files and small helpers used by every part of the page."""
from __future__ import annotations

import atexit
import io
import os
import re
import shutil
import tempfile
import threading
import zipfile
from typing import Any, Callable

import soundfile as sf

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_OUTPUT_DIR = os.path.join(_ROOT, "audiobook_output")
os.makedirs(_OUTPUT_DIR, exist_ok=True)

_PROGRESS_FILE_NAME: str = "generation_progress.json"
_LOG_FILE_NAME: str = "generation_log.txt"
_OWNER_FILE_NAME: str = ".abm_owner"

_MULTI_USER_ENV: str = "ABM_MULTI_USER"
_SHOW_MOCK_ENV: str = "ABM_SHOW_MOCK_PROVIDER"
_SKIP_ENGINE_CHECK_ENV: str = "ABM_SKIP_ENGINE_CHECK"
_API_URL_ENV: str = "ABM_API_URL"
_API_SECRET_ENV: str = "ABM_API_SECRET"
_DEFAULT_API_URL: str = "http://127.0.0.1:8000"
_API_HEALTH_TIMEOUT_SEC: float = 1.0
_API_SPEC_TTL_SEC: float = 60.0
_API_POLL_INTERVAL_SEC: float = 3.0

# Generation log / progress streaming.
_LOG_TAIL_LINES: int = 400
_STREAM_POLL_SEC: float = 0.25
_STREAM_HEARTBEAT_SEC: float = 1.0
_ETA_WINDOW_SEC: float = 180.0
_ETA_MIN_SPAN_SEC: float = 5.0

_AUDIO_EXTENSIONS: tuple[str, ...] = (
    ".mp3", ".m4b", ".m4a", ".flac", ".wav", ".ogg", ".aac", ".webm", ".mp4", ".mov",
)
_BOOK_FILE_TYPES: tuple[str, ...] = (".epub", ".mobi", ".azw3", ".azw", ".pdf", ".docx", ".odt", ".txt", ".html", ".htm", ".md", ".markdown")
_OUTPUT_FORMATS: tuple[str, ...] = ("mp3", "m4b", "flac", "wav")
_SAMPLE_RATES: tuple[int, ...] = (22050, 24000, 44100, 48000)
_BITRATES: tuple[int, ...] = (64, 96, 128, 192, 256, 320)
_CHANNELS: tuple[int, ...] = (1, 2)
_QUANTIZATIONS: tuple[str, ...] = ("none", "int8")
_PARALLEL_MODES: tuple[str, ...] = ("chunks", "chapters", "auto")
_FOOTNOTE_MODES: tuple[str, ...] = ("skip", "inline", "end")
_VERIFY_CHOICES: tuple[tuple[str, str], ...] = (
    ("Off", "off"),
    ("Duration check (free)", "duration"),
    ("Whisper transcript check (slower, ~2 GB VRAM)", "asr"),
    ("Whisper check of difficult chunks only (much cheaper on long books, ~2 GB VRAM)", "difficult"),
)
_ASR_MODELS: tuple[str, ...] = (
    "openai/whisper-large-v3-turbo",
    "openai/whisper-large-v3",
    "openai/whisper-medium",
    "openai/whisper-small",
    "openai/whisper-base",
)
_PREPROCESS_SAMPLE_RATES: tuple[int, ...] = (16000, 22050, 24000, 44100, 48000)
# Offered when an engine does not publish a language list.
_FALLBACK_LANGUAGES: tuple[str, ...] = (
    "English", "Chinese", "Japanese", "Korean", "French", "Spanish", "Italian", "German",
)
# (minimum, maximum, step) of every numeric control; restoring a saved value
# clamps it into this range.
_RANGES: dict[str, tuple[float, float, float]] = {
    "lufs": (-24, -14, 1),
    "temperature": (0.05, 2.0, 0.05),
    "top_p": (0.05, 1.0, 0.05),
    "top_k": (0, 200, 1),
    "repetition_penalty": (0.8, 2.0, 0.05),
    "speed": (0.5, 2.0, 0.05),
    "pause": (0.0, 2.0, 0.1),
    "para_pause": (0.0, 3.0, 0.1),
    "max_len": (100, 600, 1),
    "true_peak": (-6.0, -0.5, 0.1),
    "verify_max_retries": (0, 5, 1),
    "verify_max_wer": (0.05, 1.0, 0.05),
    "verify_min_voice_similarity": (0.1, 0.95, 0.05),
    "batch_size": (0, 64, 1),
    "gpu_count": (0, 16, 1),
    "vram_headroom_gb": (0.0, 16.0, 0.5),
    "max_chapter_retries": (0, 5, 1),
}

_MATTER_SUFFIX: str = " (front/back matter)"
_WORDS_SUFFIX_RE = re.compile(r"\s+\(~[\d,]+\s*words\)\s*$")
_LABEL_NUM_RE = re.compile(r"^\s*(\d+)\.\s")
_UNSAFE_TITLE_CHARS_RE = re.compile(r'[\\/*?:"<>|\x00-\x1f]')

_DEFAULT_TEST_TEXT: str = "In the beginning, there was only darkness — and then, a single flame."


class _UiError(Exception):
    """A problem the user can act on; the message is shown as it is."""


def _env_flag(name: str) -> bool:
    """True when the environment variable *name* is set to a truthy value."""
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


_ui_temp_root: str | None = None
_ui_temp_lock = threading.Lock()


def _ui_temp_dir() -> str:
    """A private temp directory of this process, removed at exit."""
    global _ui_temp_root
    with _ui_temp_lock:
        if _ui_temp_root is None or not os.path.isdir(_ui_temp_root):
            _ui_temp_root = tempfile.mkdtemp(prefix="abm_ui_")
            atexit.register(shutil.rmtree, _ui_temp_root, True)
        return _ui_temp_root


def _temp_file(name: str) -> str:
    """Path for a new download named *name*, in a directory of its own.

    Each call gets a fresh directory, so two sessions never write the same
    path while both keep the readable file name.
    """
    directory = tempfile.mkdtemp(dir=_ui_temp_dir())
    return os.path.join(directory, os.path.basename(name) or "file")


def _file_path(obj: Any) -> str:
    """Path of an uploaded file, whatever shape Gradio passed it in."""
    if not obj:
        return ""
    if isinstance(obj, str):
        return obj
    if isinstance(obj, dict):
        return str(obj.get("path") or obj.get("name") or "")
    return str(getattr(obj, "name", "") or getattr(obj, "path", "") or "")


def _bytes_to_gradio_audio(wav_bytes: bytes) -> tuple[int, Any]:
    """Convert raw WAV bytes to (sample_rate, numpy_array) for gr.Audio."""
    audio, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    return sr, audio


def _make_zip(files: list[str]) -> str:
    """Packs *files* into a new ZIP and returns its path.

    Audio is already compressed, so the entries are stored, not deflated.
    """
    zip_path = _temp_file("AudiobookMaker_output.zip")
    used: set[str] = set()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED, allowZip64=True) as zf:
        for f in files:
            if not f or not os.path.isfile(f):
                continue
            name = os.path.basename(f)
            stem, ext = os.path.splitext(name)
            counter = 2
            while name in used:
                name = f"{stem} ({counter}){ext}"
                counter += 1
            used.add(name)
            zf.write(f, name)
    return zip_path


def _num(value: Any, default: Any, cast: Callable[[Any], Any] = float) -> Any:
    """Casts a UI value to a number, using *default* for None / junk."""
    if value is None or value == "" or isinstance(value, bool):
        return default
    try:
        return cast(value)
    except (TypeError, ValueError):
        return default


def _clamp(key: str, value: Any, default: Any, cast: Callable[[Any], Any] = float) -> Any:
    """Casts *value* and clamps it into the range of the control *key*."""
    number = _num(value, default, float)
    low, high, _step = _RANGES[key]
    number = min(high, max(low, number))
    return cast(number)


def _one_of(value: Any, choices: Any, default: Any) -> Any:
    """Returns *value* when it is one of *choices*, else *default*.

    Numbers saved as strings ("24000") match their numeric choice.
    """
    allowed = [c[1] if isinstance(c, tuple) else c for c in choices]
    if value in allowed and not isinstance(value, bool):
        return value
    for candidate in allowed:
        if str(candidate).lower() == str(value).strip().lower():
            return candidate
    return default


def _safe_title(book_title: str | None) -> str:
    """Folder name for a book title (never empty, never a path)."""
    name = _UNSAFE_TITLE_CHARS_RE.sub("", str(book_title or "")).strip().strip(".").strip()
    return name or "audiobook"


def _book_output_dir(book_title: str | None) -> str:
    """Output folder of a book: ``audiobook_output/<title>``."""
    return os.path.join(_OUTPUT_DIR, _safe_title(book_title))


def _progress_path(book_title: str | None) -> str:
    return os.path.join(_book_output_dir(book_title), _PROGRESS_FILE_NAME)
