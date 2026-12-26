"""What Qwen3-TTS keeps on disk: the shared cache with its lock, small JSON files and saved voice presets."""
from __future__ import annotations

import contextlib
import json
import os
import tempfile
import threading
import time
from typing import Any, Iterator


# ── Voice presets ────────────────────────────────────────────────────────────
_PRESET_FORMAT: str = "abm-qwen3-tts-voice-preset"
_PRESET_FORMAT_VERSION: int = 1
_MAX_PRESET_BYTES: int = 64 * 1024 * 1024
_MAX_PRESET_REF_FRAMES: int = 20000       # far beyond any sane reference clip
_MAX_PRESET_EMBEDDING_DIM: int = 16384
_MAX_PRESET_TEXT_CHARS: int = 20000
_PRESET_META_KEYS: tuple[str, ...] = (
    "format", "format_version", "model_id", "tts_model_size", "tokenizer_type",
    "sample_rate", "speaker_embedding_dim", "created_at", "source", "language", "instruct",
)

# ── Shared on-disk cache ─────────────────────────────────────────────────────
_CACHE_DIR_ENV: str = "ABM_QWEN_CACHE_DIR"
_LOCK_TIMEOUT_S: float = 3600.0           # a design may include a 4.5 GB download
_LOCK_STALE_S: float = 3600.0             # marker-file fallback only: holder presumed dead
_LOCK_POLL_S: float = 0.2
_MAX_JSON_BYTES: int = 4 * 1024 * 1024


def _cache_root() -> str:
    """Directory shared by every provider instance and process on this machine."""
    candidates: list[str] = []
    override = (os.environ.get(_CACHE_DIR_ENV) or "").strip()
    if override:
        candidates.append(override)
    candidates.append(os.path.join(os.path.expanduser("~"), ".cache", "audiobook_maker", "qwen"))
    candidates.append(os.path.join(tempfile.gettempdir(), "abm_qwen_cache"))
    for candidate in candidates:
        try:
            os.makedirs(candidate, exist_ok=True)
        except OSError:
            continue
        if os.access(candidate, os.W_OK):
            return candidate
    raise RuntimeError(f"No writable cache directory for Qwen3-TTS (tried: {', '.join(candidates)}).")


def _try_os_lock(handle: Any) -> bool | None:
    """Tries a kernel file lock on *handle* without blocking.

    Returns True when acquired, False when another holder has it, and None
    when the platform or filesystem offers no kernel lock.
    """
    try:
        import fcntl
    except ImportError:
        fcntl = None  # type: ignore[assignment]
    if fcntl is not None:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            return False
        except OSError:
            return None
    try:
        import msvcrt
    except ImportError:
        return None
    try:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)  # type: ignore[attr-defined]
        return True
    except OSError:
        return False


def _release_os_lock(handle: Any) -> None:
    try:
        import fcntl
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        return
    except ImportError:
        pass
    except OSError:
        return
    try:
        import msvcrt
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)  # type: ignore[attr-defined]
    except (ImportError, OSError):
        pass


@contextlib.contextmanager
def _file_lock(lock_path: str, timeout: float = _LOCK_TIMEOUT_S) -> Iterator[None]:
    """Cross-process and cross-thread mutual exclusion on *lock_path*.

    Uses ``fcntl.flock`` on POSIX and ``msvcrt.locking`` on Windows, both of
    which the kernel releases if the holder dies. Where neither works (some
    network filesystems) it falls back to an exclusively created marker file
    that is considered abandoned after ``_LOCK_STALE_S`` seconds.

    Raises
    ------
    TimeoutError
        If the lock is not obtained within *timeout* seconds.
    """
    os.makedirs(os.path.dirname(lock_path) or ".", exist_ok=True)
    deadline = time.monotonic() + timeout
    handle = open(lock_path, "a+b")
    try:
        state = _try_os_lock(handle)
        while state is False:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for lock {lock_path}")
            time.sleep(_LOCK_POLL_S)
            state = _try_os_lock(handle)
        if state:
            try:
                yield
            finally:
                _release_os_lock(handle)
            return
    finally:
        handle.close()

    marker = lock_path + ".excl"
    while True:
        try:
            os.close(os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            break
        except FileExistsError:
            try:
                if time.time() - os.path.getmtime(marker) > _LOCK_STALE_S:
                    os.unlink(marker)
                    continue
            except OSError:
                continue
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for lock {marker}")
            time.sleep(_LOCK_POLL_S)
    try:
        yield
    finally:
        try:
            os.unlink(marker)
        except OSError:
            pass


def _atomic_write_bytes(path: str, data: bytes) -> None:
    tmp_path = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp_path, "wb") as fh:
        fh.write(data)
    os.replace(tmp_path, path)


def _read_json(path: str) -> dict[str, Any] | None:
    """Reads a small JSON object, or None when missing, oversized or malformed."""
    try:
        if not os.path.isfile(path) or os.path.getsize(path) > _MAX_JSON_BYTES:
            return None
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _read_local_checkpoint_config(path: str) -> dict[str, Any] | None:
    """Returns config.json of a local Qwen3-TTS checkpoint directory, else None."""
    if not path or not os.path.isdir(path):
        return None
    data = _read_json(os.path.join(path, "config.json"))
    if data is None or data.get("model_type") != "qwen3_tts":
        return None
    return data


def _read_preset_file(path: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Loads and validates a voice preset without trusting its contents.

    The file is read with ``torch.load(weights_only=True)``, which refuses to
    unpickle anything but tensors and plain containers, and every field is
    type- and range-checked before use.

    Returns
    -------
    tuple[list[dict], dict]
        Validated prompt items (tensors on CPU) and the metadata.

    Raises
    ------
    ValueError
        If the file is missing, too large, or not a valid preset.
    """
    import torch

    if not path or not os.path.isfile(path):
        raise ValueError(f"Voice preset not found: {path}")
    size = os.path.getsize(path)
    if size == 0 or size > _MAX_PRESET_BYTES:
        raise ValueError(f"Voice preset {path} has an implausible size ({size} bytes).")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"{path} is not a valid Qwen3-TTS voice preset: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list) or not payload["items"]:
        raise ValueError(f"{path} is not a valid Qwen3-TTS voice preset: no prompt items.")

    declared_format = payload.get("format")
    if declared_format is not None and declared_format != _PRESET_FORMAT:
        raise ValueError(f"{path} is a '{declared_format}' file, not a Qwen3-TTS voice preset.")
    version = payload.get("format_version", 0)
    if not isinstance(version, int) or isinstance(version, bool) or version > _PRESET_FORMAT_VERSION:
        raise ValueError(
            f"Voice preset {path} uses format version {version!r}; this build reads up to "
            f"version {_PRESET_FORMAT_VERSION}. Update AudiobookMaker or re-save the preset."
        )

    items: list[dict[str, Any]] = []
    for index, raw in enumerate(payload["items"]):
        if not isinstance(raw, dict):
            raise ValueError(f"Voice preset {path}: item {index} is not a mapping.")
        embedding = raw.get("ref_spk_embedding")
        if not torch.is_tensor(embedding) or not embedding.is_floating_point():
            raise ValueError(f"Voice preset {path}: item {index} has no speaker embedding.")
        embedding = embedding.detach().reshape(-1).to(torch.float32)
        if not 0 < embedding.numel() <= _MAX_PRESET_EMBEDDING_DIM or not bool(torch.isfinite(embedding).all()):
            raise ValueError(f"Voice preset {path}: item {index} has an invalid speaker embedding.")

        x_vector_only = bool(raw.get("x_vector_only_mode", False))
        icl_mode = bool(raw.get("icl_mode", not x_vector_only))
        ref_text = raw.get("ref_text")
        if ref_text is not None and (not isinstance(ref_text, str) or len(ref_text) > _MAX_PRESET_TEXT_CHARS):
            raise ValueError(f"Voice preset {path}: item {index} has an invalid reference text.")

        ref_code = raw.get("ref_code")
        if x_vector_only or not icl_mode:
            ref_code = None
        if ref_code is not None:
            if (not torch.is_tensor(ref_code) or ref_code.is_floating_point() or ref_code.is_complex()
                    or ref_code.dtype == torch.bool or ref_code.ndim not in (1, 2)
                    or not 0 < ref_code.shape[0] <= _MAX_PRESET_REF_FRAMES
                    or ref_code.numel() == 0 or int(ref_code.min()) < 0):
                raise ValueError(f"Voice preset {path}: item {index} has invalid reference codes.")
            ref_code = ref_code.detach().to(torch.long)
        if icl_mode and (ref_code is None or not (ref_text or "").strip()):
            raise ValueError(
                f"Voice preset {path}: item {index} is an ICL prompt without reference codes or text."
            )
        items.append({
            "ref_code": ref_code,
            "ref_spk_embedding": embedding,
            "x_vector_only_mode": x_vector_only,
            "icl_mode": icl_mode,
            "ref_text": ref_text,
        })

    meta: dict[str, Any] = {}
    for key in _PRESET_META_KEYS:
        value = payload.get(key)
        if isinstance(value, (str, int, float)) and not isinstance(value, bool):
            meta[key] = value
    return items, meta


def _preset_info(path: str, items: list[dict[str, Any]], meta: dict[str, Any]) -> dict[str, Any]:
    """Tensor-free description of a preset, for the UI."""
    first = items[0]
    code = first["ref_code"]
    info = dict(meta)
    info.update(
        path=path,
        mode="x_vector" if first["x_vector_only_mode"] else "icl",
        ref_text=first["ref_text"] or "",
        ref_frames=int(code.shape[0]) if code is not None else 0,
        speaker_embedding_dim=int(first["ref_spk_embedding"].shape[-1]),
    )
    return info
