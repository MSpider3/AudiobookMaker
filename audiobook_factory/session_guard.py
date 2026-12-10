"""
Stops a run cleanly before a Kaggle or Colab session is killed.

Kaggle ends GPU sessions at 12 h and free Colab at about 12 h (often sooner). On
those hosts a daemon thread cancels the run at a deadline, then ``finish()``
packs the progress archive (and copies it to Google Drive on Colab when Drive
is mounted) and sends a notify(). Local runs never stop early.

Environment (all optional):
    ABM_SESSION_GUARD=0          turn the guard off
    ABM_SESSION_DEADLINE_MIN=N   minutes after session start to stop (0: at the first check)
    ABM_SESSION_START=EPOCH      session start (unix seconds); default is the
                                 start of the container's first process (PID 1)
"""

from __future__ import annotations

import logging
import os
import shutil
import sys
import threading
import time
from typing import Callable, Mapping

logger = logging.getLogger(__name__)

_KAGGLE_DEADLINE_MIN: float = 11 * 60 + 15
_COLAB_DEADLINE_MIN: float = 10 * 60 + 30
_POLL_S: float = 30.0
_OFF_VALUES: frozenset[str] = frozenset({"0", "off", "false", "no"})
_KAGGLE_DIR: str = "/kaggle/working"
_COLAB_DIR: str = "/content"
_DRIVE_ROOT: str = "/content/drive/MyDrive"
_DRIVE_SUBDIR: str = "AudiobookMaker"
_SAVE_LOCK = threading.Lock()
_PACKED_DIRS: set[str] = set()   # book folders packed by guards of this process
STOP_REASON: str = "session"   # CancelToken.reason after a guard stop
_SCRIPTS_DIR: str = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")


def detect_environment(env: Mapping[str, str] | None = None, kaggle_dir: str = _KAGGLE_DIR) -> str:
    """Return ``"kaggle"``, ``"colab"`` or ``"local"`` from well-known host variables.

    ``KAGGLE_URL_BASE`` alone is not enough: it can be set on a desktop that
    uses the Kaggle API, where the guard would stop a local run.
    """
    env = os.environ if env is None else env
    if env.get("KAGGLE_KERNEL_RUN_TYPE") or (env.get("KAGGLE_URL_BASE") and os.path.isdir(kaggle_dir)):
        return "kaggle"
    if env.get("COLAB_RELEASE_TAG") or env.get("COLAB_GPU"):
        return "colab"
    return "local"


def _process_start_epoch(pid: str = "1") -> float:
    """Start time of process *pid* in unix seconds (Linux /proc); now if unavailable.

    PID 1 is the container's first process, started with the Kaggle/Colab session.
    The run itself may be in a process started hours later (the notebook launches
    start_api.py as a subprocess), so its own start time would put the deadline late.
    """
    try:
        with open(f"/proc/{pid}/stat") as fh:
            fields = fh.read().rsplit(")", 1)[1].split()
        start_ticks = int(fields[19])  # field 22 overall; fields[0] is field 3
        with open("/proc/uptime") as fh:
            uptime = float(fh.read().split()[0])
        return time.time() - (uptime - start_ticks / os.sysconf("SC_CLK_TCK"))
    except (OSError, ValueError, IndexError):
        return time.time()


def _float_env(env: Mapping[str, str], name: str) -> float | None:
    try:
        return float(env[name])
    except (KeyError, ValueError):
        return None


def _format_span(seconds: float) -> str:
    """"45 min" below one hour, "11.2 h" from one hour up."""
    return f"{max(1, round(seconds / 60))} min" if seconds < 3600 else f"{seconds / 3600:.1f} h"


class SessionGuard:
    """Cancels a run at the session deadline and saves progress afterwards."""

    def __init__(
        self,
        cancel,
        output_dir: str,
        log: Callable[[str], None] = logger.info,
        *,
        env: Mapping[str, str] | None = None,
        clock: Callable[[], float] = time.time,
        notify_fn: Callable[[str, str, str], None] | None = None,
        start_epoch: float | None = None,
        drive_root: str = _DRIVE_ROOT,
        archive_dir: str | None = None,
    ) -> None:
        self._env = os.environ if env is None else env
        self.kind = detect_environment(self._env)
        off = self._env.get("ABM_SESSION_GUARD", "").strip().lower() in _OFF_VALUES
        self.active = self.kind != "local" and not off
        default_min = _KAGGLE_DEADLINE_MIN if self.kind == "kaggle" else _COLAB_DEADLINE_MIN
        deadline_min = _float_env(self._env, "ABM_SESSION_DEADLINE_MIN")
        # 0 means "stop now"; only an unset or unreadable value falls back to the default.
        self.deadline_s = max(0.0, default_min if deadline_min is None else deadline_min) * 60.0
        self._start = (
            start_epoch if start_epoch is not None
            else _float_env(self._env, "ABM_SESSION_START") or _process_start_epoch()
        )
        self._cancel = cancel
        self._output_dir = output_dir
        self._log = log
        self._clock = clock
        self._notify = notify_fn
        self._drive_root = drive_root
        self._archive_dir = archive_dir or (_KAGGLE_DIR if self.kind == "kaggle" else _COLAB_DIR)
        self.fired = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def check(self) -> bool:
        """One poll: cancel the run once the deadline has passed. Returns ``fired``."""
        if self.active and not self.fired and self._clock() - self._start >= self.deadline_s:
            self.fired = True
            self._log(
                f"[SessionGuard] {self.kind} session is near its time limit "
                f"({_format_span(self.deadline_s)}): stopping after the current chunk."
            )
            self._cancel.reason = STOP_REASON
            self._cancel.cancel()
        return self.fired

    def start(self) -> None:
        if not self.active or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._loop, daemon=True, name="session-guard")
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(_POLL_S):
            if self.check():
                return

    def finish(self) -> str:
        """Stop the watcher; if it fired, save progress and notify. Returns the archive path or ""."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        if not self.fired:
            return ""
        saved, where = "", "NOT saved"
        try:
            with _SAVE_LOCK:  # runs on two GPUs may finish together; one archive file
                saved, where = self._save()
        except Exception as exc:  # the notification must still go out
            logger.warning("[SessionGuard] saving progress failed: %s: %s", type(exc).__name__, exc)
            self._log(f"[SessionGuard] Could not save progress: {exc}")
        self._log(
            f"[SessionGuard] Session ending, progress {where}. To resume: start a new session, "
            "set RESTORE_FROM to the saved abm_progress.zip in the notebook (or keep the output "
            "folder), then run the same book again; finished chapters are skipped."
        )
        notify = self._notify
        if notify is None:
            from audiobook_factory.notify import notify
        notify("session", "Audiobook session ending", f"Session ending, progress {where}. Resume in a new session.")
        return saved

    def _pack_root(self) -> tuple[str, bool]:
        """(folder, is_book_dir): the book folder, or the output root once a sibling book was packed in this process.

        The archive name is fixed, so a second book would otherwise replace the
        first one's archive. Caller holds ``_SAVE_LOCK``.
        """
        own = os.path.abspath(self._output_dir)
        _PACKED_DIRS.add(own)
        parent = os.path.dirname(own)
        siblings = [d for d in _PACKED_DIRS if d != own and os.path.dirname(d) == parent]
        return (parent, False) if siblings else (own, True)

    def _save(self) -> tuple[str, str]:
        if _SCRIPTS_DIR not in sys.path:
            sys.path.insert(0, _SCRIPTS_DIR)
        import progress_archive

        archive = os.path.join(self._archive_dir, progress_archive.ARCHIVE_NAME)
        root, book_dir = self._pack_root()
        progress_archive.pack(root, archive, book_dir=book_dir)
        if self.kind == "kaggle":
            return archive, f"saved to {archive} (becomes notebook output on Save Version)"
        if os.path.isdir(self._drive_root):
            dest_dir = os.path.join(self._drive_root, _DRIVE_SUBDIR)
            os.makedirs(dest_dir, exist_ok=True)
            dest = os.path.join(dest_dir, progress_archive.ARCHIVE_NAME)
            shutil.copy2(archive, dest + ".part")
            os.replace(dest + ".part", dest)
            return dest, f"saved to Google Drive {dest}"
        self._log("[SessionGuard] Google Drive is not mounted: the archive is only on the Colab disk and will be lost.")
        return archive, f"saved only to {archive} (Drive not mounted; download it now)"
