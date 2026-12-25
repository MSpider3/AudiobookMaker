"""Which browser session owns which book."""
from __future__ import annotations

import hashlib
import logging
import os
import secrets
import threading
from typing import Any


from ui import shared

logger = logging.getLogger(__name__)

#
# The owner used to be Gradio's ``session_hash``, which changes on every page
# load and lived only in memory: after a reload or a tunnel change the user
# was locked out of their own book until the server restarted. Now
#   * the check only exists in multi-user mode,
#   * the owner is a token kept in the browser's localStorage, and
#   * it is recorded next to the progress file, so a server restart keeps it.

_PROGRESS_OWNERS: dict[str, str] = {}
_PROGRESS_LOCK = threading.Lock()


def _multi_user_enabled() -> bool:
    """True when books are bound to the browser that started them."""
    return shared._env_flag(shared._MULTI_USER_ENV)


def _get_session_id(request: Any | None, client_token: str | None = None) -> str:
    """Identifies who is asking.

    The browser token wins because it survives page reloads; Gradio's
    per-page-load ``session_hash`` is only a fallback for clients without one.
    """
    token = str(client_token or "").strip()
    if token:
        return token
    if request is None:
        return "local"
    return getattr(request, "session_hash", None) or getattr(request, "username", None) or "local"


def _owner_digest(session_id: str) -> str:
    return hashlib.sha256(str(session_id).encode("utf-8")).hexdigest()


def _canonical(path: str) -> str:
    return os.path.realpath(os.path.abspath(path))


def _register_progress_owner(prog_path: str, session_id: str) -> None:
    """Records *session_id* as the owner of a progress file (multi-user mode)."""
    canon = _canonical(prog_path)
    digest = _owner_digest(session_id)
    with _PROGRESS_LOCK:
        _PROGRESS_OWNERS[canon] = digest
    if not _multi_user_enabled() or session_id == "local":
        return
    marker = os.path.join(os.path.dirname(canon), shared._OWNER_FILE_NAME)
    try:
        if os.path.isdir(os.path.dirname(marker)):
            with open(marker, "w", encoding="utf-8") as fh:
                fh.write(digest)
    except OSError as exc:
        logger.debug("Could not write the owner marker %s: %s", marker, exc)


def _recorded_owner(canon: str) -> str | None:
    owner = _PROGRESS_OWNERS.get(canon)
    if owner is not None:
        return owner
    try:
        with open(os.path.join(os.path.dirname(canon), shared._OWNER_FILE_NAME), encoding="utf-8") as fh:
            return fh.read().strip() or None
    except OSError:
        return None


def _owns_progress(prog_path: str, session_id: str) -> bool:
    """True when *session_id* may read and write this book's progress.

    Always True unless ``ABM_MULTI_USER=1``. In multi-user mode a book
    belongs to whoever started it; nobody owns a book that was never started
    from the UI, and the local operator (``"local"``) owns everything.
    """
    if not _multi_user_enabled():
        return True
    canon = _canonical(prog_path)
    with _PROGRESS_LOCK:
        owner = _recorded_owner(canon)
    return owner is None or session_id == "local" or owner == _owner_digest(session_id)


def _browser_state_secret() -> str:
    """Stable key for the browser-stored session token.

    Gradio encrypts ``BrowserState`` with a key that is random per process
    unless one is given, which would invalidate every stored token on
    restart.
    """
    path = os.path.join(shared._OUTPUT_DIR, ".abm_ui_secret")
    try:
        with open(path, encoding="utf-8") as fh:
            secret = fh.read().strip()
        if len(secret) >= 16:
            return secret
    except OSError:
        pass
    secret = secrets.token_hex(16)
    try:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(secret)
        os.chmod(path, 0o600)
    except OSError as exc:
        logger.debug("Could not persist the UI secret: %s", exc)
    return secret


def ensure_client_token(token: str | None) -> str:
    """Returns the browser's session token, creating one on first visit."""
    token = str(token or "").strip()
    return token if len(token) >= 16 else secrets.token_urlsafe(18)
