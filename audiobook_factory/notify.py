"""
"Book done" notifications through ntfy, Telegram and email.

Settings come only from environment variables (never from config or progress
JSON, which users share). Each channel is independent; unset channels are
skipped and notify() never raises.

    ABM_NTFY_URL, ABM_NTFY_TOKEN
    ABM_TELEGRAM_BOT_TOKEN, ABM_TELEGRAM_CHAT_ID, ABM_TELEGRAM_API_BASE
    ABM_SMTP_HOST, ABM_SMTP_PORT, ABM_SMTP_USER, ABM_SMTP_PASSWORD,
    ABM_SMTP_FROM, ABM_SMTP_TO
"""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import smtplib
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from email.message import EmailMessage
from typing import Callable

logger = logging.getLogger(__name__)

_TIMEOUT_S: float = 10.0
# Channels run in parallel threads; the caller waits at most this long in total.
_MAX_WAIT_S: float = 12.0
_TELEGRAM_MAX_CHARS: int = 4096
_MAX_CHARS: int = 4096
_DEFAULT_TELEGRAM_API: str = "https://api.telegram.org"
_DEFAULT_SMTP_PORT: int = 587
_SMTP_SSL_PORT: int = 465
_SECRET_ENV: tuple[str, ...] = ("ABM_TELEGRAM_BOT_TOKEN", "ABM_NTFY_TOKEN", "ABM_SMTP_PASSWORD")
# Plain http is only accepted where a secret never leaves the machine.
_LOOPBACK_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})
# Absolute paths in error text: quoted ones may hold spaces; both keep only the file name.
_QUOTED_PATH = re.compile(r"""(['"])((?:[A-Za-z]:)?[\\/][^'"\n]*)\1""")
_BARE_PATH = re.compile(r"(?<![\w.:/])(?:[A-Za-z]:)?[\\/](?:[^\s\\/'\"]+[\\/])+([^\s\\/'\"]*)")


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


def _cap(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _redact(text: str) -> str:
    """Remove every configured secret value from ``text`` before it is logged.

    The ntfy URL (its topic acts as a password) is cut down to its host; the Telegram chat id is hidden.
    """
    for name in _SECRET_ENV + ("ABM_TELEGRAM_CHAT_ID",):
        secret = _env(name)
        if secret:
            text = text.replace(secret, "***")
    ntfy = _env("ABM_NTFY_URL")
    if ntfy:
        text = text.replace(ntfy, "ntfy://" + (urllib.parse.urlsplit(ntfy).hostname or "***"))
    return text


def _header_value(text: str) -> str:
    """One-line header value; non-ASCII becomes RFC 2047 so http.client accepts it."""
    text = " ".join(text.split())
    if text.isascii():
        return text
    return "=?UTF-8?B?" + base64.b64encode(text.encode("utf-8")).decode("ascii") + "?="


def _is_private_channel(url: str) -> bool:
    """True for https, or http to this machine."""
    parts = urllib.parse.urlsplit(url)
    scheme = parts.scheme.lower()
    return scheme == "https" or (scheme == "http" and (parts.hostname or "") in _LOOPBACK_HOSTS)


def _strip_paths(text: str) -> str:
    """Replaces absolute file paths with their file names (messages leave the machine)."""
    text = _QUOTED_PATH.sub(lambda m: m.group(1) + re.split(r"[\\/]", m.group(2))[-1] + m.group(1), text)
    return _BARE_PATH.sub(lambda m: m.group(1), text)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect would forward the Authorization header to wherever it points."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401
        raise urllib.error.HTTPError(req.full_url, code, "redirects are not followed for notifications", headers, fp)


_OPENER = urllib.request.build_opener(_NoRedirect)


def _post(url: str, data: bytes, headers: dict[str, str]) -> None:
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with _OPENER.open(req, timeout=_TIMEOUT_S):
        pass


def _send_ntfy(title: str, message: str) -> None:
    url = _env("ABM_NTFY_URL")
    if not url:
        return
    if not url.lower().startswith(("http://", "https://")):
        raise ValueError("ABM_NTFY_URL must start with http:// or https://")
    headers = {"Title": _header_value(title)}
    token = _env("ABM_NTFY_TOKEN")
    if token and not _is_private_channel(url):
        logger.warning("[Notify] ABM_NTFY_TOKEN is not sent over plain http://; use an https:// ABM_NTFY_URL.")
    elif token:
        headers["Authorization"] = f"Bearer {token}"
    _post(url, _cap(message, _MAX_CHARS).encode("utf-8"), headers)


def _send_telegram(title: str, message: str) -> None:
    token, chat_id = _env("ABM_TELEGRAM_BOT_TOKEN"), _env("ABM_TELEGRAM_CHAT_ID")
    if not (token and chat_id):
        return
    base = (_env("ABM_TELEGRAM_API_BASE") or _DEFAULT_TELEGRAM_API).rstrip("/")
    if not _is_private_channel(base):
        raise ValueError("ABM_TELEGRAM_API_BASE must use https:// (the bot token is in the URL)")
    body = json.dumps({"chat_id": chat_id, "text": _cap(f"{title}\n{message}", _TELEGRAM_MAX_CHARS)})
    _post(f"{base}/bot{token}/sendMessage", body.encode("utf-8"), {"Content-Type": "application/json"})


def _send_email(title: str, message: str) -> None:
    host, to = _env("ABM_SMTP_HOST"), _env("ABM_SMTP_TO")
    if not (host and to):
        return
    port = int(_env("ABM_SMTP_PORT") or _DEFAULT_SMTP_PORT)
    user, password = _env("ABM_SMTP_USER"), os.environ.get("ABM_SMTP_PASSWORD", "")
    msg = EmailMessage()
    msg["Subject"] = " ".join(title.split())
    msg["From"] = _env("ABM_SMTP_FROM") or user or to
    msg["To"] = to
    msg.set_content(_cap(message, _MAX_CHARS))
    # smtplib's own default context does not check the server certificate.
    context = ssl.create_default_context()
    if port == _SMTP_SSL_PORT:
        connection = smtplib.SMTP_SSL(host, port, timeout=_TIMEOUT_S, context=context)
    else:
        connection = smtplib.SMTP(host, port, timeout=_TIMEOUT_S)
    with connection as smtp:
        if port != _SMTP_SSL_PORT:
            smtp.starttls(context=context)
        if user:
            smtp.login(user, password)
        smtp.send_message(msg)


_CHANNELS: tuple[tuple[str, Callable[[str, str], None]], ...] = (
    ("ntfy", _send_ntfy),
    ("telegram", _send_telegram),
    ("email", _send_email),
)


def _run_channel(name: str, send: Callable[[str, str], None], title: str, message: str) -> None:
    try:
        send(title, message)
    except Exception as exc:  # a notification must never break a run
        logger.warning("[Notify] %s failed: %s: %s", name, type(exc).__name__, _redact(str(exc)))


def notify(event: str, title: str, message: str) -> None:
    """
    Send ``title``/``message`` to every configured channel; never raises.

    One daemon thread per channel keeps a slow server from delaying the others;
    the caller waits at most ``_MAX_WAIT_S`` in total (a dead network costs one
    timeout, not three), and leftover threads die with the process.
    """
    try:
        message = _strip_paths(message)
        threads = [
            threading.Thread(target=_run_channel, args=(n, f, title, message), daemon=True)
            for n, f in _CHANNELS
        ]
        for t in threads:
            t.start()
        deadline = time.monotonic() + _MAX_WAIT_S
        for t in threads:
            t.join(max(0.0, deadline - time.monotonic()))
        logger.debug("[Notify] event=%s dispatched", event)
    except Exception as exc:
        logger.warning("[Notify] dispatch failed: %s", _redact(str(exc)))
