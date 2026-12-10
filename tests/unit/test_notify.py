"""notify(): ntfy, Telegram and email channels, env-only settings, never raises."""

from __future__ import annotations

import base64
import http.server
import json
import logging
import os
import queue
import sys
import threading

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from audiobook_factory import notify as notify_mod
from audiobook_factory import pipeline

_ENV_NAMES = [
    "ABM_NTFY_URL", "ABM_NTFY_TOKEN", "ABM_TELEGRAM_BOT_TOKEN", "ABM_TELEGRAM_CHAT_ID",
    "ABM_TELEGRAM_API_BASE", "ABM_SMTP_HOST", "ABM_SMTP_PORT", "ABM_SMTP_USER",
    "ABM_SMTP_PASSWORD", "ABM_SMTP_FROM", "ABM_SMTP_TO",
]
_BOT_TOKEN = "123456:SECRET-bot-token"
_NTFY_TOKEN = "tk_secretntfy"
_SMTP_PASSWORD = "hunter2-smtp"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in _ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def fake_server():
    """Local HTTP server recording every request; ``status`` can be changed per test."""
    seen: list[dict] = []
    state = {"status": 200}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            seen.append({"path": self.path, "headers": dict(self.headers), "body": body})
            self.send_response(state["status"])
            self.end_headers()

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}", seen, state
    server.shutdown()
    server.server_close()


def test_nothing_configured_makes_no_network_call(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network used")

    monkeypatch.setattr(notify_mod.urllib.request, "urlopen", boom)
    monkeypatch.setattr(notify_mod.smtplib, "SMTP", boom)
    monkeypatch.setattr(notify_mod.smtplib, "SMTP_SSL", boom)
    notify_mod.notify("done", "Title", "msg")


def test_ntfy_posts_message_with_title_and_bearer(monkeypatch, fake_server):
    base, seen, _ = fake_server
    monkeypatch.setenv("ABM_NTFY_URL", base + "/mytopic")
    monkeypatch.setenv("ABM_NTFY_TOKEN", _NTFY_TOKEN)
    notify_mod.notify("done", "Book done", "5 files")
    assert len(seen) == 1
    assert seen[0]["path"] == "/mytopic"
    assert seen[0]["body"] == b"5 files"
    assert seen[0]["headers"]["Title"] == "Book done"
    assert seen[0]["headers"]["Authorization"] == f"Bearer {_NTFY_TOKEN}"


def test_ntfy_non_ascii_title_is_encoded(monkeypatch, fake_server):
    base, seen, _ = fake_server
    monkeypatch.setenv("ABM_NTFY_URL", base + "/t")
    notify_mod.notify("done", "Café ✅", "x")
    title = seen[0]["headers"]["Title"]
    assert title.isascii() and title.startswith("=?UTF-8?B?")
    assert base64.b64decode(title[len("=?UTF-8?B?"):-2]).decode() == "Café ✅"


def test_ntfy_rejects_non_http_url(monkeypatch, caplog):
    monkeypatch.setenv("ABM_NTFY_URL", "file:///etc/passwd")
    with caplog.at_level(logging.WARNING):
        notify_mod.notify("done", "t", "m")
    assert "ntfy" in caplog.text


def _capture_posts(monkeypatch) -> list:
    sent = []
    monkeypatch.setattr(notify_mod, "_post", lambda url, data, headers: sent.append((url, headers)))
    return sent


def test_ntfy_token_is_not_sent_over_remote_plain_http(monkeypatch, caplog):
    sent = _capture_posts(monkeypatch)
    monkeypatch.setenv("ABM_NTFY_URL", "http://ntfy.example/topic")
    monkeypatch.setenv("ABM_NTFY_TOKEN", _NTFY_TOKEN)
    with caplog.at_level(logging.WARNING):
        notify_mod.notify("done", "t", "m")
    assert len(sent) == 1 and "Authorization" not in sent[0][1]
    assert "https" in caplog.text and _NTFY_TOKEN not in caplog.text


def test_telegram_refuses_a_plain_http_api_base(monkeypatch, caplog):
    sent = _capture_posts(monkeypatch)
    monkeypatch.setenv("ABM_TELEGRAM_API_BASE", "http://api.example")
    monkeypatch.setenv("ABM_TELEGRAM_BOT_TOKEN", _BOT_TOKEN)
    monkeypatch.setenv("ABM_TELEGRAM_CHAT_ID", "1")
    with caplog.at_level(logging.WARNING):
        notify_mod.notify("done", "t", "m")
    assert sent == [] and "https" in caplog.text and _BOT_TOKEN not in caplog.text


def test_absolute_paths_are_reduced_to_file_names(monkeypatch):
    sent = []
    monkeypatch.setattr(notify_mod, "_CHANNELS", (("x", lambda t, m: sent.append(m)),))
    notify_mod.notify("failed", "t", "No such file: '/home/u/My Books/out.wav'; log C:\\Users\\u\\run.log "
                                     "and /tmp/abm/x/y.txt, see https://ntfy.sh/topic")
    assert sent == ["No such file: 'out.wav'; log run.log and y.txt, see https://ntfy.sh/topic"]


def test_telegram_posts_json_to_bot_url_with_trimmed_chat_id(monkeypatch, fake_server):
    base, seen, _ = fake_server
    monkeypatch.setenv("ABM_TELEGRAM_API_BASE", base)
    monkeypatch.setenv("ABM_TELEGRAM_BOT_TOKEN", _BOT_TOKEN)
    monkeypatch.setenv("ABM_TELEGRAM_CHAT_ID", "  -1001  ")
    notify_mod.notify("done", "Book", "hello")
    assert seen[0]["path"] == f"/bot{_BOT_TOKEN}/sendMessage"
    payload = json.loads(seen[0]["body"])
    assert payload["chat_id"] == "-1001"
    assert payload["text"] == "Book\nhello"


def test_telegram_message_is_capped(monkeypatch, fake_server):
    base, seen, _ = fake_server
    monkeypatch.setenv("ABM_TELEGRAM_API_BASE", base)
    monkeypatch.setenv("ABM_TELEGRAM_BOT_TOKEN", _BOT_TOKEN)
    monkeypatch.setenv("ABM_TELEGRAM_CHAT_ID", "1")
    notify_mod.notify("failed", "T", "x" * 10000)
    assert len(json.loads(seen[0]["body"])["text"]) <= 4096


def test_telegram_failure_logs_without_bot_token(monkeypatch, fake_server, caplog):
    base, seen, state = fake_server
    state["status"] = 500
    monkeypatch.setenv("ABM_TELEGRAM_API_BASE", base)
    monkeypatch.setenv("ABM_TELEGRAM_BOT_TOKEN", _BOT_TOKEN)
    monkeypatch.setenv("ABM_TELEGRAM_CHAT_ID", "1")
    with caplog.at_level(logging.DEBUG):
        notify_mod.notify("done", "t", "m")
    assert any(r.levelno == logging.WARNING for r in caplog.records)
    assert _BOT_TOKEN not in caplog.text


class _FakeSMTP:
    instances: list["_FakeSMTP"] = []

    def __init__(self, host, port, timeout=None, context=None):
        self.host, self.port, self.timeout, self.context = host, port, timeout, context
        self.calls: list[str] = []
        self.sent = None
        _FakeSMTP.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def starttls(self, *a, **k):
        self.calls.append("starttls")
        self.context = k.get("context")

    def login(self, user, password):
        self.calls.append(f"login:{user}")

    def send_message(self, msg):
        self.sent = msg


def _smtp_env(monkeypatch, port=None):
    _FakeSMTP.instances = []
    monkeypatch.setattr(notify_mod.smtplib, "SMTP", _FakeSMTP)
    monkeypatch.setattr(notify_mod.smtplib, "SMTP_SSL", type("_Ssl", (_FakeSMTP,), {}))
    monkeypatch.setenv("ABM_SMTP_HOST", "mail.example.com")
    monkeypatch.setenv("ABM_SMTP_USER", "me")
    monkeypatch.setenv("ABM_SMTP_PASSWORD", _SMTP_PASSWORD)
    monkeypatch.setenv("ABM_SMTP_FROM", "abm@example.com")
    monkeypatch.setenv("ABM_SMTP_TO", "you@example.com")
    if port:
        monkeypatch.setenv("ABM_SMTP_PORT", port)


def test_smtp_default_port_uses_starttls_and_login(monkeypatch):
    _smtp_env(monkeypatch)
    notify_mod.notify("done", "Book\ninjected: x", "body")
    smtp = _FakeSMTP.instances[0]
    assert type(smtp) is _FakeSMTP and smtp.port == 587
    assert smtp.calls == ["starttls", "login:me"]
    assert smtp.sent["To"] == "you@example.com" and smtp.sent["From"] == "abm@example.com"
    assert "\n" not in smtp.sent["Subject"]
    assert smtp.sent.get_content().strip() == "body"


def test_smtp_port_465_uses_ssl_without_starttls(monkeypatch):
    _smtp_env(monkeypatch, port="465")
    notify_mod.notify("done", "t", "m")
    smtp = _FakeSMTP.instances[0]
    assert type(smtp).__name__ == "_Ssl" and smtp.port == 465
    assert "starttls" not in smtp.calls


@pytest.mark.parametrize("port", [None, "465"])
def test_smtp_tls_checks_the_server_certificate(monkeypatch, port):
    import ssl
    _smtp_env(monkeypatch, port=port)
    notify_mod.notify("done", "t", "m")
    context = _FakeSMTP.instances[0].context
    assert context is not None and context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname


def test_failing_channel_does_not_stop_others_or_raise(monkeypatch, fake_server, caplog):
    base, seen, _ = fake_server
    _smtp_env(monkeypatch)

    def broken(*a, **k):
        raise OSError(f"cannot connect, password={_SMTP_PASSWORD}")

    monkeypatch.setattr(notify_mod.smtplib, "SMTP", broken)
    monkeypatch.setenv("ABM_NTFY_URL", base + "/t")
    monkeypatch.setenv("ABM_NTFY_TOKEN", _NTFY_TOKEN)
    with caplog.at_level(logging.DEBUG):
        notify_mod.notify("done", "t", "m")
    assert len(seen) == 1
    assert any(r.levelno == logging.WARNING for r in caplog.records)
    for secret in (_SMTP_PASSWORD, _NTFY_TOKEN):
        assert secret not in caplog.text


def test_cap_message_keeps_short_text_and_trims_long():
    assert notify_mod._cap("abc", 10) == "abc"
    assert len(notify_mod._cap("x" * 50, 10)) == 10


def _config(tmp_path, **kw):
    from audiobook_factory.config import AudiobookConfig
    return AudiobookConfig(output_dir=str(tmp_path), book_title="My Book", **kw)


def test_run_pipeline_notifies_done(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(pipeline, "notify", lambda *a: calls.append(a))
    monkeypatch.setattr(pipeline, "_run_pipeline", lambda *a, **k: ["a.wav", "b.wav"])
    out = pipeline.run_pipeline(_config(tmp_path), [], queue.Queue(), None)
    assert out == ["a.wav", "b.wav"]
    assert calls[0][0] == "done" and "My Book" in calls[0][1] and "2" in calls[0][2]


def test_run_pipeline_notifies_failed_and_reraises(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(pipeline, "notify", lambda *a: calls.append(a))

    def fail(*a, **k):
        raise RuntimeError("GPU exploded")

    monkeypatch.setattr(pipeline, "_run_pipeline", fail)
    with pytest.raises(RuntimeError):
        pipeline.run_pipeline(_config(tmp_path), [], queue.Queue(), None)
    assert calls[0][0] == "failed" and "GPU exploded" in calls[0][2]


def test_run_pipeline_preview_mode_does_not_notify(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(pipeline, "notify", lambda *a: calls.append(a))
    monkeypatch.setattr(pipeline, "_run_pipeline", lambda *a, **k: [])
    pipeline.run_pipeline(_config(tmp_path, preview_mode=True), [], queue.Queue(), None)
    assert calls == []


def test_run_pipeline_with_failed_chapters_is_not_done(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(pipeline, "notify", lambda *a: calls.append(a))

    def partial_run(*a, outcome=None, **k):
        outcome["failed_chapters"] = [2, 5]
        return ["a.wav"]

    monkeypatch.setattr(pipeline, "_run_pipeline", partial_run)
    pipeline.run_pipeline(_config(tmp_path), [], queue.Queue(), None)
    assert calls[0][0] == "partial" and "2 chapter(s) failed" in calls[0][2]


def test_run_pipeline_without_files_is_not_done(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(pipeline, "notify", lambda *a: calls.append(a))
    monkeypatch.setattr(pipeline, "_run_pipeline", lambda *a, **k: [])
    pipeline.run_pipeline(_config(tmp_path), [], queue.Queue(), None)
    assert calls[0][0] == "partial" and "0 file(s)" in calls[0][2]


def test_run_pipeline_preview_failure_does_not_notify(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(pipeline, "notify", lambda *a: calls.append(a))

    def fail(*a, **k):
        raise RuntimeError("preview broke")

    monkeypatch.setattr(pipeline, "_run_pipeline", fail)
    with pytest.raises(RuntimeError):
        pipeline.run_pipeline(_config(tmp_path, preview_mode=True), [], queue.Queue(), None)
    assert calls == []


def test_hanging_channel_does_not_block_past_the_cap(monkeypatch):
    import time
    release = threading.Event()
    monkeypatch.setattr(notify_mod, "_MAX_WAIT_S", 0.3)
    monkeypatch.setattr(notify_mod, "_CHANNELS", (("hang", lambda t, m: release.wait(30)),))
    start = time.monotonic()
    notify_mod.notify("done", "t", "m")
    assert time.monotonic() - start < 2.0
    release.set()


def test_run_pipeline_cancelled_run_does_not_notify(monkeypatch, tmp_path):
    from audiobook_factory.config import CancelToken
    calls = []
    cancel = CancelToken()
    monkeypatch.setattr(pipeline, "notify", lambda *a: calls.append(a))

    def cancelled_run(*a, **k):
        cancel.cancel()
        return ["a.wav"]

    monkeypatch.setattr(pipeline, "_run_pipeline", cancelled_run)
    assert pipeline.run_pipeline(_config(tmp_path), [], queue.Queue(), None, cancel) == ["a.wav"]
    assert calls == []


@pytest.mark.parametrize("name", ["Kaggle", "Colab"])
def test_notebooks_have_notify_secrets_cell(name):
    nb = json.loads((__import__("pathlib").Path(_ROOT) / "notebooks" / f"AudiobookMaker_{name}.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code" and "ABM_NTFY_URL" in "".join(c["source"])]
    assert len(cells) == 1
    import ast
    ast.parse(cells[0])
    assert "ABM_SMTP_PASSWORD" in cells[0] and "os.environ" in cells[0]


def test_a_redirect_is_not_followed_so_the_token_is_not_forwarded(monkeypatch, fake_server):
    url, seen, state = fake_server
    state["status"] = 302
    monkeypatch.setenv("ABM_NTFY_URL", url + "/topic")
    monkeypatch.setenv("ABM_NTFY_TOKEN", _NTFY_TOKEN)
    import urllib.error
    with pytest.raises(urllib.error.HTTPError):
        notify_mod._send_ntfy("t", "m")
    assert len(seen) == 1


def test_ntfy_topic_url_and_telegram_chat_id_are_redacted(monkeypatch):
    monkeypatch.setenv("ABM_NTFY_URL", "https://ntfy.example.org/very-secret-topic")
    monkeypatch.setenv("ABM_TELEGRAM_CHAT_ID", "987654321")
    out = notify_mod._redact("failed https://ntfy.example.org/very-secret-topic chat 987654321")
    assert "very-secret-topic" not in out and "987654321" not in out and "ntfy.example.org" in out
