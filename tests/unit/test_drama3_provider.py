"""Drama 3 remote provider against a fake local HTTP server (no GPU, no model, no real Drama 3)."""
from __future__ import annotations

import base64
import io
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest
import soundfile as sf

from audiobook_factory.pipeline import AudiobookConfig
from audiobook_factory.tts_providers import registry
from audiobook_factory.tts_providers.drama3_provider import (
    EXPERIMENTAL_LABEL, SERVER_URL_ENV, Drama3Provider, validate_server_url,
)

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_VOICE = os.path.join(_ROOT, "tests", "fixtures", "audio", "synthetic_voice_reference.wav")


def _wav(seconds: float = 0.5, rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, (0.1 * np.sin(np.linspace(0, 440, int(seconds * rate)))).astype("float32"), rate, format="WAV")
    return buf.getvalue()


class _Server:
    """Records requests; answers with ``status``/``body``."""

    def __init__(self, status: int = 200, body: bytes | None = None) -> None:
        self.requests: list[tuple[str, dict]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", 0))
                outer.requests.append((self.path, json.loads(self.rfile.read(length))))
                payload = _wav() if body is None else body
                self.send_response(status)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def server():
    srv = _Server()
    yield srv
    srv.close()


@pytest.fixture(autouse=True)
def _no_server_env(monkeypatch):
    monkeypatch.delenv(SERVER_URL_ENV, raising=False)   # restored after each test, even when _provider sets it


def _provider(url: str = "", **config) -> Drama3Provider:
    if url:
        os.environ[SERVER_URL_ENV] = url
    config.setdefault("voice_file", _VOICE)
    config.setdefault("voice_transcript", "The exact words of the clip.")
    config["tts_options"] = {"timeout_s": 5, **config.get("tts_options", {})}
    return Drama3Provider(AudiobookConfig(**config))


class TestInfo:
    def test_label_and_licence(self):
        info = registry.provider_info("drama3")
        assert info.description.startswith(
            "Experimental: not run by the developer, may not work. Report issues and contribute.")
        assert EXPERIMENTAL_LABEL in info.description
        assert "Non-commercial use only" in info.description and info.commercial_use is False
        assert "Fish Audio Community License" in info.license and "500k" in info.license
        assert "Built with Fish Audio" in info.license + info.install_notes
        assert info.supports_voice_clone and info.transcript == "required" and info.min_vram_gb >= 48
        assert "drama3" not in registry.ENGINE_SPEED_T4

    def test_registered_with_aliases(self):
        assert registry.canonical_name("Drama-3") == "drama3"
        assert registry.provider_class("drama3") is Drama3Provider


class TestUrlValidation:
    @pytest.mark.parametrize("bad", ["", "ftp://host", "file:///etc/passwd", "localhost:8000", "http://", "javascript:1"])
    def test_rejects_non_http_urls(self, bad):
        with pytest.raises(ValueError):
            validate_server_url(bad)

    def test_accepts_http_and_https_and_strips_slash(self):
        assert validate_server_url("https://gpu.example.com:8000/") == "https://gpu.example.com:8000"

    def test_missing_url_fails_fast_with_the_env_name(self, monkeypatch):
        monkeypatch.delenv(SERVER_URL_ENV, raising=False)
        with pytest.raises(ValueError, match=SERVER_URL_ENV):
            _provider().ensure_ready()

    def test_url_from_environment(self, monkeypatch, server):
        monkeypatch.setenv(SERVER_URL_ENV, server.url)
        audio, duration = _provider().synthesize("Hello.", _VOICE, return_bytes=True)
        assert audio[:4] == b"RIFF" and duration == pytest.approx(0.5, abs=0.01)


class TestSynthesize:
    def test_request_carries_clone_clip_and_transcript(self, server):
        _provider(server.url).synthesize("Hello there.", _VOICE, return_bytes=True)
        path, body = server.requests[0]
        assert path == "/v1/audio/speech"
        assert body["input"] == "Hello there." and body["response_format"] == "wav"
        ref = body["references"][0]
        assert ref["text"] == "The exact words of the clip."
        assert ref["audio_path"].startswith("data:audio/wav;base64,")
        clip, rate = sf.read(io.BytesIO(base64.b64decode(ref["audio_path"].split(",", 1)[1])))
        assert rate == sf.info(_VOICE).samplerate and len(clip) == sf.info(_VOICE).frames

    def test_a_server_url_in_the_settings_is_ignored(self, server):
        with pytest.raises(ValueError, match=SERVER_URL_ENV):
            Drama3Provider(AudiobookConfig(voice_file=_VOICE, voice_transcript="Words.",
                                           tts_options={"server_url": server.url})).synthesize(
                "Hi.", _VOICE, return_bytes=True)
        assert server.requests == []

    def test_a_non_audio_voice_file_is_never_sent(self, server, tmp_path):
        secret = tmp_path / "id_rsa"
        secret.write_text("-----BEGIN PRIVATE KEY-----\n")
        with pytest.raises(ValueError, match="not a readable audio file"):
            _provider(server.url, voice_file=str(secret)).synthesize("Hi.", str(secret), return_bytes=True)
        assert server.requests == []

    def test_writes_out_path_and_batch_keeps_order(self, server, tmp_path):
        p = _provider(server.url)
        out = str(tmp_path / "a" / "x.wav")
        assert p.synthesize("One.", _VOICE, out)[0] == out and os.path.getsize(out) > 44
        results = p.synthesize_batch(["A.", "B."], open(_VOICE, "rb").read())
        assert [r["input"] for _, r in server.requests[1:]] == ["A.", "B."]
        assert len(results) == 2

    def test_transcript_and_clip_are_required(self, server):
        with pytest.raises(ValueError, match="exact words"):
            _provider(server.url, voice_transcript="").synthesize("Hi.", _VOICE, return_bytes=True)
        with pytest.raises(ValueError, match="reference clip"):
            _provider(server.url, voice_file="").synthesize("Hi.", "", return_bytes=True)
        assert server.requests == []

    def test_unreachable_server_gives_a_clear_error(self):
        srv = _Server()
        url = srv.url
        srv.close()
        with pytest.raises(RuntimeError, match="Cannot reach the Drama 3 server"):
            _provider(url).synthesize("Hi.", _VOICE, return_bytes=True)

    def test_http_error_gives_the_status_but_not_the_body(self):
        srv = _Server(status=500, body=b"internal secret")
        try:
            with pytest.raises(RuntimeError, match="HTTP 500") as caught:
                _provider(srv.url).synthesize("Hi.", _VOICE, return_bytes=True)
            assert "internal secret" not in str(caught.value)
        finally:
            srv.close()

    def test_non_audio_reply_is_an_error(self):
        srv = _Server(body=b"<html>not audio</html>")
        try:
            with pytest.raises(RuntimeError, match="did not return a WAV"):
                _provider(srv.url).synthesize("Hi.", _VOICE, return_bytes=True)
        finally:
            srv.close()

    def test_slow_server_times_out(self):
        gate = threading.Event()

        class Slow(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                gate.wait(5)

            def log_message(self, *args):
                pass

        httpd = HTTPServer(("127.0.0.1", 0), Slow)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            p = _provider(f"http://127.0.0.1:{httpd.server_port}", tts_options={"timeout_s": 0.3})
            p.config.tts_options["timeout_s"] = 0.3
            with pytest.raises(RuntimeError, match="Cannot reach"):
                p.synthesize("Hi.", _VOICE, return_bytes=True)
        finally:
            gate.set()
            httpd.shutdown()
            httpd.server_close()
