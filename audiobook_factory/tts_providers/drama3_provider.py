"""
audiobook_factory/tts_providers/drama3_provider.py
===================================================
Fish Audio Drama 3 through a server the user runs (experimental).

Drama 3 (``fishaudio/drama-3``) is a 35B mixture-of-experts model whose FP8
weights take about 36 GB, so it cannot run on a T4. This provider loads no
weights: it posts to an SGLang-Omni server at ``ABM_DRAMA3_URL`` (or the
``server_url`` option). Start one with
``sgl-omni serve --model-path fishaudio/drama-3 --port 8000``
(https://huggingface.co/fishaudio/drama-3).

Wire format: SGLang-Omni's OpenAI-compatible ``POST /v1/audio/speech`` with
``references=[{"audio_path": <data URL>, "text": <transcript>}]`` and
``response_format="wav"``; the reply is a WAV file with an ``X-Sample-Rate``
header (https://sgl-project.github.io/sglang-omni/basic_usage/tts.html).
Not run by the developer against a real server.

Licence: Fish Audio Community License v1.0. Commercial use only while annual
revenue is below USD 500,000, no Hosted Service, and "Built with Fish Audio"
must be shown on products that use the model.
"""
from __future__ import annotations

import base64
import io
import json
import logging
import os
import urllib.error
import urllib.request
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from audiobook_factory.tts_providers.base_tts_provider import (
    BaseTTSProvider,
    ProviderInfo,
    ProviderOption,
)

if TYPE_CHECKING:
    from audiobook_factory.pipeline import AudiobookConfig

logger = logging.getLogger(__name__)

SERVER_URL_ENV: str = "ABM_DRAMA3_URL"
EXPERIMENTAL_LABEL: str = "Experimental: not run by the developer, may not work. Report issues and contribute."
_MODEL: str = "fishaudio/drama-3"
_ENDPOINT: str = "/v1/audio/speech"
_DEFAULT_TIMEOUT_S: float = 600.0


def validate_server_url(url: str) -> str:
    """Returns *url* without a trailing slash, or raises ValueError unless it is http(s) with a host."""
    parts = urlsplit((url or "").strip())
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(
            f"Drama 3 server URL must be http:// or https:// with a host, got {url!r}. "
            f"Set {SERVER_URL_ENV}, e.g. http://127.0.0.1:8000."
        )
    return url.strip().rstrip("/")


class Drama3Provider(BaseTTSProvider):
    """Talks to a user-run Drama 3 server; holds no model."""

    INFO = ProviderInfo(
        name="drama3",
        display_name="Drama 3 (remote, experimental)",
        description=f"{EXPERIMENTAL_LABEL} Clones a voice from a clip and its exact transcript on a server you run "
                    f"(SGLang-Omni, 48 GB or more of VRAM). Set {SERVER_URL_ENV} to its address. "
                    f"Non-commercial use only (project decision; the licence itself allows small commercial use).",
        license="Fish Audio Community License v1.0 (commercial use only below USD 500k annual revenue; no "
                "hosted service; show 'Built with Fish Audio')",
        commercial_use=False,  # project decision: treated as non-commercial
        homepage="https://huggingface.co/fishaudio/drama-3",
        default_model=_MODEL,
        models=(_MODEL,),
        native_sample_rate=44100,   # unverified: the real rate is read from the reply
        min_vram_gb=48.0,
        languages=(),
        supports_voice_clone=True,
        transcript="required",
        supports_batch=False,
        options=(
            ProviderOption(
                key="timeout_s", label="Request timeout (s)", kind="float", default=_DEFAULT_TIMEOUT_S,
                minimum=10.0, maximum=3600.0, step=10.0,
                help="Seconds to wait for one chunk before giving up.",
            ),
        ),
        install_notes=(
            "Run your own server: sgl-omni serve --model-path fishaudio/drama-3 --port 8000 "
            "(needs about 48 GB of VRAM). Built with Fish Audio. Nothing is installed here."
        ),
    )

    def __init__(self, config: "AudiobookConfig", device: str | None = None,
                 dtype_override: str | None = None) -> None:
        super().__init__(config)
        self._device = "remote"

    @property
    def device(self) -> str:
        return self._device

    @property
    def is_ready(self) -> bool:
        return True

    def _base_url(self) -> str:
        # Only from the environment: a URL in the settings would let an API caller pick where the clip is sent.
        return validate_server_url(os.environ.get(SERVER_URL_ENV, ""))

    def ensure_ready(self) -> None:
        self._base_url()   # fail fast on a missing or malformed URL

    def synthesize(self, text: str, voice_ref: str | bytes, out_path: str | None = None, *,
                   return_bytes: bool = False) -> tuple[str | bytes, float]:
        url = self._base_url() + _ENDPOINT
        voice_path = self.resolve_voice_path(voice_ref)
        if not voice_path or not os.path.isfile(voice_path):
            raise ValueError("Drama 3 needs a reference clip to clone (set voice_file).")
        transcript = self.reference_transcript(voice_path)
        if not transcript:
            raise ValueError("Drama 3 needs the exact words spoken in the reference clip (voice_transcript).")
        import soundfile as sf

        # Decode and re-encode: only audio leaves the machine, never the raw bytes of whatever voice_file names.
        try:
            samples, clip_rate = sf.read(voice_path, dtype="float32")
        except Exception as exc:   # soundfile raises RuntimeError/LibsndfileError for non-audio files
            raise ValueError(f"The reference clip is not a readable audio file ({exc}).") from exc
        wav = io.BytesIO()
        sf.write(wav, samples, int(clip_rate), format="WAV", subtype="PCM_16")
        clip = base64.b64encode(wav.getvalue()).decode("ascii")
        payload = {
            "model": self.resolve_model_id() or _MODEL,
            "input": text,
            "references": [{"audio_path": f"data:audio/wav;base64,{clip}", "text": transcript}],
            "response_format": "wav",
        }
        request = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"), method="POST",
            headers={"Content-Type": "application/json", "Accept": "audio/wav"},
        )
        timeout = float(self.option("timeout_s", _DEFAULT_TIMEOUT_S))
        try:
            with urllib.request.urlopen(request, timeout=timeout) as reply:  # noqa: S310 - scheme checked above
                body = reply.read()
        except urllib.error.HTTPError as exc:
            # The body is left out: it could be another service's reply if the URL points somewhere else.
            raise RuntimeError(f"Drama 3 server at {url} answered HTTP {exc.code} ({exc.reason}).") from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            raise RuntimeError(
                f"Cannot reach the Drama 3 server at {url} ({exc}). Start it with "
                f"'sgl-omni serve --model-path {_MODEL} --port 8000' and check {SERVER_URL_ENV}."
            ) from exc
        try:
            audio, rate = sf.read(io.BytesIO(body), dtype="float32")
        except Exception as exc:   # soundfile raises RuntimeError/LibsndfileError for non-audio bodies
            raise RuntimeError(f"Drama 3 server at {url} did not return a WAV file ({exc}).") from exc
        return self.finish(audio, int(rate), out_path=out_path, return_bytes=return_bytes or not out_path)
