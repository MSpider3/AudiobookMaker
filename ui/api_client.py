"""Calls to the FastAPI backend."""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from typing import Any
from urllib.parse import quote


from ui import shared

logger = logging.getLogger(__name__)

_api_spec_cache: dict[str, Any] = {"at": 0.0, "base": "", "spec": None}
_api_spec_lock = threading.Lock()


def _api_base_url() -> str:
    """Base URL of the backend, or ``""`` when the backend is disabled."""
    return os.environ.get(shared._API_URL_ENV, shared._DEFAULT_API_URL).strip().rstrip("/")


def _api_headers() -> dict[str, str]:
    """Headers for every backend request (the shared secret, when configured)."""
    secret = os.environ.get(shared._API_SECRET_ENV, "")
    return {"x-api-key": secret} if secret else {}


def _api_ws_url(task_id: str) -> str:
    """WebSocket URL of a task's event stream, including the API key."""
    base = _api_base_url()
    scheme = "wss" if base.startswith("https") else "ws"
    url = f"{scheme}://{base.split('://', 1)[-1]}/api/v1/ws/{quote(str(task_id), safe='')}"
    secret = os.environ.get(shared._API_SECRET_ENV, "")
    if secret:
        url += f"?api_key={quote(secret, safe='')}"
    return url


def _api_request(method: str, path: str, **kwargs: Any) -> Any:
    """Sends one request to the backend. The only place that talks HTTP to it.

    Parameters
    ----------
    method : str
        HTTP method.
    path : str
        Path below the base URL, e.g. ``/api/v1/generate``.
    **kwargs
        Passed to ``requests.request`` (``json``, ``data``, ``files``,
        ``timeout`` …).

    Returns
    -------
    requests.Response

    Raises
    ------
    requests.RequestException
        The backend could not be reached.
    """
    import requests

    base = _api_base_url()
    if not base:
        raise requests.ConnectionError("The API backend is disabled (ABM_API_URL is empty).")
    headers = dict(_api_headers())
    headers.update(kwargs.pop("headers", None) or {})
    return requests.request(method, base + path, headers=headers, **kwargs)


def _api_error_detail(response: Any) -> str:
    """Human-readable reason of a failed backend response."""
    try:
        detail = response.json().get("detail", "")
    except Exception:
        detail = (getattr(response, "text", "") or "").strip()
    if isinstance(detail, dict):
        detail = detail.get("message") or json.dumps(detail)
    elif isinstance(detail, list):
        detail = "; ".join(str(item.get("msg", item)) if isinstance(item, dict) else str(item) for item in detail)
    detail = str(detail or "").strip() or "no detail given"
    return f"{detail} (HTTP {getattr(response, 'status_code', '?')})"


def is_api_healthy() -> bool:
    """True when the FastAPI backend answers its health check."""
    if not _api_base_url():
        return False
    try:
        r = _api_request("GET", "/api/v1/health", timeout=shared._API_HEALTH_TIMEOUT_SEC)
        return r.status_code == 200 and r.json().get("status") == "ok"
    except Exception:
        return False


def _api_openapi() -> dict[str, Any]:
    """The backend's OpenAPI document (cached briefly; ``{}`` when unavailable)."""
    base = _api_base_url()
    with _api_spec_lock:
        fresh = time.monotonic() - _api_spec_cache["at"] < shared._API_SPEC_TTL_SEC
        if fresh and _api_spec_cache["base"] == base and _api_spec_cache["spec"] is not None:
            return _api_spec_cache["spec"]
    spec: dict[str, Any] = {}
    try:
        r = _api_request("GET", "/openapi.json", timeout=3.0)
        if r.status_code == 200 and isinstance(r.json(), dict):
            spec = r.json()
    except Exception as exc:
        logger.debug("Could not read the API schema: %s", exc)
    with _api_spec_lock:
        _api_spec_cache.update(at=time.monotonic(), base=base, spec=spec)
    return spec


def _api_form_fields(path: str) -> set[str] | None:
    """Names of the form fields the POST endpoint *path* accepts.

    Returns None when the schema cannot be read, so the caller can decide
    not to rely on the endpoint.
    """
    spec = _api_openapi()
    try:
        content = spec["paths"][path]["post"]["requestBody"]["content"]
        schema = next(iter(content.values()))["schema"]
        if "allOf" in schema and schema["allOf"]:
            schema = schema["allOf"][0]
        if "$ref" in schema:
            schema = spec["components"]["schemas"][schema["$ref"].rsplit("/", 1)[-1]]
        return set(schema.get("properties", {}))
    except Exception:
        return None
