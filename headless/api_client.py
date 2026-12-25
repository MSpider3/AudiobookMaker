"""Hands a run to the API server and follows it to the end."""
from __future__ import annotations

import dataclasses
import os
import queue
import time
from typing import Any

from audiobook_factory.config import AudiobookConfig
from audiobook_factory.text_extractor import ExtractedChapter


_DEFAULT_API_URL: str = "http://127.0.0.1:8000"
_API_HEALTH_ATTEMPTS: int = 3
_API_REQUEST_TIMEOUT_SEC: float = 60.0
_API_POLL_SEC: float = 2.0

# Consecutive failed polls before the run is declared lost (about a minute).
_API_MAX_POLL_FAILURES: int = 30

# How long to keep following a task after asking the server to cancel it.
_API_CANCEL_WAIT_SEC: float = 30.0

# Non-interactive output (notebooks, logs) gets a progress line per this many percent.
_PROGRESS_STEP_PERCENT: float = 5.0


class _ApiDeclined(Exception):
    """The API server did not take the task; nothing was enqueued."""


class _ApiTaskFailed(Exception):
    """A task accepted by the API server ended in the failed state."""


class _ApiError(Exception):
    """The API server rejected the request, or contact with it was lost."""


def _api_base_url() -> str:
    """Base URL of the API server (``ABM_API_URL`` or the local default)."""
    return (os.environ.get("ABM_API_URL") or _DEFAULT_API_URL).rstrip("/")


def _api_headers() -> dict[str, str]:
    """Auth header for the API server when ``ABM_API_SECRET`` is set."""
    secret = os.environ.get("ABM_API_SECRET", "")
    return {"x-api-key": secret} if secret else {}


def _is_api_healthy() -> bool:
    import requests
    url = f"{_api_base_url()}/api/v1/health"
    for attempt in range(_API_HEALTH_ATTEMPTS):
        try:
            r = requests.get(url, timeout=4.0)
            if r.status_code == 200 and r.json().get("status") == "ok":
                return True
        except Exception:
            pass
        if attempt + 1 < _API_HEALTH_ATTEMPTS:
            time.sleep(0.5)
    return False


def _api_error_detail(response: Any) -> tuple[str, str, dict]:
    """Returns ``(code, message, detail)`` from an API error response."""
    try:
        detail = response.json().get("detail")
    except Exception:
        return "", (getattr(response, "text", "") or "")[:300], {}
    if isinstance(detail, dict):
        return str(detail.get("code") or ""), str(detail.get("message") or detail), detail
    return "", str(detail or ""), {}


def _run_via_api(
    cfg: AudiobookConfig,
    chapters: list[ExtractedChapter],
    log_q: queue.Queue,
    prog_q: queue.Queue,
    cancel: Any,
) -> list[str]:
    """Runs the job on the API server, relaying its log lines and progress.

    Returns the output files of the completed task (empty when cancelled).

    Raises
    ------
    _ApiDeclined
        The server did not accept the task — the caller may run it locally.
    _ApiTaskFailed
        The task was accepted and failed; the message is the server's
        ``error_message``.
    _ApiError
        The server rejected the request as invalid, or contact with it was
        lost after the task was enqueued. The task is not re-run locally:
        it may still be running there.
    """
    import requests

    base = _api_base_url()
    headers = _api_headers()
    payload = {
        "config": dataclasses.asdict(cfg),
        "chapters": [
            {"num": ch.num, "title": ch.title, "text": ch.text, "sentences": ch.sentences,
             "narration_cues": ch.narration_cues}
            for ch in chapters
        ],
    }
    try:
        r = requests.post(
            f"{base}/api/v1/generate", json=payload, headers=headers,
            timeout=_API_REQUEST_TIMEOUT_SEC,
        )
    except requests.RequestException as exc:
        raise _ApiDeclined(f"the API server could not be reached ({exc})") from exc

    if r.status_code == 401:
        raise _ApiDeclined(
            "the API server requires an API key — set ABM_API_SECRET to the server's secret"
        )
    if r.status_code == 429:
        raise _ApiDeclined("the API server is rate-limiting requests")
    if r.status_code >= 400:
        code, message, detail = _api_error_detail(r)
        if code == "output_dir_outside_base":
            raise _ApiDeclined(
                f"the output directory {cfg.output_dir} is outside the API server's "
                f"output base ({detail.get('output_base', 'audiobook_output')})"
            )
        raise _ApiError(f"The API server rejected the request (HTTP {r.status_code}): {message}")

    task_id = r.json()["task_id"]
    cancel.task_id = task_id
    log_q.put(f"✅ Enqueued. Task ID: {task_id}")

    total = max(1, len(chapters))
    seen = 0
    failures = 0
    cancel_deadline: float | None = None
    while True:
        if cancel.is_cancelled and cancel_deadline is None:
            cancel_deadline = time.monotonic() + _API_CANCEL_WAIT_SEC
            try:
                requests.post(f"{base}/api/v1/tasks/{task_id}/cancel", headers=headers, timeout=5)
            except Exception as exc:
                log_q.put(f"⚠️ Could not send the cancel request to the API server: {exc}")

        try:
            poll = requests.get(
                f"{base}/api/v1/tasks/{task_id}", params={"since": seen},
                headers=headers, timeout=10,
            )
            if poll.status_code == 404:
                raise _ApiError(
                    f"The API server no longer knows task {task_id} (was it restarted?)."
                )
            poll.raise_for_status()
            st = poll.json()
            failures = 0
        except _ApiError:
            raise
        except Exception as exc:
            failures += 1
            if failures >= _API_MAX_POLL_FAILURES:
                raise _ApiError(
                    f"Lost contact with the API server ({exc}). "
                    f"Task {task_id} may still be running there."
                ) from exc
            if cancel_deadline is not None and time.monotonic() > cancel_deadline:
                return []
            time.sleep(_API_POLL_SEC)
            continue

        # The server returns only the lines after `since`; a server without
        # that parameter returns the whole list every time.
        logs = st.get("logs") or []
        if "log_count" in st:
            new_lines = logs
            seen = int(st["log_count"])
        else:
            new_lines = logs[seen:]
            seen = len(logs)
        for line in new_lines:
            log_q.put(line)
        if st.get("progress"):
            prog_q.put((float(st["progress"]) * total, float(total)))

        status = st.get("status")
        if status == "completed":
            return [f for f in (st.get("output_files") or []) if isinstance(f, str)]
        if status == "failed":
            raise _ApiTaskFailed(st.get("error_message") or "the server gave no error message")
        if status == "cancelled":
            cancel.cancel()
            return []
        if cancel_deadline is not None and time.monotonic() > cancel_deadline:
            return []
        time.sleep(_API_POLL_SEC)
