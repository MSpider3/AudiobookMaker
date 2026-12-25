"""
app.py  —  AudiobookMaker Gradio UI
=====================================
Run:  python app.py
Opens: http://localhost:7860

One narrator voice reads the whole book. The UI collects the settings, then
runs generation in this process (``run_pipeline``) or hands it to the local
FastAPI backend (``api/``) when that is healthy.

The page lives in ``ui/``: ``tabs`` creates the components, ``page`` wires them
to the handlers in ``handlers`` and ``generate``. Every handler that needs the
generation settings receives the same ordered list of component values
(``form._UI_KEYS``) and turns it into an ``AudiobookConfig`` with
``form._build_config``.

Environment
-----------
ABM_API_URL
    Base URL of the FastAPI backend (default ``http://127.0.0.1:8000``).
    Set to an empty string to never use the backend.
ABM_API_SECRET
    Shared secret, sent as ``x-api-key`` on every backend request.
ABM_MULTI_USER
    ``1`` binds each book's progress to the browser that started it (for
    hosting the UI for several people). Off by default: on a single-user
    machine there is nothing to protect and a lock would only lock the
    user out after a page reload.
ABM_SHOW_MOCK_PROVIDER
    ``1`` lists hidden test engines in the provider dropdown.
ABM_SKIP_ENGINE_CHECK
    ``1`` lets Generate / Test Voice try an engine whose pip requirements
    look unmet in this environment.
"""
from __future__ import annotations

import logging
import os
import sys
from typing import Any

import gradio as gr  # type: ignore

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from ui.page import _style_kwargs, build_app  # noqa: E402


def _launch_kwargs() -> dict[str, Any]:
    """Arguments for ``demo.launch()``."""
    allowed = [_ROOT]
    output_base = os.environ.get("ABM_OUTPUT_BASE", "").strip()
    if output_base:
        allowed.append(os.path.realpath(output_base))
    kwargs: dict[str, Any] = {
        "server_name": "localhost",
        "server_port": 7860,
        "share": False,
        "show_error": True,
        "allowed_paths": allowed,
    }
    kwargs.update(_style_kwargs(gr.Blocks.launch))
    return kwargs


def main() -> None:
    """Builds the UI and serves it."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    demo = build_app()
    demo.launch(**_launch_kwargs())


if __name__ == "__main__":
    main()
