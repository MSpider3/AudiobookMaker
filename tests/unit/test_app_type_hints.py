"""
tests/unit/test_app_type_hints.py
=================================
Regression test to ensure type annotations across ui/ and cli.py can be
evaluated via typing.get_type_hints without raising NameError (such as 'Any'
or 'AudiobookConfig').

Gradio event listeners inspect callback signatures via typing.get_type_hints(),
which evaluates string annotations in the module namespace.
"""
from __future__ import annotations

import importlib
import inspect
import pkgutil
import typing

import ui


def _ui_functions():
    """Every function defined in a module of the page."""
    for info in pkgutil.iter_modules(ui.__path__):
        module = importlib.import_module(f"ui.{info.name}")
        for name, obj in inspect.getmembers(module, inspect.isfunction):
            if obj.__module__ == module.__name__:
                yield name, obj


def test_app_functions_type_hints():
    """Verify all functions of the page have valid, evaluatable type annotations."""
    functions_checked = 0
    for _name, obj in _ui_functions():
        assert isinstance(typing.get_type_hints(obj), dict)
        functions_checked += 1

    assert functions_checked >= 100, f"Expected at least 100 page functions, got {functions_checked}"


def test_check_existing_progress_type_hints():
    """Explicitly verify check_existing_progress type hints evaluate cleanly with Any."""
    from ui.handlers import on_progress_upload_handler
    from ui.results import check_existing_progress
    from ui.sessions import _get_session_id

    hints_check = typing.get_type_hints(check_existing_progress)
    assert "book_title" in hints_check
    assert "request" in hints_check
    # Gradio only injects the request when the annotation IS gr.Request;
    # ``Any | None`` silently received None.
    import gradio as gr
    # Python 3.10 reports a parameter defaulting to None as Optional; Gradio accepts both.
    assert hints_check["request"] in (gr.Request, typing.Optional[gr.Request])

    hints_sess = typing.get_type_hints(_get_session_id)
    assert "request" in hints_sess

    hints_upload = typing.get_type_hints(on_progress_upload_handler)
    assert "file_obj" in hints_upload


def test_cli_functions_type_hints():
    """Verify all functions of the command line have valid, evaluatable type annotations."""
    import importlib
    import pkgutil

    import cli
    import headless

    modules = [cli, *(importlib.import_module(f"headless.{m.name}") for m in pkgutil.iter_modules(headless.__path__))]
    functions_checked = 0
    for module, (name, obj) in ((m, item) for m in modules for item in inspect.getmembers(m)):
        if inspect.isfunction(obj) and getattr(obj, "__module__", None) == module.__name__:
            hints = typing.get_type_hints(obj)
            assert isinstance(hints, dict)
            functions_checked += 1

    assert functions_checked >= 60, f"Expected at least 60 cli functions, got {functions_checked}"


def test_request_parameters_are_typed_for_gradio_injection():
    """Every handler with a ``request`` parameter must annotate it as gr.Request."""
    import gradio as gr

    handlers = [
        obj for name, obj in _ui_functions()
        if name.startswith(("on_", "check_")) and "request" in inspect.signature(obj).parameters
    ]
    assert len(handlers) >= 6
    for handler in handlers:
        assert typing.get_type_hints(handler)["request"] in (gr.Request, typing.Optional[gr.Request]), handler.__name__


def test_build_app_succeeds():
    """Verify build_app creates Gradio Blocks without crashing on event listener registration."""
    from app import build_app

    demo = build_app()
    assert demo is not None
