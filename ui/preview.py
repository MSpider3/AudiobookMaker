"""Voice tests, designed voices and voice presets."""
from __future__ import annotations

import dataclasses
import logging
import os
import shutil
import subprocess
from typing import Any, Callable

import gradio as gr  # type: ignore

from audiobook_factory.pipeline import AudiobookConfig, preview_tts
from ui import api_client, engines, form, run_manager, shared

logger = logging.getLogger(__name__)


def _preview_provider(cfg: AudiobookConfig) -> Any:
    """The provider instance ``preview_tts`` uses, created if necessary.

    Shares the pipeline's one-model preview cache, so designing a voice or
    saving a preset reuses the model a voice test already loaded. The caller
    holds ``pipeline._preview_cache_lock``.
    """
    import audiobook_factory.pipeline as pipeline_module

    return pipeline_module._cached_preview_provider(cfg)


def _release_preview_provider() -> None:
    """Frees the cached preview model."""
    import audiobook_factory.pipeline as pipeline_module

    try:
        pipeline_module._cleanup_preview_provider()
    except Exception as exc:
        logger.debug("Could not release the preview model: %s", exc)


def _stretch_preview(wav_bytes: bytes, speed: float) -> bytes:
    """Time-stretches a preview clip the way the pipeline stretches chapters."""
    speed = min(2.0, max(0.5, float(speed or 1.0)))
    if abs(speed - 1.0) < 0.01 or shutil.which("ffmpeg") is None:
        return wav_bytes
    source = shared._temp_file("preview_in.wav")
    target = shared._temp_file("preview_out.wav")
    try:
        with open(source, "wb") as fh:
            fh.write(wav_bytes)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", source, "-filter:a", f"atempo={speed:.3f}", target],
            check=True, timeout=60, stdin=subprocess.DEVNULL,
        )
        with open(target, "rb") as fh:
            return fh.read()
    except Exception as exc:
        logger.debug("Could not time-stretch the preview: %s", exc)
        return wav_bytes
    finally:
        for path in (source, target):
            shutil.rmtree(os.path.dirname(path), ignore_errors=True)


def _spoken_text(text: str, cfg: AudiobookConfig) -> str:
    """The text the pipeline would hand to the engine for *text*."""
    from audiobook_factory.pipeline import _prepare_speech_text

    return _prepare_speech_text(text, cfg)


def _synthesize_preview(cfg: AudiobookConfig, text: str) -> bytes:
    """Speaks *text* with *cfg* and returns WAV bytes.

    Goes through the backend when it is up. A backend that answers with an
    error is reported as that error: synthesizing here instead would load a
    second copy of the model next to the backend's.

    Raises
    ------
    _UiError
        With a message for the user.
    """
    import requests

    wav_bytes: bytes | None = None
    if api_client.is_api_healthy():
        try:
            r = api_client._api_request("POST", "/api/v1/voice-test", json={"config": dataclasses.asdict(cfg), "text": text})
        except requests.ConnectionError as exc:
            logger.info("Voice test: backend went away (%s); synthesizing in the UI process.", exc)
        else:
            if r.status_code != 200:
                raise shared._UiError(f"❌ The backend could not synthesize the preview: {api_client._api_error_detail(r)}")
            wav_bytes = r.content
    if wav_bytes is None:
        active = run_manager._active_local_run()
        if active is not None:
            raise shared._UiError(
                f"⚠️ '{active.book_title}' is being generated. Test the voice after it finishes "
                "(a preview would load a second copy of the model)."
            )
        try:
            wav_bytes = preview_tts(text, cfg)
        except Exception as exc:
            raise shared._UiError(f"❌ Preview failed: {exc}") from exc
    if not wav_bytes:
        raise shared._UiError("❌ The engine returned no audio. Check the voice settings.")
    info = engines._provider_info(cfg.tts_provider_name)
    if info is not None and not info.supports_speed:
        wav_bytes = _stretch_preview(wav_bytes, cfg.speed)
    return wav_bytes


def _with_preview_provider(cfg: AudiobookConfig, action: Callable[[Any], Any]) -> Any:
    """Runs *action(provider)* on the preview model.

    The backend has no endpoint for voice design or presets, so with the
    backend running the model is loaded here just for the call and released
    again straight away.
    """
    active = run_manager._active_local_run()
    if active is not None:
        raise shared._UiError(f"⚠️ '{active.book_title}' is being generated. Try again after it finishes.")
    import audiobook_factory.pipeline as pipeline_module

    backend_up = api_client.is_api_healthy()
    try:
        # One caller per model at a time, and never next to a loaded job pool.
        with pipeline_module._preview_cache_lock:
            try:
                pool = pipeline_module._pool_for_preview(cfg.tts_provider_name, cfg)
                provider = pool.acquire(
                    cancel_token=pipeline_module._Deadline(pipeline_module._PREVIEW_POOL_WAIT_SEC)
                ) if pool is not None else None
            except (RuntimeError, *pipeline_module._CANCELLED_ERRORS) as exc:
                if not isinstance(exc, RuntimeError):
                    exc = RuntimeError("A book is being generated. Try again after it finishes.")
                raise shared._UiError(f"⚠️ {exc}") from exc
            if provider is None:
                return action(_preview_provider(cfg))
            # The idle job model: borrowing it loads no second copy.
            try:
                provider.config = cfg
                return action(provider)
            finally:
                pool.release(provider)
    finally:
        if backend_up:
            _release_preview_provider()


# ── Voice Studio ──────────────────────────────────────────────────────────────

def on_test_voice(text: Any, *cfg_vals: Any) -> tuple[Any, str]:
    """Speaks the test sentence with exactly the settings Generate would use."""
    try:
        cfg = form._build_config(form._ui_values(cfg_vals))
    except ValueError as exc:   # a value outside the controls' range (e.g. via the Gradio API)
        return None, f"⚠️ {exc}"
    problem = form._voice_problem(cfg)
    if problem:
        return None, problem
    if not str(text or "").strip():
        return None, "⚠️ Enter some text to test."
    try:
        wav_bytes = _synthesize_preview(cfg, _spoken_text(str(text).strip(), cfg))
    except shared._UiError as exc:
        return None, str(exc)
    return shared._bytes_to_gradio_audio(wav_bytes), "✅ Preview ready!"


def on_audition(text: Any, *cfg_vals: Any) -> tuple[Any, str]:
    """Applies the current pronunciation fixes to *text* and plays the result."""
    try:
        cfg = form._build_config(form._ui_values(cfg_vals))
    except ValueError as exc:   # a value outside the controls' range (e.g. via the Gradio API)
        return None, f"⚠️ {exc}"
    text = str(text or "").strip()
    if not text:
        return None, "⚠️ Type a word or sentence to audition."
    problem = form._voice_problem(cfg)
    if problem:
        return None, problem
    spoken = _spoken_text(text, cfg)
    try:
        wav_bytes = _synthesize_preview(cfg, spoken)
    except shared._UiError as exc:
        return None, str(exc)
    fixes = len(cfg.pronunciation_map)
    return shared._bytes_to_gradio_audio(wav_bytes), f"✅ {fixes} fix(es) applied. Spoken as: “{spoken}”"


def _design_voice(force: bool, cfg_vals: tuple[Any, ...]) -> tuple[Any, str, Any]:
    try:
        cfg = form._build_config(form._ui_values(cfg_vals))
    except ValueError as exc:   # a value outside the controls' range (e.g. via the Gradio API)
        return None, f"⚠️ {exc}", None
    voice = engines._voice_ui(cfg.tts_provider_name, cfg.tts_model_name)
    if not voice.show_design:
        return None, "⚠️ This engine or model cannot design a voice from a description.", None
    if voice.mode == "design" and not cfg.tts_instruct:
        return None, "⚠️ Describe the narrator's voice in the voice instruction box first.", None
    try:
        wav_bytes, _rate, spoken = _with_preview_provider(
            cfg, lambda provider: provider.design_voice(cfg.tts_instruct or None, None, cfg.language, force=force),
        )
        path = shared._temp_file("designed_voice.wav")
        with open(path, "wb") as fh:
            fh.write(wav_bytes)
    except shared._UiError as exc:
        return None, str(exc), None
    except Exception as exc:
        logger.exception("Voice design failed")
        return None, f"❌ Voice design failed: {exc}", None
    note = "The whole book is read in this voice." if not force else "New voice rolled; the book will use this one."
    return path, f"✅ {note} Sample text: “{spoken}”", {"wav": path, "text": spoken, "provider": cfg.tts_provider_name}


def on_design_voice(*cfg_vals: Any) -> tuple[Any, str, Any]:
    """Plays the voice the engine designs from the instruction."""
    return _design_voice(False, cfg_vals)


def on_reroll_voice(*cfg_vals: Any) -> tuple[Any, str, Any]:
    """Designs the voice again (a different one when the seed is random)."""
    return _design_voice(True, cfg_vals)


def _save_preset(cfg: AudiobookConfig, voice_ref: Any, transcript: str | None) -> tuple[Any, str]:
    info = engines._provider_info(cfg.tts_provider_name)
    if info is None or not info.supports_voice_preset:
        return gr.update(), "⚠️ This engine has no voice presets."
    path = shared._temp_file(f"{shared._safe_title(cfg.tts_provider_name)}_voice_preset.pt")
    try:
        described = _with_preview_provider(
            cfg, lambda provider: provider.save_voice_preset(path, voice_ref, transcript=transcript),
        )
    except shared._UiError as exc:
        return gr.update(), str(exc)
    except Exception as exc:
        logger.exception("Saving the voice preset failed")
        return gr.update(), f"❌ Could not save the preset: {exc}"
    saved = described.get("path") if isinstance(described, dict) else None
    saved = saved if saved and os.path.isfile(str(saved)) else path
    if not os.path.isfile(saved):
        return gr.update(), "❌ The engine reported success but wrote no preset file."
    return (
        gr.update(value=saved, visible=True),
        "✅ Preset saved. Download it, and upload it as “Voice preset file” next time "
        "instead of the reference clip.",
    )


def on_save_preset(*cfg_vals: Any) -> tuple[Any, str]:
    """Builds a voice preset from the current reference clip and transcript."""
    try:
        cfg = form._build_config(form._ui_values(cfg_vals))
    except ValueError as exc:   # a value outside the controls' range (e.g. via the Gradio API)
        return gr.update(), f"⚠️ {exc}"
    voice = engines._voice_ui(cfg.tts_provider_name, cfg.tts_model_name)
    if not cfg.voice_file and not voice.show_design:
        return gr.update(), "⚠️ Upload a reference clip first."
    problem = None if not cfg.voice_file else form._voice_problem(dataclasses.replace(cfg, voice_preset=""))
    if problem:
        return gr.update(), problem
    return _save_preset(cfg, cfg.voice_file or None, cfg.voice_transcript or None)


def on_save_designed_preset(design: Any, *cfg_vals: Any) -> tuple[Any, str]:
    """Saves the voice that was just designed as a preset."""
    try:
        cfg = form._build_config(form._ui_values(cfg_vals))
    except ValueError as exc:   # a value outside the controls' range (e.g. via the Gradio API)
        return gr.update(), f"⚠️ {exc}"
    wav_path = (design or {}).get("wav") if isinstance(design, dict) else None
    if not wav_path or not os.path.isfile(wav_path):
        return gr.update(), "⚠️ Design a voice sample first."
    if design.get("provider") != cfg.tts_provider_name:
        return gr.update(), "⚠️ That sample was designed with another engine. Design it again."
    with open(wav_path, "rb") as fh:
        wav_bytes = fh.read()
    return _save_preset(cfg, wav_bytes, str(design.get("text") or "") or None)


def on_preset_upload(preset_file: Any, provider: Any) -> str:
    """Describes an uploaded voice preset without loading a model."""
    path = shared._file_path(preset_file)
    if not path:
        return ""
    info = engines._provider_info(provider)
    name = getattr(info, "display_name", "this engine")
    reader = getattr(engines._provider_class(provider), "read_voice_preset_info", None)
    if callable(reader):
        try:
            described = reader(path) or {}
        except Exception as exc:
            # The message may quote the upload's temporary server path.
            reason = str(exc).replace(path, os.path.basename(path))
            return f"⚠️ Not a usable {name} preset: {reason}"
        made_for = described.get("model_id") or described.get("model") or ""
        suffix = f" (made with {made_for})" if made_for else ""
        return f"✅ Preset loaded{suffix}. The reference clip is not needed while it is set."
    return "✅ Preset loaded. The reference clip is not needed while it is set."
