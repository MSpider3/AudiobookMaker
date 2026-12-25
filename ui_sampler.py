"""
ui_sampler.py
=============
The "Sampler" tab: hear a book's start, or one paragraph in several engines,
before a full run; and auto-tune the sampling settings on chapter 1.

The logic (``plan_sample``, ``run_sample``) is plain Python so it is tested
without Gradio; ``build_tab`` only wires it to the app's own helpers, which
are passed in as ``app`` (``ui.page._page_api``, no import cycle). Takes are spoken through
the app's Test Voice path (``preview_trial``): the backend's model when the
backend is up (it owns the GPU then), else the shared preview model here, under
``engine_trial.gpu_exclusive``. Both are refused while a book generates.
"""
from __future__ import annotations

import contextlib
import dataclasses
import logging
import os
import re
import shutil
import tempfile
import threading
import time
from functools import partial
from typing import Any, Callable

from audiobook_factory import auto_tune, voice_palette
from audiobook_factory.utils import md_escape
from audiobook_factory.engine_trial import TrialRefused, TrialResult, TrialVariant, gpu_exclusive, try_engines

logger = logging.getLogger(__name__)

__all__ = ["MODE_BOOK", "MODE_ENGINES", "plan_sample", "run_sample", "preview_trial", "backend_problem", "scoring_device", "build_tab"]

MODE_BOOK: str = "The text above, current settings"
MODE_ENGINES: str = "One paragraph, several engines"
_MAX_PLAYERS: int = 6
_VARIED_MINUTES: float = 2.0   # plan_sample reads about 2.5 minutes
_STALE_DIR_SEC: float = 86400.0
_DIR_PREFIXES: tuple[str, ...] = ("abm_sample_", "abm_tune_")
_DIR_LOCK = threading.Lock()
_LAST_DIR: dict[str, str] = {}   # prefix -> the folder this process last made (its audio is still on a player)
_SWEPT: list[bool] = []


def _sweep_stale_dirs(now: float | None = None) -> None:
    """Removes sample/tune folders a crashed earlier process left in the temp dir (older than a day)."""
    root = tempfile.gettempdir()
    cutoff = (time.time() if now is None else now) - _STALE_DIR_SEC
    for name in os.listdir(root):
        path = os.path.join(root, name)
        if name.startswith(_DIR_PREFIXES) and os.path.isdir(path) and not os.path.islink(path):
            try:
                if os.path.getmtime(path) < cutoff:
                    shutil.rmtree(path, ignore_errors=True)
            except OSError:
                logger.debug("Could not inspect %s", path, exc_info=True)


def _fresh_dir(prefix: str) -> str:
    """A new temp folder for *prefix*; the previous one of that kind is removed (at most one is kept)."""
    with _DIR_LOCK:
        if not _SWEPT:
            _SWEPT.append(True)
            _sweep_stale_dirs()
        old = _LAST_DIR.get(prefix)
        if old:
            shutil.rmtree(old, ignore_errors=True)
        _LAST_DIR[prefix] = tempfile.mkdtemp(prefix=prefix)
        return _LAST_DIR[prefix]


def _first_paragraph(text: str) -> str:
    for block in re.split(r"\n\s*\n", text or ""):
        if block.strip():
            return " ".join(block.split())
    return ""


def plan_sample(mode: str, text: str, engines: list[str], current: TrialVariant) -> tuple[str, list]:
    """The text to read and what to read it with.

    Book start: about two minutes of *text* with the current settings.
    Engines: the first paragraph in each chosen engine (the old list form).
    """
    if mode == MODE_ENGINES:
        chosen = list(dict.fromkeys(engines))[:_MAX_PLAYERS]
        if not chosen:
            raise ValueError("Choose at least one engine.")
        return _first_paragraph(text), chosen
    return auto_tune.slice_text(text), [current]


def run_sample(
    mode: str, text: str, engines: list[str], current: TrialVariant, voice: str, transcript: str,
    out_dir: str, language: str = "English", device: str = "cuda:0", *,
    trial: Callable[..., list[TrialResult]] = try_engines,
    guard: Callable[[], Any] = gpu_exclusive,
) -> list[TrialResult]:
    """Makes the sample(s); raises ``TrialRefused`` while a book generates."""
    sample, items = plan_sample(mode, text, engines, current)
    if not sample.strip():
        raise ValueError("There is no text to read.")
    with guard():
        return trial(items, voice, transcript, sample, out_dir, language, device, log=logger.info)


def _safe_name(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name) or "take"


def preview_trial(
    synthesize: Callable[[Any, str], bytes], cfg: Any, release: Callable[[], None] | None = None,
    check: Callable[[], str] | None = None,
) -> Callable[..., list[TrialResult]]:
    """A ``trial`` (same call as ``try_engines``) that speaks each take with *synthesize*.

    *synthesize* is the app's ``_synthesize_preview(cfg, text)``: it uses the
    backend's model when the backend is up, so the sampler never loads a second
    model next to it. A take of the book's own engine keeps every setting of
    *cfg* (model size, quantization...) plus the take's overrides; another
    engine starts from its recommended settings. *release* runs after the last
    take (frees the local preview model before Whisper loads). *check*
    returns a reason to stop ("" to go on); it runs before each take and a
    stop raises ``TrialRefused`` (the takes so far are dropped).
    """
    from audiobook_factory.engine_trial import _variant_config

    def trial(items: list, voice: str, transcript: str, text: str, out_dir: str,
              language: str = "English", device: str = "cuda:0", log: Any = None) -> list[TrialResult]:
        import soundfile as sf

        os.makedirs(out_dir, exist_ok=True)
        results: list[TrialResult] = []
        try:
            for item in items:
                auto_tune.stop_if_busy(check)
                variant = item if isinstance(item, TrialVariant) else TrialVariant(engine=str(item))
                result = TrialResult(engine=variant.engine, label=variant.label, settings=dict(variant.overrides))
                results.append(result)
                try:
                    if variant.engine == cfg.tts_provider_name:
                        overrides = dict(variant.overrides)
                        options = {**(cfg.tts_options or {}), **(overrides.pop("tts_options", None) or {})}
                        take_cfg = dataclasses.replace(cfg, **overrides, tts_options=options)
                    else:
                        take_cfg = _variant_config(variant, voice, transcript, language)
                    started = time.time()
                    wav = synthesize(take_cfg, text)
                    result.synth_seconds = time.time() - started
                    result.wav_path = os.path.join(out_dir, _safe_name(variant.label or variant.engine) + ".wav")
                    with open(result.wav_path, "wb") as fh:
                        fh.write(wav)
                    result.audio_seconds = round(sf.info(result.wav_path).duration, 1)
                    result.ok = True
                except Exception as exc:  # one failing take must not stop the others
                    result.error = str(exc) or type(exc).__name__
                    logger.info("Sample take %s failed: %s", variant.label or variant.engine, result.error)
        finally:
            if release is not None:
                release()
        return results

    return trial


def backend_problem(app: Any) -> str:
    """Why a trial cannot run because of the backend ("" when it can).

    With the backend up its model is used for the takes; it must not be
    generating a book (scoring loads Whisper here, next to it).
    """
    if not app.is_api_healthy():
        return ""
    try:
        r = app._api_request("GET", "/api/v1/tasks", timeout=5)
        busy = r.status_code != 200 or any(
            t.get("status") in ("queued", "running") for t in (r.json().get("tasks") or [])
        )
    except Exception as exc:
        logger.info("Could not list backend tasks: %s", exc)
        busy = True
    return "⚠️ The backend is generating a book. Try again after it finishes." if busy else ""


def scoring_device() -> str:
    """Device for Whisper and the speaker model here: the freest GPU with room, else the CPU."""
    from audiobook_factory.chunk_verifier import SCORING_MIN_FREE_GB, ChunkVerifier
    return ChunkVerifier._freest_device(SCORING_MIN_FREE_GB)


def _book_chapters(app: Any, book_vals: tuple[Any, ...]) -> tuple[list, str]:
    """``(the selected chapters that have text, "")`` or ``([], why not)``.

    *book_vals* are the book inputs: file, scan, page ranges, OCR, chapter
    cache, choices, selection, language.
    """
    file_obj, scan, ranges, ocr, cache, choices, selected, language = book_vals
    path = app._file_path(file_obj)
    if not path:
        return [], "⚠️ Upload a book on the Book tab first."
    selection, page_ranges, problem = app._selection_inputs(scan, ranges, choices, selected)
    if problem:
        return [], problem
    try:
        chapters, _cache, _reused = app._extract_chapters(path, selection, page_ranges, ocr, cache, language=language)
    except Exception as exc:
        return [], app._extraction_message(exc)
    return [c for c in (chapters or []) if c.text and c.text.strip()], ""


def chapter_one_text(app: Any, book_vals: tuple[Any, ...]) -> tuple[str, str]:
    """``(text of the first selected chapter, "")`` or ``("", why not)``."""
    chapters, problem = _book_chapters(app, book_vals)
    if problem:
        return "", problem
    return (chapters[0].text, "") if chapters else ("", "⚠️ Chapter 1 has no text.")


def sample_text(app: Any, book_vals: tuple[Any, ...], varied: bool) -> tuple[str, str]:
    """``(text for the sample box, message)``: the book's start, or passages from all over it."""
    chapters, problem = _book_chapters(app, book_vals)
    if problem:
        return "", problem
    if not chapters:
        return "", "⚠️ The selected chapters have no text."
    if not varied:
        return auto_tune.slice_text("\n\n".join(c.text for c in chapters[:3])), "📖 Text taken from the start of the book."
    from audiobook_factory.config import AudiobookConfig
    from audiobook_factory.preview_passages import preview_book

    try:
        picked, _script, passages = preview_book(
            list(enumerate(chapters, 1)), AudiobookConfig(language=book_vals[-1]), _VARIED_MINUTES)
    except ValueError as exc:
        return "", f"⚠️ {md_escape(exc)}"
    found = ", ".join(sorted(set().union(*(p.kinds for p in passages)))) or "narration"
    return "\n\n".join(c.text for c in picked), f"📖 {len(picked)} passage(s) picked from the selected chapters: {md_escape(found)}."


def _current_variant(cfg: Any) -> TrialVariant:
    return TrialVariant(cfg.tts_provider_name, "current", {
        "temperature": cfg.temperature, "top_p": cfg.top_p, "speed": cfg.speed,
        "tts_options": dict(cfg.tts_options or {}),
    })


def build_tab(app: Any, C: dict[str, Any], cfg_keys: tuple[str, ...]) -> None:
    """Adds the Sampler tab. Call inside ``with gr.Tabs():``.

    ``app`` holds the page functions (for ``_build_config``, ``_voice_problem``,
    ``_active_local_run``, ``is_api_healthy`` and the provider list).
    """
    import gradio as gr
    from audiobook_factory.tts_providers import list_providers

    cfg_inputs = [C[key] for key in cfg_keys]
    book_inputs = [C["book_file"], C["scan_state"], C["page_ranges"], C["epub_ocr"],
                   C["chapters_cache"], C["all_choices"], C["selected_chapters"], C["language"]]

    def prepare(vals: tuple[Any, ...]) -> tuple[Any, str]:
        """The config, or a message why a trial cannot run."""
        try:
            cfg = app._build_config(app._ui_values(vals))
            if cfg.voice_palette:  # takes and voice scores use the neutral recording
                cfg = voice_palette.reference(cfg)
        except ValueError as exc:
            return None, f"⚠️ {md_escape(exc)}"
        active = app._active_local_run()
        if active is not None:
            return None, f"⚠️ '{md_escape(active.book_title)}' is being generated. Try again after it finishes."
        problem = backend_problem(app)
        if problem:
            return None, problem
        return cfg, app._voice_problem(cfg) or ""

    def hooks(cfg: Any) -> dict[str, Any]:
        """Takes go through Test Voice: the backend's model, or a local one under the GPU guard."""
        if app.is_api_healthy():
            return {"trial": preview_trial(app._synthesize_preview, cfg, check=lambda: backend_problem(app)),
                    "guard": contextlib.nullcontext}
        from audiobook_factory import tts_preview
        return {"trial": preview_trial(app._synthesize_preview, cfg, tts_preview._cleanup_preview_provider),
                "guard": gpu_exclusive}

    def players(results: list[TrialResult]) -> list[Any]:
        files = [r.wav_path if r.ok else None for r in results][:_MAX_PLAYERS]
        files += [None] * (_MAX_PLAYERS - len(files))
        return [gr.update(value=f, visible=f is not None) for f in files]

    def on_sample(mode, text, engines, *vals):
        cfg, problem = prepare(vals)
        if cfg is None or problem:
            return [problem or "", *players([])]
        out = _fresh_dir("abm_sample_")
        try:
            results = run_sample(mode, text, engines or [], _current_variant(cfg), cfg.voice_file,
                                 cfg.voice_transcript, out, cfg.language, **hooks(cfg))
        except (TrialRefused, ValueError) as exc:
            return [f"⚠️ {md_escape(exc)}", *players([])]
        except Exception as exc:
            logger.exception("Sampler failed")
            return [f"❌ Sampler failed: {md_escape(exc)}", *players([])]
        from audiobook_factory.engine_trial import table
        return [table(results), *players(results)]

    def on_tune(*all_vals):
        book_vals, vals = all_vals[:len(book_inputs)], all_vals[len(book_inputs):]
        cfg, problem = prepare(vals)
        if cfg is None or problem:
            return [problem or "", None, *players([])]
        text, problem = chapter_one_text(app, book_vals)
        if problem:
            return [problem, None, *players([])]
        out = _fresh_dir("abm_tune_")
        base = _current_variant(cfg).overrides
        try:
            report = auto_tune.run_auto_tune(
                text, cfg.tts_provider_name, base, cfg.voice_file, cfg.voice_transcript, out,
                language=cfg.language, score_device=scoring_device, info=app._provider_info(cfg.tts_provider_name),
                floor=cfg.verify_min_voice_similarity, check=lambda: backend_problem(app), **hooks(cfg),
            )
        except (TrialRefused, ValueError) as exc:
            return [f"⚠️ {md_escape(exc)}", None, *players([])]
        except Exception as exc:
            logger.exception("Auto-tune failed")
            return [f"❌ Auto-tune failed: {md_escape(exc)}", None, *players([])]
        shown = [TrialResult(engine=t.label, ok=t.ok, wav_path=t.wav_path) for t in report.takes]
        message = report.table + (f"\n\n⚠️ {report.warning}" if report.warning else "")
        best = {"overrides": report.best.overrides, "engine": cfg.tts_provider_name} if report.best else None
        return [message, best, *players(shown)]

    def on_use(best, options_state):
        """Applies the chosen take to the sliders (and the engine's options)."""
        if not best:
            return gr.update(), gr.update(), gr.update(), options_state, "⚠️ Run Auto-tune first."
        o = best["overrides"]
        state = options_state
        if "tts_options" in o:
            state = {**(options_state or {}), best["engine"]: dict(o["tts_options"])}
        return (o.get("temperature", gr.update()), o.get("top_p", gr.update()),
                o.get("speed", gr.update()), state,
                "✅ Applied. Engine-specific options show their new value after you reselect the engine.")

    def fill(varied, *vals):
        text, message = sample_text(app, vals, varied)
        return text or gr.update(), message

    with gr.Tab("🎚️ Sampler"):
        gr.Markdown("Hear part of the book, or one paragraph in several engines, before a full run. "
                    "Not available while a book is generating.")
        text = gr.Textbox(label="Text", lines=6)
        with gr.Row():
            fill_start = gr.Button("Fill from the start of the book")
            fill_varied = gr.Button("Fill with varied passages of the selected chapters")
        mode = gr.Radio([MODE_BOOK, MODE_ENGINES], value=MODE_BOOK, label="Sample")
        engines = gr.CheckboxGroup(label="Engines (for the several-engines sample)",
                                   choices=[i.name for i in list_providers()])
        run = gr.Button("Make sample", variant="primary")
        tune = gr.Button("Auto-tune on chapter 1 (about 4 settings)")
        status = gr.Markdown()
        slots = [gr.Audio(label=f"Take {i + 1}", visible=False) for i in range(_MAX_PLAYERS)]
        best_state = gr.State(None)
        use = gr.Button("Use this")
        use_note = gr.Markdown()
        fill_start.click(partial(fill, False), inputs=book_inputs, outputs=[text, status])
        fill_varied.click(partial(fill, True), inputs=book_inputs, outputs=[text, status])
        run.click(on_sample, inputs=[mode, text, engines, *cfg_inputs], outputs=[status, *slots])
        tune.click(on_tune, inputs=[*book_inputs, *cfg_inputs], outputs=[status, best_state, *slots])
        use.click(on_use, inputs=[best_state, C["tts_options"]],
                  outputs=[C["temperature"], C["top_p"], C["speed"], C["tts_options"], use_note])
