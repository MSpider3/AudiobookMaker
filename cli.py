"""
cli.py — AudiobookMaker Headless CLI
======================================
Generate audiobooks without the Gradio web interface: from a
generation_progress.json (exported by the UI or written by an earlier run),
or straight from a book file.

Usage examples
--------------
# Resume / run a config exported by the UI (chapter text is cached in it):
    python cli.py audiobook_output/MyBook/generation_progress.json

# Straight from a book file, no JSON needed:
    python cli.py --book book.epub --voice-file narrator.wav
    python cli.py --book book.epub --voice-file narrator.wav \\
        --provider qwen --language English --output-format m4b --single-file

# See what would happen (config, engine, chapters, audio length) — loads no model:
    python cli.py generation_progress.json --dry-run

# List the TTS engines, their licences, options and install commands:
    python cli.py --list-providers

# A JSON exported on another machine: point it at this machine's files:
    python cli.py generation_progress.json \\
        --voice-file /path/to/narrator.wav --book-path /path/to/book.epub

# Override settings saved in the JSON:
    python cli.py generation_progress.json \\
        --speed 1.1 --pause 0.4 --para-pause 1.0 --bitrate 96 --verify asr \\
        --tts-option num_step=16 --tts-option denoise=false

# Only some chapters; regenerate chapters 3 and 7-9 even though they are done:
    python cli.py generation_progress.json --chapters 1-12
    python cli.py generation_progress.json --redo 3,7-9

# Re-synthesize only the chunks that failed verification (--dry-run lists them):
    python cli.py generation_progress.json --redo-flagged

# Regenerate everything, ignoring saved progress:
    python cli.py generation_progress.json --force-reprocess

# Embed a cover into the audio files already in the output directory:
    python cli.py generation_progress.json --embed-cover-only --cover-image cover.jpg

# Hear a short, varied sample of the book first (written to <output>/preview/):
    python cli.py generation_progress.json --preview-passages 4

# Let a small local AI model note how each line should sound, then speak:
    python cli.py --book book.epub --voice-file narrator.wav \\
        --director-model model.gguf --narration-mode expressive

# Rewrite tags and cover of the finished files, without speaking again:
    python cli.py generation_progress.json --update-tags-only

Exit status
-----------
    0    every requested chapter was generated (or was already complete)
    1    a fatal error, or at least one chapter failed
    2    invalid command line
    130  cancelled (Ctrl+C; a second Ctrl+C exits immediately)

Environment
-----------
    ABM_API_URL             API server to dispatch to (default http://127.0.0.1:8000)
    ABM_API_SECRET          sent as the x-api-key header when the server requires a key
    ABM_SKIP_INSTALL_CHECK  set to 1 to skip the "is the engine installed" check
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import queue
import shutil
import signal
import sys
import threading
import traceback
from typing import Any, Callable

# ── Ensure project root is on sys.path ───────────────────────────────────────
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from audiobook_factory.config import AudiobookConfig, validate
from audiobook_factory.pipeline import _chapter_has_text
from audiobook_factory.progress_io import read_progress_file
from audiobook_factory.text_extractor import ExtractedChapter
from audiobook_factory.utils import decode_done_message, encode_done_message, format_hms as _format_hms
from headless.api_client import (
    _ApiDeclined, _ApiError, _ApiTaskFailed, _PROGRESS_STEP_PERCENT, _api_base_url, _is_api_healthy,
    _run_via_api,
)
from headless.arguments import _build_parser
from headless.chapter_selection import (
    _all_outputs_present, _chapter_num, _is_completed, _load_chapters, _read_chapter_entries,
    _saved_entries,
)
from headless.console import (
    _CliError, _EXIT_CANCELLED, _EXIT_FAILED, _EXIT_OK, _IS_TTY, _err, _h, _info, _ok, _print_banner, _warn,
)
from headless.dry_run import _print_dry_run
from headless.engines import (
    _check_provider_installed, _has_import_error, _install_command, _install_help, _print_providers,
    _provider_info,
)
from headless.run_settings import (
    _PROGRESS_FILE_NAME, _build_audiobook_config, _load_book_settings, _load_config, _resolve_cover_image,
)


_SUMMARY_MAX_FLAGGED: int = 5


@dataclasses.dataclass
class _RunState:
    """Result of the generation thread, read by the main thread when it ends."""

    files: list[str] = dataclasses.field(default_factory=list)
    error: BaseException | None = None
    error_trace: str = ""


def _hard_exit(code: int) -> None:
    """Ends the process at once, without waiting for worker threads."""
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass
    os._exit(code)


def _make_sigint_handler(
    cancel: Any,
    hard_exit: Callable[[int], None] = _hard_exit,
) -> Callable[[int, object], None]:
    """Builds the Ctrl+C handler for a run that owns the token *cancel*.

    The first interrupt asks the pipeline to stop after the batch in flight
    (finished chapters and chunks stay on disk and are resumed next time).
    A second one exits with status 130 immediately — for when the cooperative
    stop is itself stuck, for example in a model download.
    """
    def _handler(signum: int, frame: object) -> None:
        if cancel.is_cancelled:
            print()
            print(_err("Second interrupt — exiting now."))
            hard_exit(_EXIT_CANCELLED)
            return
        cancel.cancel()
        print()
        print(_warn(
            "Interrupt received — stopping after the current batch. "
            "Press Ctrl+C again to exit immediately."
        ))

    return _handler


def _install_sigint_handler(cancel: Any) -> Any:
    """Installs the Ctrl+C handler; returns the previous one (None off the main thread)."""
    if threading.current_thread() is not threading.main_thread():
        return None
    return signal.signal(signal.SIGINT, _make_sigint_handler(cancel))


def _restore_sigint_handler(previous: Any) -> None:
    """Puts back the handler returned by :func:`_install_sigint_handler`."""
    if previous is not None and threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGINT, previous)


def _run_local(
    cfg: AudiobookConfig,
    chapters: list[ExtractedChapter],
    log_q: queue.Queue,
    prog_q: queue.Queue,
    cancel: Any,
) -> list[str]:
    """Runs the pipeline in this process."""
    from audiobook_factory.pipeline import run_pipeline
    return run_pipeline(cfg, chapters, log_q, prog_q, cancel)


def _retag(cfg: AudiobookConfig, meta: dict, settings: dict, chapters_raw: list[dict], tags: bool) -> int:
    """Rewrites finished files without TTS; returns the process exit status."""
    from audiobook_factory import retag

    colours = {"info": _info, "ok": _ok, "warn": _warn, "err": _err}

    def say(kind: str, message: str) -> None:
        print(colours[kind](message))

    try:
        if not tags:
            return retag.embed_cover(cfg, say)
        dest_json = os.path.join(cfg.output_dir, _PROGRESS_FILE_NAME)
        try:
            saved = read_progress_file(dest_json)
        except (OSError, ValueError):
            saved = {}
        entries = [list(chapters_raw), _read_chapter_entries(dest_json)]
        chapters = {
            (_chapter_num(entry, i), str(entry.get("title") or ""))
            for source in entries for i, entry in enumerate(source, 1)
        }
        old_titles = [str(saved.get("book_title") or ""),
                      str((saved.get("settings") or {}).get("book_title") or ""),
                      str(settings.get("book_title") or "")]
        # A cover nobody asked for (JSON, book, cover.* file) must not undo one embedded earlier.
        keep_cover = meta.get("_cover_source") != "configured file"
        return retag.update_tags(cfg, chapters, old_titles, keep_cover, say)
    except retag.RetagError as exc:
        raise _CliError(str(exc)) from exc


def _consume_queues(
    log_q: queue.Queue,
    prog_q: queue.Queue,
    cancel: Any,
    runner_thread: threading.Thread,
) -> list[str]:
    """Drain log and progress queues while the runner thread is alive."""
    last_step = -1.0
    line_open = False

    while runner_thread.is_alive() or not log_q.empty() or not prog_q.empty():
        # Progress
        try:
            while not prog_q.empty():
                cur, tot = prog_q.get_nowait()
                if tot <= 0:
                    continue
                pct = cur / tot * 100
                text = f"[Progress] {pct:.1f}% ({cur:.1f}/{tot:.0f} chapters)"
                if _IS_TTY:
                    # Overwrite the progress line in-place
                    print(f"\r  {_info(text)}", end="", flush=True)
                    line_open = True
                elif pct - last_step >= _PROGRESS_STEP_PERCENT or (pct >= 100 and last_step < 100):
                    # One line per step: notebooks and log files keep every "\r" line.
                    last_step = pct
                    print(f"  {text}", flush=True)
        except queue.Empty:
            pass

        # Log messages
        try:
            msg = log_q.get(timeout=0.15)
            done_files = decode_done_message(msg)
            if done_files is not None:
                out_files = [p for p in done_files if p and os.path.exists(p)]
                if line_open:
                    print()  # newline after progress line
                return out_files
            if line_open:
                print(f"\r  {msg}                                    ")
                line_open = False
            else:
                print(f"  {msg}", flush=True)
        except queue.Empty:
            pass

    if line_open:
        print()
    return []


def _clear_voice_cache() -> None:
    """Clear all preprocessed voice audio cache files."""
    from audiobook_factory.voice_preprocessor import _get_cache_dir, _CACHE_ENTRY_SUFFIX
    cache_dir = _get_cache_dir()
    count = 0
    if os.path.exists(cache_dir):
        for fname in os.listdir(cache_dir):
            if fname.endswith(_CACHE_ENTRY_SUFFIX):
                fpath = os.path.join(cache_dir, fname)
                try:
                    os.remove(fpath)
                    count += 1
                except OSError as exc:
                    print(_warn(f"Failed to remove cache file {fname}: {exc}"))
    print(_ok(f"✅ Cleared {count} voice preprocessing cache file(s)."))


def _seed_progress_file(json_path: str, dest_json: str) -> None:
    """Gives a new output directory its first progress file.

    The JSON named on the command line is copied only when the output
    directory has no progress file yet. Once it has one, that file is the
    newer record — copying over it on every start (as re-running a notebook
    cell does) reset every chapter finished since to whatever the exported
    JSON said. Settings still come from the JSON given: the pipeline writes
    this run's settings into the output directory's file.
    """
    if not json_path or os.path.abspath(json_path) == os.path.abspath(dest_json):
        return
    if os.path.exists(dest_json):
        print(_info(
            f"  ↻  Resuming: chapter progress is read from {dest_json}\n"
            "     (settings and overrides are taken from the JSON given on the command line)."
        ))
        return
    try:
        shutil.copy2(json_path, dest_json)
    except OSError as exc:
        print(_warn(f"  ⚠️  Could not copy progress JSON to output dir: {exc}"))


def _report_fatal(state: _RunState, cfg: AudiobookConfig) -> None:
    """Prints the reason a run died."""
    exc = state.error
    if isinstance(exc, _ApiTaskFailed):
        print(_err(f"  ❌ Task failed on the API server: {exc}"))
        return
    try:
        info = _provider_info(cfg.tts_provider_name)
    except Exception:
        info = None
    if _has_import_error(exc):
        # A missing or mismatched package: the install command helps, a
        # traceback through the model loader does not.
        print(_err(f"  ❌ TTS engine '{cfg.tts_provider_name}' could not be loaded: {exc}"))
        if info is not None:
            print(_install_help(cfg.tts_provider_name, info))
        return
    print(_err(f"  ❌ Fatal error: {exc}"))
    preflight_errors = getattr(getattr(exc, "result", None), "errors", None) or []
    for problem in preflight_errors:
        print(_err(f"     - {problem}"))
    warmup_failed = "warmups failed" in str(exc)
    if warmup_failed and info is not None and _install_command(info):
        # The pool reports only that every device failed to load the model.
        print(_warn(
            "     The cause is in the log above. If the engine's packages are missing "
            "or the wrong version:"
        ))
        print(_install_help(cfg.tts_provider_name, info))
    # Errors that already say what to do need no traceback; anything else is
    # unexpected and the traceback is what a bug report needs.
    self_explanatory = isinstance(exc, (_ApiError, _CliError)) or preflight_errors or warmup_failed
    if state.error_trace and (not self_explanatory or os.environ.get("ABM_DEBUG") == "1"):
        print(state.error_trace)


def _report_outcome(
    cfg: AudiobookConfig,
    numbered: list[tuple[int, ExtractedChapter]],
    out_files: list[str],
    state: _RunState,
    cancelled: bool,
) -> int:
    """Prints the final summary and returns the process exit status.

    0 only when every requested chapter that has text is marked completed in
    the output directory's progress file.
    """
    rule = _h("━" * 50)
    entries = {
        _chapter_num(entry, position): entry
        for position, entry in enumerate(_read_chapter_entries(os.path.join(cfg.output_dir, _PROGRESS_FILE_NAME)), 1)
    }
    requested = [(num, chapter) for num, chapter in numbered if _chapter_has_text(chapter)]
    skipped_empty = len(numbered) - len(requested)
    not_done = [(num, chapter) for num, chapter in requested if not _is_completed(entries.get(num))]
    flagged = [
        (num, chapter, entries[num].get("flagged_chunks") or [])
        for num, chapter in requested
        if num in entries and entries[num].get("flagged_chunks")
    ]
    audio_seconds = sum(
        float(entries[num].get("duration") or 0.0)
        for num, _ in requested if num in entries and _is_completed(entries[num])
    )

    print()
    print(rule)
    if state.error is not None:
        _report_fatal(state, cfg)
    if cancelled:
        print(_warn("  ⛔ Generation cancelled."))

    done_count = len(requested) - len(not_done)
    print(f"  {_h('Chapters:')} {done_count} of {len(requested)} completed"
          + (f"  ({skipped_empty} without text skipped)" if skipped_empty else "")
          + (f"  — {_format_hms(audio_seconds)} of audio" if audio_seconds else ""))

    if not_done and not cancelled:
        print(_err(f"  ❌ {len(not_done)} chapter(s) did not complete:"))
        for num, chapter in not_done:
            entry = entries.get(num) or {}
            reason = entry.get("last_error") or (
                "failed" if entry.get("status") == "failed" else "not generated"
            )
            print(_err(f"     Chapter {num} '{chapter.title}': {reason}"))
    if flagged:
        total_flagged = sum(len(chunks) for _, _, chunks in flagged)
        print(_warn(
            f"  ⚠️  {total_flagged} chunk(s) in {len(flagged)} chapter(s) were kept after "
            "failing verification — worth a listen:"
        ))
        for num, chapter, chunks in flagged:
            print(_warn(f"     Chapter {num} '{chapter.title}': {len(chunks)} chunk(s)"))
            for item in chunks[:_SUMMARY_MAX_FLAGGED]:
                if isinstance(item, dict):
                    print(_warn(f"       “{str(item.get('text', ''))[:70]}” ({item.get('reason', '')})"))

    if out_files:
        print(_ok(f"  ✅ {len(out_files)} file(s) in {cfg.output_dir}:"))
        for f in out_files:
            print(f"     {f}")
    elif not cancelled and state.error is None:
        print(_warn("  ⚠️  No output files were generated. Check the log above for errors."))

    if cancelled:
        code = _EXIT_CANCELLED
        print(_info("  Run the same command again to resume; finished chapters are skipped."))
    elif state.error is not None or not_done:
        code = _EXIT_FAILED
        if not_done and state.error is None:
            print(_info("  Run the same command again to retry the failed chapter(s); finished chapters are skipped."))
    else:
        code = _EXIT_OK
    print(rule)
    print()
    return code


def _generate(
    cfg: AudiobookConfig,
    chapters: list[ExtractedChapter],
    numbered: list[tuple[int, ExtractedChapter]],
    force_local: bool,
) -> int:
    """Runs the job (through the API server when it is up, else in-process),
    printing its log, and returns the process exit status."""
    from audiobook_factory.pipeline import CancelToken

    cancel = CancelToken()
    log_q: queue.Queue = queue.Queue()
    prog_q: queue.Queue = queue.Queue()
    state = _RunState()

    use_api = False
    if force_local:
        print(_info("  🖥️  Running locally in-process (--local)."))
    else:
        use_api = _is_api_healthy()
        if use_api:
            print(_info(f"  📡 FastAPI orchestrator is running at {_api_base_url()} — dispatching task to it."))
        else:
            print(_info("  🖥️  FastAPI orchestrator not detected — running locally in-process."))
    print()

    def _runner() -> None:
        try:
            files: list[str] | None = None
            if use_api:
                try:
                    files = _run_via_api(cfg, chapters, log_q, prog_q, cancel)
                except _ApiDeclined as declined:
                    log_q.put(f"⚠️ Not using the API server: {declined}. Running locally in-process instead.")
            if files is None:
                files = _run_local(cfg, chapters, log_q, prog_q, cancel)
            state.files = list(files or [])
        except BaseException as exc:  # noqa: BLE001 - reported by the main thread
            state.error = exc
            state.error_trace = traceback.format_exc()
        finally:
            log_q.put(encode_done_message(state.files))

    # The handler exists only while there is a token for it to cancel. Before
    # this point Ctrl+C raises KeyboardInterrupt as usual.
    previous_handler = _install_sigint_handler(cancel)
    try:
        t = threading.Thread(target=_runner, daemon=True, name="abm-cli-runner")
        t.start()
        out_files = _consume_queues(log_q, prog_q, cancel, t)
        t.join(timeout=10)
    finally:
        _restore_sigint_handler(previous_handler)

    cancelled = cancel.is_cancelled
    if cancelled:
        # Whatever the interrupted run raised on its way out is not the news.
        state.error = None
    return _report_outcome(cfg, numbered, out_files or state.files, state, cancelled)


def _preview_run(
    cfg: AudiobookConfig,
    meta: dict,
    settings: dict,
    numbered: list[tuple[int, ExtractedChapter]],
    minutes: float,
    dry_run: bool,
) -> tuple[AudiobookConfig, list[ExtractedChapter]]:
    """Picks the preview passages, lists them and returns the preview's config and chapters."""
    from audiobook_factory.preview_passages import preview_book, preview_config

    try:
        chapters, script, passages = preview_book(numbered, cfg, minutes)
    except ValueError as exc:
        raise _CliError(f"--preview-passages: {exc}") from exc
    if not passages:
        raise _CliError("--preview-passages: no text to take passages from.")
    total = sum(p.seconds for p in passages)
    print(_h(f"  Preview passages ({len(passages)}, about {_format_hms(total)})"))
    for chapter, passage in zip(chapters, passages):
        print(f"  {chapter.title}  ~{_format_hms(passage.seconds)}")
        print(f"       “{passage.first_words}”")
        print(f"       chosen for: {', '.join(sorted(passage.kinds)) or 'length'}")
    if cfg.book_credits:
        print(_info("  ℹ️  Credits are left out of a preview."))
    print()
    preview = preview_config(cfg, script)
    # A cover held in the JSON or the book is written out: into the preview, not the book's folder.
    if not dry_run and not preview.cover_image and meta.get("_cover_source"):
        preview.cover_image, _ = _resolve_cover_image(meta, settings, preview.output_dir, preview.book_path)
    return preview, chapters


def _reject_combinations(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Stops on flags that cannot work together."""
    given = {
        "--export-narration-script": getattr(args, "export_narration_script", None),
        "--embed-cover-only": getattr(args, "embed_cover_only", False),
        "--update-tags-only": getattr(args, "update_tags_only", False),
        "--preview-passages": getattr(args, "preview_passages", None) is not None,
        "--redo": getattr(args, "redo", None),
        "--redo-flagged": getattr(args, "redo_flagged", False),
        "--force-reprocess": getattr(args, "force_reprocess", False),
        "--dry-run": getattr(args, "dry_run", False),
        "--abs-library-dir": getattr(args, "abs_library_dir", None),
        "--chapters": getattr(args, "chapters", None),
        "--director-model": getattr(args, "director_model", None),
        "--narration-script": getattr(args, "narration_script", None),
    }
    refused = {
        "--export-narration-script": ("--embed-cover-only",),
        "--preview-passages": ("--export-narration-script", "--embed-cover-only", "--update-tags-only",
                               "--redo", "--redo-flagged", "--abs-library-dir"),
        "--update-tags-only": ("--export-narration-script", "--embed-cover-only", "--redo",
                               "--redo-flagged", "--force-reprocess", "--dry-run", "--abs-library-dir", "--chapters"),
        "--director-model": ("--narration-script", "--export-narration-script", "--embed-cover-only",
                             "--update-tags-only"),
    }
    for flag, others in refused.items():
        for other in others:
            if given[flag] and given[other]:
                parser.error(f"{flag} cannot be combined with {other}")
    if getattr(args, "genre", "") and not given["--director-model"]:
        parser.error("--genre is only read by the director; add --director-model or leave it out")


def _check_voice_and_engine(cfg: AudiobookConfig) -> None:
    """Stops before any model work when the narrator or the engine is missing."""
    if cfg.voice_file and not cfg.voice_palette and not os.path.isfile(cfg.voice_file):
        raise _CliError(
            f"Voice file not found: {cfg.voice_file}\n"
            "   (a path saved on another machine?) Pass --voice-file /path/to/narrator.wav"
        )
    if cfg.voice_preset and not os.path.isfile(cfg.voice_preset):
        raise _CliError(f"Voice preset not found: {cfg.voice_preset}\n   Pass --voice-preset /path/to/preset")
    _check_provider_installed(cfg.tts_provider_name)


def _run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    """Executes the parsed command line; returns the process exit status."""
    if getattr(args, "clear_voice_cache", False):
        _clear_voice_cache()
        return _EXIT_OK
    if getattr(args, "list_providers", False):
        _print_providers()
        return _EXIT_OK
    if not args.config_json and not args.book:
        parser.error("give a generation_progress.json, or --book PATH to run straight from a book file")

    dry_run = bool(getattr(args, "dry_run", False))
    export_script = getattr(args, "export_narration_script", None)
    embed_only = bool(getattr(args, "embed_cover_only", False))
    tags_only = bool(getattr(args, "update_tags_only", False))
    preview_minutes = getattr(args, "preview_passages", None)
    _reject_combinations(args, parser)
    _print_banner()

    # ── Load and merge config ──────────────────────────────────────────────────
    try:
        if args.config_json:
            meta, settings, chapters_raw, json_path = _load_config(args, fallback_output_dir=True)
        else:
            meta, settings, chapters_raw, json_path = _load_book_settings(args)
        # A preview writes nothing into the book's own folder, so its cover is resolved later.
        write_cover = not export_script and preview_minutes is None and (embed_only or not dry_run)
        cfg = _build_audiobook_config(meta, settings, write_cover=write_cover)
        # The pipeline's own checks (output format, verify mode, …): fail
        # here with the message instead of as a traceback from the run.
        validate(cfg)
    except ValueError as exc:
        raise _CliError(str(exc)) from exc

    # ── Handle --embed-cover-only and --update-tags-only ───────────────────────
    if embed_only or tags_only:
        print(f"  {_h('Book:')}     {cfg.book_title}")
        print(f"  {_h('Output:')}   {cfg.output_dir}")
        print(f"  {_h('CoverImg:')} {cfg.cover_image or '(none found)'}")
        print()
        return _retag(cfg, meta, settings, chapters_raw, tags_only)

    # ── Load chapters ─────────────────────────────────────────────────────────
    from audiobook_factory.credits import without_credits
    from audiobook_factory.pipeline import _number_chapters

    has_text = bool(chapters_raw) and all(str(c.get("text") or "").strip() for c in chapters_raw)
    chapters = without_credits(_load_chapters(
        chapters_raw, meta, cfg,
        only_nums=getattr(args, "chapters", None), enable_ocr=bool(getattr(args, "ocr", False)),
    ))
    if not chapters:
        raise _CliError(
            "No chapters to generate: the book yielded no chapter text. "
            "Check the book file (or pass --book-path)."
        )
    if not any(_chapter_has_text(ch) for ch in chapters):
        raise _CliError("None of the selected chapters contains any text to narrate.")
    if getattr(args, "chapters", None):
        # The explicit chapter list replaces the saved selection labels.
        cfg.selected_chapters = []
    # The pipeline's numbering: these are the numbers in file names and in
    # the progress file.
    numbered = _number_chapters(chapters)

    if export_script:
        from audiobook_factory.narration_book import script_rows

        path = os.path.abspath(os.path.expanduser(export_script))
        try:
            rows = script_rows(numbered, cfg.narration_script, cfg.language,
                               partial=not getattr(args, "narration_script", None),
                               continuity=cfg.emotional_continuity)
            with open(path, "x", encoding="utf-8") as fh:
                for row in rows:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        except (OSError, ValueError) as exc:
            raise _CliError(f"--export-narration-script: {exc}") from exc
        print(_ok(f"Exported {len(rows)} narration rows to {path}"))
        return _EXIT_OK

    if getattr(args, "director_model", None):
        from headless.director import use_director

        if not dry_run:
            _check_voice_and_engine(cfg)  # before what can be hours of director work
        use_director(cfg, numbered, args.director_model, args.genre, dry_run)

    if cfg.narration_script is not None:
        from audiobook_factory.narration_book import validate_book

        try:
            # Rows saved with the book may cover only some chapters; a script given now must be complete.
            validate_book(numbered, cfg.narration_script, cfg.language,
                          partial=not getattr(args, "narration_script", None))
        except ValueError as exc:
            raise _CliError(f"Invalid narration script: {exc}") from exc

    if preview_minutes is not None:
        cfg, chapters = _preview_run(cfg, meta, settings, numbered, preview_minutes, dry_run)
        numbered = _number_chapters(chapters)

    try:
        from audiobook_factory.gpu_pool import GPUDetector
    except ModuleNotFoundError as exc:
        if not dry_run or exc.name != "torch":
            raise
        devices = ["cpu"]
    else:
        devices = GPUDetector.detect_devices()
    if devices == ["cpu"]:
        print(_info("[GPU] No CUDA GPU detected — running on CPU"))
    else:
        dev_str = ", ".join(devices)
        print(_info(f"[GPU] Detected {len(devices)} GPU(s): {dev_str}"))

    dest_json = os.path.join(cfg.output_dir, _PROGRESS_FILE_NAME)
    previous = _read_chapter_entries(dest_json) if os.path.exists(dest_json) else chapters_raw
    if preview_minutes is not None:
        previous = []  # every run rebuilds the preview
    saved = {} if cfg.force_reprocess else _saved_entries(numbered, previous)

    # ── Print run summary ──────────────────────────────────────────────────────
    total = len(numbered)
    done = sum(1 for num, _ in numbered if _is_completed(saved.get(num)))
    redo = sorted({int(n) for n in (cfg.redo_chapters or [])} & {num for num, _ in numbered})

    print(f"  {_h('Book:')}     {cfg.book_title}")
    print(f"  {_h('Chapters:')} {total} requested  ({done} completed, {total - done} remaining)"
          + (f"  — redo: {', '.join(str(n) for n in redo)}" if redo else ""))
    print(f"  {_h('Engine:')}   {cfg.tts_provider_name}  ({cfg.tts_model_name})")
    print(f"  {_h('Voice:')}    {cfg.voice_palette or cfg.voice_preset or cfg.voice_file or '(built-in voice / style prompt)'}")
    print(f"  {_h('Output:')}   {cfg.output_dir}")
    print(f"  {_h('Format:')}   {cfg.output_format}" + ("  (single file)" if cfg.single_file_mode else ""))
    print(f"  {_h('CoverImg:')} {cfg.cover_image or meta.get('_cover_source') or '(none found)'}")
    print(f"  {_h('TextCache:')} {'✅ yes (fast resume)' if has_text else '⚠️  no  (extracted from the book file)'}")
    print(_h("━" * 50))
    print()

    # ── Handle --dry-run mode ──────────────────────────────────────────────────
    if dry_run:
        _print_dry_run(cfg, meta, numbered, saved, devices)
        return _EXIT_OK

    # ── Checks that need no model ─────────────────────────────────────────────
    _check_voice_and_engine(cfg)

    needs_pipeline_check = (
        cfg.narration_script is not None
        or getattr(args, "no_narration_script", False)
        or cfg.contextual_pronunciation
        or cfg.narration_dictionary
        or cfg.voice_palette
        or cfg.audio_repair or cfg.room_tone != "off" or cfg.voice_polish != "off"
        or any(entry.get("narration_key") for entry in previous)
    )
    if preview_minutes is None and not needs_pipeline_check and _all_outputs_present(cfg, numbered, saved):
        print(_ok(f"✅ Nothing to generate — all {total} requested chapter(s) are already completed."))
        print(_info("   Use --redo N or --force-reprocess to regenerate."))
        return _EXIT_OK

    os.makedirs(cfg.output_dir, exist_ok=True)
    if preview_minutes is not None:
        from audiobook_factory.preview_passages import clear_old_preview

        clear_old_preview(cfg, chapters)
    elif not cfg.force_reprocess:
        _seed_progress_file(json_path, dest_json)

    return _generate(cfg, chapters, numbered, force_local=bool(getattr(args, "local", False)))


def _is_pipeline_echo(record: logging.LogRecord) -> bool:
    """Logging filter: False for records the CLI already prints from the log queue.

    The pipeline sends every user-facing message to its log queue *and* to
    its logger (from the nested ``log`` helper of ``run_pipeline``). The CLI
    prints the queue, so letting the logger copy through shows each line
    twice.
    """
    return not (record.name == "audiobook_factory.pipeline" and record.funcName == "log")


def _configure_logging() -> None:
    """Sends library log records to stdout, unless the host already set logging up."""
    root = logging.getLogger()
    if root.handlers:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    handler.addFilter(_is_pipeline_echo)
    root.addHandler(handler)
    root.setLevel(logging.INFO)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns the process exit status (see the module docstring)."""
    _configure_logging()

    parser = _build_parser(epilog=__doc__)
    args = parser.parse_args(argv)
    try:
        return _run(args, parser)
    except _CliError as exc:
        print(_err(f"❌ {exc}"))
        return exc.exit_code
    except KeyboardInterrupt:
        print()
        print(_warn("⛔ Interrupted."))
        return _EXIT_CANCELLED


if __name__ == "__main__":
    sys.exit(main())
