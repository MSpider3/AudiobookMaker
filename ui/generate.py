"""Event handlers of the Generate tab: generate, redo, export, cancel, download."""
from __future__ import annotations

import base64
import dataclasses
import json
import logging
import os
import re
import time
from typing import Any, Callable, Iterator

import gradio as gr  # type: ignore

from audiobook_factory import chunk_store, voice_palette
from audiobook_factory.pipeline import AudiobookConfig
from audiobook_factory.progress_io import write_progress_file
from audiobook_factory.text_extractor import extract, ExtractedChapter
from audiobook_factory.utils import is_inside as _is_inside
from ui import api_client, book_text, form, handlers, results, run_manager, sessions, shared

logger = logging.getLogger(__name__)

# ── Export Config JSON ────────────────────────────────────────────────────────

_ONE_SHOT_SETTINGS: tuple[str, ...] = ("force_reprocess", "redo_chapters", "redo_flagged", "redo_chunks", "redo_takes", "preview_mode")
_RESUME_FIELDS: tuple[str, ...] = (
    "status", "completed_chunks", "retry_count", "last_error", "duration", "flagged_chunks", "chunk_edits",
    "narration_key",
)


def _narration_tasks(chapters: list[ExtractedChapter]) -> list[tuple[int, ExtractedChapter]]:
    from audiobook_factory.credits import without_credits
    from audiobook_factory.pipeline import _number_chapters

    return _number_chapters(without_credits(chapters))


def on_export_narration_script(
    file_obj: Any, scan_res: Any, page_ranges_str: Any, epub_ocr: Any,
    chapters_cache: Any, all_choices: Any, *cfg_vals: Any,
) -> tuple[Any, Any, Any]:
    """Export JSONL for the same source selection and settings used to generate."""
    from audiobook_factory.narration_book import script_rows

    ui = form._ui_values(cfg_vals)
    path = shared._file_path(file_obj)
    if not path:
        return "Upload a book file first.", gr.update(value=None), gr.update()
    selection, page_ranges, problem = book_text._selection_inputs(
        scan_res, page_ranges_str, all_choices, ui.get("selected_chapters"),
    )
    if problem:
        return problem, gr.update(value=None), gr.update()
    language = str(ui.get("language") or "").strip() or AudiobookConfig().language
    try:
        chapters, cache, _reused = book_text._extract_chapters(
            path, selection, page_ranges, epub_ocr, chapters_cache, language=language,
            footnotes=shared._one_of(ui.get("footnotes"), shared._FOOTNOTE_MODES, "skip"),
            pdf_cleanup=ui.get("pdf_cleanup") is not False,
        )
    except Exception as exc:
        message = book_text._extraction_message(exc).replace(path, os.path.basename(path))
        return message, gr.update(value=None), gr.update()
    tasks = _narration_tasks(chapters)
    try:
        rows = script_rows(tasks, form._reviewed_script(ui), language, partial=not shared._file_path(ui.get("narration_file")),
                           continuity=bool(ui.get("emotional_continuity")))
        if not rows:
            raise ValueError("No spoken paragraphs in the selected chapters.")
        download = shared._temp_file("narration.jsonl")
        with open(download, "x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    except ValueError as exc:
        return str(exc), gr.update(value=None), gr.update()
    except OSError:
        return "Could not save the narration JSONL file.", gr.update(value=None), gr.update()
    return f"Exported {len(rows)} narration rows.", download, cache or gr.update()


def _merge_chapter_entries(previous: list[dict[str, Any]], chapters: list[ExtractedChapter]) -> list[dict[str, Any]]:
    """Chapter list for an exported config.

    Each extracted chapter keeps the resume fields of an existing entry with
    the same title (preferring the one with the same number), and entries
    for chapters outside the current selection are kept as they are.
    """
    by_title: dict[str, list[dict[str, Any]]] = {}
    for entry in previous:
        by_title.setdefault(book_text._norm_title(entry.get("title")), []).append(entry)
    nums = run_manager._chapter_numbers(chapters)
    used: set[int] = set()
    merged: list[dict[str, Any]] = []
    for num, chapter in zip(nums, chapters):
        candidates = [e for e in by_title.get(book_text._norm_title(chapter.title), []) if id(e) not in used]
        match = next((e for e in candidates if str(e.get("num")) == str(num)), candidates[0] if candidates else None)
        entry: dict[str, Any] = {
            "num": num, "title": chapter.title, "status": "pending", "completed_chunks": [],
            "text": chapter.text, "sentences": chapter.sentences,
        }
        if chapter.narration_cues:
            entry["narration_cues"] = chapter.narration_cues
        if match is not None:
            used.add(id(match))
            for key in _RESUME_FIELDS:
                if key in match:
                    entry[key] = match[key]
        merged.append(entry)
    taken = {str(num) for num in nums}
    for entry in previous:
        if id(entry) not in used and str(entry.get("num")) not in taken:
            merged.append(entry)
            taken.add(str(entry.get("num")))
    merged.sort(key=lambda e: int(e["num"]) if chunk_store.is_index(e.get("num", "")) else 10**9)
    return merged


def on_export_config(
    request: gr.Request,
    file_obj: Any, scan_res: Any, page_ranges_str: Any, epub_ocr: Any,
    chapters_cache: Any, all_choices: Any, client_token: Any,
    *cfg_vals: Any,
) -> tuple[Any, Any, Any, Any]:
    """Writes a self-contained ``generation_progress.json`` without generating.

    The file holds every ``AudiobookConfig`` field and the chapter text, so
    ``python cli.py <file>`` can run it without the UI.
    """
    def fail(message: str) -> tuple[Any, Any, Any, Any]:
        return message, gr.update(visible=False), gr.update(open=True), gr.update()

    try:
        ui = form._ui_values(cfg_vals)
        session_id = sessions._get_session_id(request, client_token)
        path = shared._file_path(file_obj)
        book_out = shared._book_output_dir(ui.get("book_title"))
        prog_path = os.path.join(book_out, shared._PROGRESS_FILE_NAME)

        if not sessions._owns_progress(prog_path, session_id):
            return fail("⚠️ Access denied: Progress file for this book title is owned by another session.")
        if run_manager._active_run_for(book_out) is not None:
            return fail("⚠️ This book is being generated. Export the config after the run finishes.")

        selected = list(ui.get("selected_chapters") or [])
        selection, page_ranges, problem = book_text._selection_inputs(scan_res, page_ranges_str, all_choices, selected)
        if problem:
            return fail(problem)

        cache_update: Any = gr.update()
        chapters: list[ExtractedChapter] | None = None
        if path and os.path.exists(path):
            try:
                chapters, cache, _reused = book_text._extract_chapters(
                    path, selection, page_ranges, epub_ocr, chapters_cache, language=ui.get("language"),
                    # The exported text is what the CLI reads, so it must follow these settings.
                    footnotes=shared._one_of(ui.get("footnotes"), shared._FOOTNOTE_MODES, "skip"),
                    pdf_cleanup=ui.get("pdf_cleanup") is not False,
                )
            except Exception as exc:
                return fail(book_text._extraction_message(exc))
            if cache is not None:
                cache_update = cache
        else:
            chapters = results._load_cached_chapters_if_available(prog_path, selected or None, session_id=session_id)
            if not chapters:
                return fail("⚠️ Please upload a book file first.")
        if not chapters:
            return fail("⚠️ No chapters extracted from the book.")

        cfg = form._with_book_span(form._build_config(ui, book_path=path, output_dir=book_out), scan_res, page_ranges)
        from audiobook_factory.narration_book import retain_rows, validate_book

        if cfg.narration_script is not None:
            # Rows restored from a saved book may cover only some chapters.
            validate_book(_narration_tasks(chapters), cfg.narration_script, cfg.language,
                          partial=not shared._file_path(ui.get("narration_file")))
        if cfg.voice_palette:
            voice_palette.check(cfg)  # before the stored recordings are replaced
        os.makedirs(book_out, exist_ok=True)
        settings = dataclasses.asdict(cfg)
        # One-off instructions are not part of a saved config: a file that
        # carried "force re-process" would wipe the book on every CLI run.
        default = AudiobookConfig()
        for one_shot in _ONE_SHOT_SETTINGS:
            settings[one_shot] = getattr(default, one_shot)
        if cfg.voice_palette:  # the uploaded folder is removed when the UI stops
            settings["voice_palette"] = voice_palette.stash(
                dataclasses.replace(cfg, output_dir=book_out), logger.warning).voice_palette

        # The cover is embedded once, at the top level.
        cover_bytes: bytes | None = None
        if cfg.cover_image and os.path.isfile(cfg.cover_image):
            try:
                with open(cfg.cover_image, "rb") as fh:
                    cover_bytes = fh.read()
            except OSError:
                cover_bytes = None
        if not cover_bytes:
            cover_bytes = getattr(scan_res, "cover_data", None)
        cover_b64 = ""
        if cover_bytes:
            local_cover = os.path.join(book_out, "cover" + handlers._cover_extension(cover_bytes))
            try:
                with open(local_cover, "wb") as fh:
                    fh.write(cover_bytes)
                settings["cover_image"] = local_cover
            except OSError as exc:
                logger.debug("Could not save the cover: %s", exc)
            cover_b64 = base64.b64encode(cover_bytes).decode("ascii")

        existing = results._read_progress(prog_path)
        settings["narration_script"] = retain_rows(
            (existing.get("settings") or {}).get("narration_script"), settings["narration_script"],
            {num for num, _ in _narration_tasks(chapters)},
        )
        data = dict(existing)
        data.pop("generation_summary", None)
        data["book_title"] = cfg.book_title
        data["book_path"] = path
        data["voice_file"] = cfg.voice_file
        data["cover_image_b64"] = cover_b64 or existing.get("cover_image_b64", "")
        data["settings"] = settings
        data["ui"] = {"epub_ocr": bool(epub_ocr), "page_ranges": str(page_ranges_str or "")}
        data["chapters"] = _merge_chapter_entries(results._chapter_entries(existing), chapters)
        write_progress_file(prog_path, data)
        sessions._register_progress_owner(prog_path, session_id)

        return (
            f"✅ **Config exported!** {len(chapters)} chapter(s) with text, "
            f"{len(data['chapters'])} in the file.\n\n"
            f"Saved to `{os.path.relpath(prog_path, shared._ROOT)}`.\n\n"
            f"To generate without the UI, run:\n"
            f"```\npython cli.py \"{prog_path}\"\n```",
            gr.update(value=prog_path, visible=True),
            gr.update(open=True),
            cache_update,
        )
    except Exception as exc:
        logger.exception("Config export failed")
        return fail(f"❌ **Config export failed:** {exc}")


# ── Result panel, player, redo list ───────────────────────────────────────────

def _book_updates(output_dir: str, run: run_manager._Run | None = None) -> dict[str, Any]:
    """Result panel, player and redo list from the book's progress file."""
    prog_path = os.path.join(output_dir, shared._PROGRESS_FILE_NAME)
    data = results._read_progress(prog_path)
    out_files = [p for p in (run.out_files if run else []) if isinstance(p, str) and os.path.exists(p)]
    if run is not None:
        entries = results._chapter_entries(data, run.chapter_nums)
        markdown = results._result_markdown(entries, cancelled=run.cancelled, error=run.error, out_files=out_files)
    else:
        entries = results._chapter_entries(data)
        markdown = results._result_markdown(entries, finished_run=False) if entries else ""
    rows = results._result_rows(entries)
    player = results._player_choices(output_dir, data, out_files)
    return {
        "result_md": markdown,
        "result_table": gr.update(value=rows, visible=bool(rows)),
        "player_dd": gr.update(choices=player, value=player[0][1] if player else None, visible=bool(player)),
        "redo_select": gr.update(choices=results._redo_choices(data), value=[]),
    }


def on_title_commit(request: gr.Request, book_title: Any, client_token: Any) -> tuple[Any, ...]:
    """The book title was confirmed: show what already exists for that book.

    Runs when the title box loses focus or Enter is pressed, not on every
    keystroke (each call reads and parses the whole progress file).
    """
    title = str(book_title or "").strip()
    session_id = sessions._get_session_id(request, client_token)
    output_dir = shared._book_output_dir(title)
    prog_path = os.path.join(output_dir, shared._PROGRESS_FILE_NAME)
    if not title or not os.path.exists(prog_path) or not sessions._owns_progress(prog_path, session_id):
        return handlers._slots(handlers._TITLE_SLOTS, {
            "existing_progress": "",
            "result_md": "",
            "result_table": gr.update(value=[], visible=False),
            "player_dd": gr.update(choices=[], value=None, visible=False),
            "redo_select": gr.update(choices=[], value=[]),
        })
    updates = _book_updates(output_dir)
    updates["existing_progress"] = results.check_existing_progress(title, client_token, request)
    return handlers._slots(handlers._TITLE_SLOTS, updates)


def on_player_select(path: Any) -> Any:
    """Loads the chosen chapter file into the in-page player."""
    path = shared._file_path(path)
    if not path or not os.path.isfile(path) or not _is_inside(path, shared._OUTPUT_DIR):
        return gr.update(value=None)
    return gr.update(value=path)


# ── Generate / Redo / Re-attach / Cancel ──────────────────────────────────────

def _stream_run(run: run_manager._Run, first: dict[str, Any] | None = None) -> Iterator[tuple[Any, ...]]:
    """Yields UI updates for *run* until it ends, then its result.

    Yields only when something changed (new log lines, progress) or once a
    second for the clock; the log box receives a bounded tail, not the whole
    growing log.
    """
    eta = run_manager._EtaEstimator()
    pending = dict(first or {})
    last_lines, last_fraction, last_emit = -1, -1.0, 0.0
    while True:
        done = run.done
        line_count, fraction = run.snapshot()
        now = time.monotonic()
        eta.update(fraction, now)
        log_changed = line_count != last_lines
        if pending or log_changed or fraction != last_fraction or now - last_emit >= shared._STREAM_HEARTBEAT_SEC:
            total = len(run.chapters)
            updates: dict[str, Any] = {
                "progress": results._progress_html(
                    fraction, elapsed=run.elapsed,
                    remaining=None if done else eta.remaining(now),
                    chapter=int(fraction * total) + 1, total_chapters=total,
                    note="cancelling…" if run.cancel.is_cancelled and not done else "",
                ),
                "run_key": run.key,
            }
            if log_changed:
                updates["log"] = run.tail()
            updates.update(pending)
            pending = {}
            yield handlers._gen_out(**updates)
            last_lines, last_fraction, last_emit = line_count, fraction, now
        if done:
            break
        time.sleep(shared._STREAM_POLL_SEC)
    yield handlers._gen_out(**_final_updates(run))


def _final_updates(run: run_manager._Run) -> dict[str, Any]:
    """Everything the Generate tab shows once a run has ended."""
    output_dir = run.output_dir
    out_files = [p for p in run.out_files if isinstance(p, str) and os.path.exists(p)]
    if out_files and not os.path.exists(os.path.join(output_dir, shared._PROGRESS_FILE_NAME)):
        # The backend may keep its output under another base directory.
        output_dir = os.path.dirname(out_files[0])
    updates = _book_updates(output_dir, run)
    headline = updates["result_md"].split("\n", 1)[0].lstrip("# ").strip()

    downloads = list(out_files)
    for name in (shared._PROGRESS_FILE_NAME, shared._LOG_FILE_NAME):
        candidate = os.path.join(output_dir, name)
        if os.path.exists(candidate):
            downloads.append(candidate)
    log_path = os.path.join(run.output_dir, shared._LOG_FILE_NAME)
    succeeded = headline.startswith("✅")
    # The pipeline reports 100 % when it stops for any reason; for a run that
    # did not succeed, show the share of chapters that really finished.
    entries = results._chapter_entries(results._read_progress(os.path.join(output_dir, shared._PROGRESS_FILE_NAME)), run.chapter_nums)
    fraction = sum(1 for e in entries if results._is_completed(e)) / len(entries) if entries else 0.0
    updates.update({
        "run_status": f"**{headline}**",
        "log": run.tail() + f"\n\n{headline}",
        "progress": results._progress_html(
            1.0 if succeeded else fraction, elapsed=run.elapsed,
            note="done" if succeeded else "cancelled" if run.cancelled else "stopped",
        ),
        "download_col": gr.update(visible=bool(downloads)),
        "download_files": downloads,
        "run_key": None,
        "log_file": gr.update(value=log_path, visible=True) if os.path.exists(log_path) else gr.update(),
    })
    if run.extraction_key is not None and run.chapters:
        updates["chapters_cache"] = {"key": run.extraction_key, "chapters": run.chapters}
    return updates


@dataclasses.dataclass
class _Prepared:
    """What a run needs before it starts, or why it cannot (see ``_prepare_run``)."""

    problem: str = ""                                  # status line; nothing starts
    show: tuple[run_manager._Run, str] | None = None               # a run to stream instead, with its note
    cfg: AudiobookConfig | None = None
    load_chapters: Callable[[run_manager._Run], list[ExtractedChapter]] | None = None
    first: dict[str, Any] = dataclasses.field(default_factory=dict)  # one-off UI updates
    redo_nums: list[int] | None = None


def _prepare_run(
    session_id: str,
    redo_nums: list[int] | None,
    file_obj: Any, scan_res: Any, page_ranges_str: Any, epub_ocr: Any,
    progress_file_obj: Any, chapters_cache: Any, all_choices: Any,
    cfg_vals: tuple[Any, ...],
    *,
    redo_flagged: bool = False,
) -> _Prepared:
    """Validates the request and builds the config and the chapter loader.

    Shared by the Generate button and the book queue. Starts nothing.
    """
    ui = form._ui_values(cfg_vals)
    book_path = shared._file_path(file_obj)
    book_out = shared._book_output_dir(ui.get("book_title"))
    prog_path = os.path.join(book_out, shared._PROGRESS_FILE_NAME)
    is_redo = redo_nums is not None

    # Validation messages go to the status line only. They used to be sent
    # as "hide" updates into the progress bar, which then stayed hidden.
    if not sessions._owns_progress(prog_path, session_id):
        return _Prepared(problem="⚠️ Access denied: Progress file for this book title is owned by another session.")

    running = run_manager._active_run_for(book_out)
    if running is not None:
        # Same book, already running (page reloaded, second click, second
        # tab): show that run instead of starting a duplicate.
        return _Prepared(show=(running, f"🔗 **{running.book_title}** is already being generated — showing its progress."))

    if is_redo:
        redo_nums = sorted({int(n) for n in (redo_nums or []) if re.fullmatch(r"-?[0-9]+", str(n).strip())})
        if not redo_nums:
            return _Prepared(problem="⚠️ Choose at least one completed chapter to redo.")
    selected = list(ui.get("selected_chapters") or [])
    selection, page_ranges, problem = book_text._selection_inputs(scan_res, page_ranges_str, all_choices, selected)
    if problem and not is_redo:
        return _Prepared(problem=problem)

    try:
        cfg = form._with_book_span(form._build_config(
            ui, book_path=book_path, output_dir=book_out,
            redo_chapters=redo_nums if is_redo else None, redo_flagged=redo_flagged,
        ), scan_res, page_ranges)
    except ValueError as exc:   # a value outside the controls' range (e.g. via the Gradio API)
        return _Prepared(problem=f"⚠️ {exc}")
    problem = form._voice_problem(cfg)
    if problem:
        return _Prepared(problem=problem)

    backend = api_client.is_api_healthy()
    if backend:
        task_id = run_manager._find_backend_task(cfg.book_title)
        if task_id:
            run = run_manager._attach_backend_task(cfg, session_id, task_id)
            return _Prepared(show=(run, f"🔗 The backend is already generating **{cfg.book_title}** — showing its progress."))
    else:
        busy = run_manager._active_local_run()
        if busy is not None:
            return _Prepared(problem=(
                f"⚠️ **{busy.book_title}** is being generated. Wait for it to finish or cancel it first."
            ))

    # ── Progress file brought by the user ────────────────────────────────────
    upload_path = shared._file_path(progress_file_obj)
    first: dict[str, Any] = {}
    os.makedirs(book_out, exist_ok=True)
    if upload_path:
        try:
            outcome = results._apply_uploaded_progress(upload_path, prog_path)
            logger.info("Uploaded progress file %s into %s", outcome, prog_path)
        except Exception as exc:
            logger.warning("Could not use the uploaded progress file: %s", exc)
        # Used once: a second Generate click must not apply the stale upload again.
        first["progress_upload"] = gr.update(value=None)

    # Bind reviewed rows to the source the user supplied instead of older progress text.
    review_source = bool(book_path and cfg.narration_script is not None)
    use_saved_text = is_redo and not cfg.single_file_mode
    if not book_path:
        if use_saved_text:
            has_text = bool(results._chapters_from_progress(prog_path, redo_nums or []))
        else:
            has_text = bool(results._load_cached_chapters_if_available(prog_path, selected or None, session_id=session_id))
        if not has_text:
            return _Prepared(problem="⚠️ Please upload a book file first.", first=first)
    sessions._register_progress_owner(prog_path, session_id)

    language = cfg.language
    extraction_key = (
        book_text._extraction_key(book_path, selection, page_ranges, epub_ocr, language, cfg.footnotes, cfg.pdf_cleanup)
        if book_path else None
    )

    def load_chapters(run: run_manager._Run) -> list[ExtractedChapter]:
        log = run.add_log
        try:
            if use_saved_text:
                chapters = [] if review_source else results._chapters_from_progress(prog_path, redo_nums or [])
                if chapters:
                    log("📦 Using the chapter text saved with the book.")
                    return chapters
                if not book_path:
                    return []
                tag = book_text._language_tag(language)
                if page_ranges:
                    chapters, _ = extract(book_path, enable_ocr=bool(epub_ocr), page_ranges=page_ranges,
                                          log_fn=log, language=tag, footnotes=cfg.footnotes,
                                          pdf_cleanup=cfg.pdf_cleanup)
                    wanted = set(redo_nums or [])
                    return [c for n, c in zip(run_manager._chapter_numbers(chapters), chapters) if n in wanted]
                chapters, _ = extract(book_path, selections=list(redo_nums or []), enable_ocr=bool(epub_ocr),
                                      log_fn=log, language=tag, footnotes=cfg.footnotes,
                                      pdf_cleanup=cfg.pdf_cleanup)
                return list(chapters or [])
            if not cfg.force_reprocess:
                if book_path and isinstance(chapters_cache, dict) and chapters_cache.get("key") == extraction_key \
                        and chapters_cache.get("chapters"):
                    log("📦 Reusing the chapters already extracted in this session.")
                    return chapters_cache["chapters"]
                if not page_ranges and not review_source:
                    cached = results._load_cached_chapters_if_available(prog_path, selected or None, log, session_id=session_id)
                    if cached:
                        return cached
            if not book_path:
                return []
            chapters, _cache, _reused = book_text._extract_chapters(
                book_path, selection, page_ranges, epub_ocr, None, log, language=language,
                footnotes=cfg.footnotes, pdf_cleanup=cfg.pdf_cleanup,
            )
            run.extraction_key = extraction_key
            return chapters
        except Exception as exc:
            raise shared._UiError(book_text._extraction_message(exc).lstrip("❌ ")) from exc

    def load_reviewed(run: run_manager._Run) -> list[ExtractedChapter]:
        """An uploaded script must cover every chapter; only saved rows may cover some of them."""
        from audiobook_factory.narration_book import validate_book

        chapters = load_chapters(run)
        if chapters:
            try:
                validate_book(_narration_tasks(chapters), cfg.narration_script, cfg.language)
            except ValueError as exc:
                raise shared._UiError(f"Invalid narration script: {exc}") from exc
        return chapters

    uploaded = cfg.narration_script is not None and shared._file_path(ui.get("narration_file"))
    return _Prepared(cfg=cfg, load_chapters=load_reviewed if uploaded else load_chapters, first=first, redo_nums=redo_nums)


def _generate(
    request: Any,
    redo_nums: list[int] | None,
    file_obj: Any, scan_res: Any, page_ranges_str: Any, epub_ocr: Any,
    progress_file_obj: Any, chapters_cache: Any, all_choices: Any, client_token: Any,
    cfg_vals: tuple[Any, ...],
    *,
    redo_flagged: bool = False,
) -> Iterator[tuple[Any, ...]]:
    """Validates the request, starts (or re-joins) the run and streams it."""
    session_id = sessions._get_session_id(request, client_token)
    prep = _prepare_run(
        session_id, redo_nums, file_obj, scan_res, page_ranges_str, epub_ocr,
        progress_file_obj, chapters_cache, all_choices, cfg_vals, redo_flagged=redo_flagged,
    )
    if prep.problem:
        yield handlers._gen_out(run_status=prep.problem, **prep.first)
        return
    if prep.show is not None:
        yield from _stream_run(prep.show[0], first={"run_status": prep.show[1]})
        return
    cfg, first = prep.cfg, prep.first
    is_redo = redo_nums is not None
    redo_nums = prep.redo_nums

    run = run_manager._start_run(cfg, session_id, prep.load_chapters)
    first["run_status"] = (
        f"🔁 Redoing chapter(s) {', '.join(str(n) for n in redo_nums or [])} of **{cfg.book_title}**…"
        if is_redo else f"🩹 Redoing the flagged chunks of **{cfg.book_title}**…"
        if redo_flagged else f"🎧 Generating **{cfg.book_title}**…"
    )
    first["result_md"] = ""
    first["result_table"] = gr.update(visible=False)
    yield from _stream_run(run, first=first)


def on_generate(
    request: gr.Request,
    file_obj: Any, scan_res: Any, page_ranges_str: Any, epub_ocr: Any,
    progress_file_obj: Any, chapters_cache: Any, all_choices: Any, client_token: Any,
    *cfg_vals: Any,
) -> Iterator[tuple[Any, ...]]:
    """Generates the audiobook for the current settings and streams progress."""
    yield from _generate(
        request, None, file_obj, scan_res, page_ranges_str, epub_ocr,
        progress_file_obj, chapters_cache, all_choices, client_token, cfg_vals,
    )


def on_redo(
    request: gr.Request,
    redo_nums: Any,
    file_obj: Any, scan_res: Any, page_ranges_str: Any, epub_ocr: Any,
    progress_file_obj: Any, chapters_cache: Any, all_choices: Any, client_token: Any,
    *cfg_vals: Any,
) -> Iterator[tuple[Any, ...]]:
    """Regenerates only the chosen, already completed chapters."""
    yield from _generate(
        request, list(redo_nums or []), file_obj, scan_res, page_ranges_str, epub_ocr,
        progress_file_obj, chapters_cache, all_choices, client_token, cfg_vals,
    )


def on_redo_flagged(
    request: gr.Request,
    file_obj: Any, scan_res: Any, page_ranges_str: Any, epub_ocr: Any,
    progress_file_obj: Any, chapters_cache: Any, all_choices: Any, client_token: Any,
    *cfg_vals: Any,
) -> Iterator[tuple[Any, ...]]:
    """Re-synthesizes only the chunks that failed verification, then rebuilds their chapters."""
    yield from _generate(
        request, None, file_obj, scan_res, page_ranges_str, epub_ocr,
        progress_file_obj, chapters_cache, all_choices, client_token, cfg_vals, redo_flagged=True,
    )


def on_page_load(client_token: Any) -> Any:
    """Gives a first-time browser its session token; a known browser keeps its own."""
    token = sessions.ensure_client_token(client_token)
    return gr.update() if token == client_token else token


def on_reattach(request: gr.Request, client_token: Any) -> Iterator[tuple[Any, ...]]:
    """Page (re)loaded: if a run is still going, show it again.

    The run lives on the server; only the page that was showing it is gone.
    """
    runs = run_manager._visible_runs(sessions._get_session_id(request, client_token))
    if not runs:
        yield (*handlers._gen_out(), gr.update(), gr.update())
        return
    run = runs[-1]
    note = f"🔗 Re-attached to the running generation of **{run.book_title}**. Cancel works as usual."
    extra: tuple[Any, Any] = (
        run.book_title,
        f"⏳ **{run.book_title}** is being generated — live progress and Cancel are on the Generate tab.",
    )
    for out in _stream_run(run, first={"run_status": note}):
        yield (*out, *extra)
        extra = (gr.update(), gr.update())
    yield (*handlers._gen_out(), gr.update(), "")


def on_cancel(request: gr.Request, run_key: Any, book_title: Any, client_token: Any) -> str:
    """Stops the run this page is showing (or this book's, or this session's)."""
    session_id = sessions._get_session_id(request, client_token)
    visible = run_manager._visible_runs(session_id)
    targets = [r for r in visible if r.key == run_key]
    if not targets and str(book_title or "").strip():
        key = run_manager._run_key(shared._book_output_dir(book_title))
        targets = [r for r in visible if r.key == key]
    if not targets:
        targets = visible
    if not targets:
        return "ℹ️ Nothing is being generated."
    for run in targets:
        run.request_cancel()
    names = ", ".join(f"**{r.book_title}**" for r in targets)
    return f"⛔ Cancellation requested for {names}. The current chunk finishes first."


def on_zip(files: Any) -> Any:
    """Packs the listed output files into one ZIP for download."""
    paths = [shared._file_path(f) for f in (files if isinstance(files, list) else [files] if files else [])]
    paths = [p for p in paths if p]
    if not paths:
        return gr.update(visible=False)
    return gr.update(value=shared._make_zip(paths), visible=True)
