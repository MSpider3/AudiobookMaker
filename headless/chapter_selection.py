"""Which chapters a run speaks, and which of them are already done."""
from __future__ import annotations

import os
import re
from typing import Any

from audiobook_factory.config import AudiobookConfig
from audiobook_factory.progress_io import read_progress_file
from audiobook_factory.text_extractor import ExtractedChapter
from headless.console import _CliError, _info, _warn


_COMPLETED_STATUSES: tuple[str, ...] = ("completed", "complete")


def _chapter_num(entry: dict, position: int) -> int:
    """Chapter number of a JSON chapter entry (its 1-based position when unusable)."""
    raw = entry.get("num")
    if isinstance(raw, bool):
        return position
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str) and raw.strip().isascii() and raw.strip().isdecimal():
        return int(raw.strip())
    return position


def _selection_title(label: Any) -> str:
    """Title inside a UI selection label such as ``"3. Chapter Three  (~500 words)"``."""
    text = re.sub(r"\s*\(~[\d,]+\s*words\)\s*$", "", str(label))
    text = re.sub(r"^\s*\d+\.\s+", "", text)
    return " ".join(text.split()).lower()


def _filter_by_selection(entries: list[dict], selected: list) -> list[dict]:
    """Keeps the chapters named by the UI's saved selection labels.

    Titles are compared exactly (after whitespace/case normalisation): a
    substring test would make "Chapter 1" also select "Chapter 10". Labels
    that match no title fall back to their leading number.
    """
    if not selected:
        return entries
    wanted = {_selection_title(label) for label in selected}
    wanted.discard("")
    by_title = [e for e in entries if " ".join(str(e.get("title", "")).split()).lower() in wanted]
    if by_title:
        return by_title
    numbers: set[int] = set()
    for label in selected:
        match = re.match(r"\s*(\d+)\b", str(label))
        if match:
            numbers.add(int(match.group(1)))
    return [e for i, e in enumerate(entries, 1) if _chapter_num(e, i) in numbers]


def _load_chapters(
    chapters_raw: list[dict],
    meta: dict,
    cfg: AudiobookConfig,
    only_nums: list[int] | None = None,
    enable_ocr: bool = False,
) -> list[ExtractedChapter]:
    """
    Return a list of ExtractedChapter objects.

    If the JSON holds chapters and every one has non-empty 'text', the list
    is built directly from it — no book parsing needed. Otherwise (text
    missing, or no chapters at all) they are extracted from the book file.

    ``only_nums`` (``--chapters``) restricts the result to those chapter
    numbers and replaces the selection saved in the settings; without it
    that saved selection is applied.
    """
    selected = [] if only_nums else list(cfg.selected_chapters or [])

    # ── Try to use cached text ────────────────────────────────────────────────
    # all() of an empty list is True: a JSON with no chapters has no cache.
    has_text = bool(chapters_raw) and all(str(c.get("text") or "").strip() for c in chapters_raw)

    if has_text:
        print(_info("  📦 Using cached chapter text from JSON (no book re-parsing needed)."))
        if enable_ocr:
            print(_warn("  --ocr has no effect: the JSON already holds chapter text, so pictures are not read."))
        entries = _filter_by_selection(chapters_raw, selected)
        if selected and not entries:
            raise _CliError(
                "The chapter selection saved in the JSON matches none of its chapters. "
                "Pass --chapters to choose chapters by number."
            )
        positions = {id(c): i for i, c in enumerate(chapters_raw, 1)}
        chapters = [
            ExtractedChapter(
                num       = _chapter_num(c, positions[id(c)]),
                title     = str(c.get("title") or ""),
                text      = str(c.get("text") or ""),
                sentences = list(c.get("sentences") or []),
                narration_cues = c.get("narration_cues") or {},
            )
            for c in entries
        ]
    else:
        # ── Fall back to extracting from book file ────────────────────────────
        book_path = cfg.book_path
        if not book_path or not os.path.isfile(book_path):
            missing = f" ('{book_path}' does not exist)" if book_path else ""
            raise _CliError(
                "No cached chapter text in the JSON and no usable book file" + missing + ".\n"
                "   Pass --book-path /path/to/book, or export the JSON from the Gradio UI with\n"
                "   '📋 Export Config JSON' (which embeds the chapter text)."
            )

        print(_info(f"  📖 Extracting chapters from book file: {book_path}"))
        from audiobook_factory.text_extractor import extract

        # Build selection titles for the extractor
        selection_titles = None
        if selected:
            selection_titles = []
            for label in selected:
                after_num = str(label).split(". ", 1)[-1]
                title = re.sub(r'\s+\(~[\d,]+\s*words\)\s*$', '', after_num).strip()
                if title:
                    selection_titles.append(title)

        try:
            chapters, _cover = extract(
                book_path,
                selections=selection_titles or None,
                log_fn=lambda message: print(" ", message),
                footnotes=cfg.footnotes, pdf_cleanup=cfg.pdf_cleanup, enable_ocr=enable_ocr,
            )
        except Exception as exc:
            raise _CliError(f"Could not extract chapters from '{book_path}': {exc}") from exc

    if only_nums:
        wanted = set(only_nums)
        available = sorted({ch.num for ch in chapters if isinstance(ch.num, int)})
        chapters = [ch for ch in chapters if ch.num in wanted]
        if not chapters:
            span = f"{available[0]}-{available[-1]}" if available else "none"
            raise _CliError(
                f"--chapters matched no chapter. Chapter numbers available: {span} "
                f"({len(available)} chapter(s))."
            )
    return chapters


def _chapter_chars(chapter: ExtractedChapter) -> int:
    """Number of characters the chapter's narration has."""
    text = chapter.text or ""
    return len(text) if text.strip() else sum(len(s or "") for s in (chapter.sentences or []))


def _read_chapter_entries(path: str) -> list[dict]:
    """Chapter entries of a progress file (empty when it cannot be read)."""
    try:
        data = read_progress_file(path)
    except (FileNotFoundError, ValueError, OSError):
        return []
    entries = data.get("chapters") if isinstance(data, dict) else None
    return [c for c in entries if isinstance(c, dict)] if isinstance(entries, list) else []


def _saved_entries(
    numbered: list[tuple[int, ExtractedChapter]],
    previous: list[dict],
) -> dict[int, dict]:
    """Maps each chapter number of this run to its saved progress entry.

    Uses the pipeline's own matching (same title, preferring the same
    number), so what is shown before the run is what the pipeline will do.
    """
    from audiobook_factory.pipeline import _reconcile_chapter_entries

    wanted = {num for num, _ in numbered}
    result: dict[int, dict] = {}
    for entry in _reconcile_chapter_entries(previous, numbered):
        num = entry.get("num")
        if num in wanted and num not in result:
            result[num] = entry
    return result


def _is_completed(entry: dict | None) -> bool:
    """True when a progress entry says its chapter is done."""
    return bool(entry) and entry.get("status") in _COMPLETED_STATUSES


def _all_outputs_present(
    cfg: AudiobookConfig,
    numbered: list[tuple[int, ExtractedChapter]],
    saved: dict[int, dict],
) -> bool:
    """True when the run would have nothing to do.

    Every chapter must be marked completed with its audio file on disk. Runs
    that regenerate, or that produce one combined file, are left to the
    pipeline to decide.
    """
    if cfg.force_reprocess or cfg.redo_chapters or cfg.redo_flagged or cfg.single_file_mode or not numbered:
        return False
    from audiobook_factory.filename_sanitizer import make_safe_filename

    for num, chapter in numbered:
        if not _is_completed(saved.get(num)):
            return False
        try:
            name = make_safe_filename(chapter.title, num, cfg.output_dir, f".{cfg.output_format}")
        except Exception:
            return False
        if not os.path.isfile(os.path.join(cfg.output_dir, name)):
            return False
    return True
