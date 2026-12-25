"""Chapter lists, page ranges and text extraction for the uploaded book."""
from __future__ import annotations

import logging
import os
import re
from typing import Any, Callable


from audiobook_factory.estimate import estimate_audio_seconds, format_estimate
from audiobook_factory.text_extractor import extract, ExtractedChapter, ExtractionError
from ui import shared

logger = logging.getLogger(__name__)


def _chapter_value(num: Any, title: str, word_count: int) -> str:
    """Selection label stored in the config: ``"3. Title  (~1,234 words)"``."""
    return f"{num}. {title}  (~{int(word_count or 0):,} words)"


def _strip_label(label: str) -> str:
    """Removes the display-only parts of a chapter label, leaving the title."""
    text = str(label or "")
    if text.endswith(shared._MATTER_SUFFIX):
        text = text[: -len(shared._MATTER_SUFFIX)]
    text = shared._WORDS_SUFFIX_RE.sub("", text)
    return shared._LABEL_NUM_RE.sub("", text, count=1).strip()


def _label_num(label: str) -> int | None:
    """Chapter number at the start of a selection label, if it has one."""
    match = shared._LABEL_NUM_RE.match(str(label or ""))
    return int(match.group(1)) if match else None


def _parse_chapter_titles(labels: list[str] | None) -> list[str] | None:
    """Convert checkbox labels into plain titles."""
    if not labels:
        return None
    out = [title for title in (_strip_label(lbl) for lbl in labels) if title]
    return out or None


def _norm_title(title: Any) -> str:
    return " ".join(str(title or "").split()).lower()


def _selection_from_labels(labels: list[str] | None) -> list[int] | list[str] | None:
    """What to pass to ``extract(selections=…)`` for the ticked chapters.

    Chapter numbers when every label carries one (they are unique, titles
    are not), otherwise titles.
    """
    if not labels:
        return None
    nums = [_label_num(lbl) for lbl in labels]
    if all(n is not None for n in nums):
        return [int(n) for n in nums]  # type: ignore[arg-type]
    return _parse_chapter_titles(labels)


def _parse_page_ranges(text: str | None) -> list[tuple[int, int]] | None:
    """Parses ``"1-50, 51-120"`` into page ranges (None when there are none)."""
    ranges: list[tuple[int, int]] = []
    for part in str(text or "").split(","):
        match = re.fullmatch(r"\s*(\d+)\s*[-–]\s*(\d+)\s*", part)
        if match:
            start, end = int(match.group(1)), int(match.group(2))
            if start >= 1 and end >= start:
                ranges.append((start, end))
    return ranges or None


def _is_matter(chapter: Any) -> bool:
    """True for a scanned chapter flagged as probable front/back matter."""
    return bool(getattr(chapter, "probably_matter", False))


def _chapter_choices(chapters: list[Any]) -> tuple[list[tuple[str, str]], list[str]]:
    """Checkbox choices for scanned chapters.

    Returns
    -------
    tuple[list[tuple[str, str]], list[str]]
        ``(display, value)`` pairs in reading order, and the values ticked by
        default (everything except probable front/back matter).
    """
    choices: list[tuple[str, str]] = []
    default: list[str] = []
    for chapter in chapters:
        value = _chapter_value(
            getattr(chapter, "num", len(choices) + 1),
            getattr(chapter, "title", ""),
            getattr(chapter, "word_count", 0),
        )
        if _is_matter(chapter):
            choices.append((value + shared._MATTER_SUFFIX, value))
        else:
            choices.append((value, value))
            default.append(value)
    return choices, default


def _match_saved_selection(values: list[str], saved: list[str] | None) -> list[str]:
    """The checklist values that a saved selection (older labels) refers to."""
    if not saved:
        return []
    saved_set = set(saved)
    saved_titles = {_norm_title(_strip_label(s)) for s in saved}
    saved_nums = {_label_num(s) for s in saved} - {None}
    by_exact = [v for v in values if v in saved_set]
    if len(by_exact) == len(saved_set):
        return by_exact
    by_title = [v for v in values if _norm_title(_strip_label(v)) in saved_titles]
    if by_title:
        return by_title
    return [v for v in values if _label_num(v) in saved_nums]


# ── Book tab ──────────────────────────────────────────────────────────────────

def _supports_page_ranges(scan_res: Any) -> bool:
    """True for formats where ``extract(page_ranges=…)`` is honoured (PDF)."""
    return bool(getattr(scan_res, "supports_page_ranges", False))


def _language_tag(language: Any) -> str | None:
    """Language tag ("en", "fr") for the extractor's OCR, from a language name."""
    name = str(language or "").strip()
    if not name or name.lower() == "auto":
        return None
    try:
        from audiobook_factory import chunk_verifier
        codes = getattr(chunk_verifier, "_WHISPER_LANGUAGE_CODES", {})
    except Exception:
        codes = {}
    return codes.get(name.lower(), name)


def _extraction_message(exc: Exception) -> str:
    """User-facing text for a failed extraction."""
    if isinstance(exc, ExtractionError):
        return f"❌ {exc}"
    return f"❌ Could not read the book: {exc}"


def _extraction_key(
    path: str, selection: Any, page_ranges: Any, ocr: Any, language: Any = None,
    footnotes: str = "skip", pdf_cleanup: bool = True,
) -> tuple[Any, ...] | None:
    """Identifies an extraction: same key, same chapters."""
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return (
        os.path.realpath(path), stat.st_mtime_ns, stat.st_size,
        tuple(selection or ()), tuple(page_ranges or ()), bool(ocr),
        # The language only steers OCR.
        _language_tag(language) if ocr else None,
        footnotes, bool(pdf_cleanup),
    )


def _extract_chapters(
    path: str,
    selection: Any,
    page_ranges: Any,
    ocr: Any,
    cache: Any,
    log_fn: Callable[[str], None] | None = None,
    language: Any = None,
    footnotes: str = "skip",
    pdf_cleanup: bool = True,
) -> tuple[list[ExtractedChapter], dict[str, Any] | None, bool]:
    """Extracts the selected chapters, reusing this session's last extraction.

    Preview, Generate and Export each used to parse the whole book again.

    Returns
    -------
    tuple
        ``(chapters, cache entry, reused)``.
    """
    key = _extraction_key(path, selection, page_ranges, ocr, language, footnotes, pdf_cleanup)
    if key is not None and isinstance(cache, dict) and cache.get("key") == key and cache.get("chapters"):
        if log_fn:
            log_fn("📦 Reusing the chapters already extracted in this session.")
        return cache["chapters"], cache, True
    chapters, _cover = extract(
        path, selections=selection, enable_ocr=bool(ocr),
        page_ranges=page_ranges, log_fn=log_fn or (lambda _msg: None),
        language=_language_tag(language), footnotes=footnotes, pdf_cleanup=pdf_cleanup,
    )
    chapters = list(chapters or [])
    return chapters, ({"key": key, "chapters": chapters} if key is not None and chapters else None), False


def _selection_inputs(
    scan_res: Any, page_ranges_str: Any, all_choices: Any, selected: Any,
) -> tuple[Any, Any, str | None]:
    """Resolves what to extract from the Book tab.

    Returns
    -------
    tuple
        ``(selection, page_ranges, problem)``; *problem* is a message when
        nothing is selected.
    """
    page_ranges = _parse_page_ranges(page_ranges_str) if _supports_page_ranges(scan_res) else None
    has_checklist = bool((all_choices or {}).get("values"))
    selected = list(selected or [])
    if page_ranges:
        return None, page_ranges, None
    if has_checklist and not selected:
        # An empty selection used to mean "the whole book".
        return None, None, "⚠️ Select at least one chapter on the Book tab."
    return (_selection_from_labels(selected) if has_checklist else None), None, None


def _estimate_note(chapters: list[ExtractedChapter], provider: Any, gpu_count: Any, speed: Any) -> str:
    """`` Estimated run time: …`` for the preview line; empty without an engine."""
    if not provider:
        return ""
    try:
        from audiobook_factory.gpu_pool import GPUDetector
        found = [d for d in GPUDetector.detect_devices() if d != "cpu"]
        wanted = int(gpu_count or 0)
        used = min(wanted, len(found)) if wanted else len(found)
        audio = sum(estimate_audio_seconds(c.text or "", float(speed or 1.0)) for c in chapters)
        return f" Estimated run time: {format_estimate(audio, str(provider), used)} (rough; Kaggle T4 speeds)."
    except Exception as exc:
        logger.debug("No run-time estimate: %s", exc)
        return ""
