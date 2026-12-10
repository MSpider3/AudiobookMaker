"""
credits.py
==========
Optional spoken opening and closing credits.

The credits are two extra chapters ("Opening Credits" numbered 0, "Closing
Credits" numbered one past the last chapter). They go through exactly the
same TTS, mastering, encoding and combine path as every other chapter, so
they are spoken in the book's voice and get correct chapter markers.
"""

from __future__ import annotations

import logging

from audiobook_factory.text_extractor import ExtractedChapter

logger = logging.getLogger(__name__)

OPENING_TITLE: str = "Opening Credits"
CLOSING_TITLE: str = "Closing Credits"
_CLOSING_START: str = "This has been "


def _by(author: str) -> str:
    return "" if author.strip().lower() in ("", "unknown author") else author.strip()


def credits_text(title: str, author: str, narrator: str) -> tuple[str, str]:
    """Returns the ``(opening, closing)`` credit sentences; missing parts are left out."""
    title, author, narrator = title.strip(), _by(author), narrator.strip()
    opening = [f"{title}."]
    if author:
        opening.append(f"Written by {author}.")
    if narrator:
        opening.append(f"Narrated by {narrator}.")
    closing = f"{_CLOSING_START}{title}"
    if author:
        closing += f", written by {author}"
    if narrator:
        closing += f"{',' if author else ''} narrated by {narrator}"
    return " ".join(opening), f"{closing}. The end."


def is_credit_entry(title: str, num: object, text: str) -> bool:
    """True for a credit chapter written by an earlier run (a chapter or a progress entry)."""
    if title == OPENING_TITLE:
        return str(num) == "0"
    return title == CLOSING_TITLE and (text or "").startswith(_CLOSING_START)


def without_credits(chapters: list[ExtractedChapter]) -> list[ExtractedChapter]:
    """*chapters* minus credit chapters of an earlier run (reloaded from a progress file)."""
    return [c for c in chapters if not is_credit_entry(c.title, getattr(c, "num", None), c.text)]


def chapter_span(scanned: list) -> tuple[int, int]:
    """``(first, last)`` chapter number of a book from its scanned chapters; ``(0, 0)`` when unknown.

    Front and back matter is left out when the book has other chapters.
    """
    nums = [c.num for c in scanned if not getattr(c, "probably_matter", False)] or [c.num for c in scanned]
    nums = [n for n in nums if isinstance(n, int) and not isinstance(n, bool) and n > 0]
    return (min(nums), max(nums)) if nums else (0, 0)


def add_credit_tasks(
    tasks: list[tuple[int, ExtractedChapter]], config
) -> list[tuple[int, ExtractedChapter]]:
    """Adds the opening and closing credit chapters to numbered chapter tasks.

    Opening credits come only with the book's first chapter and closing
    credits only with its last (``config.book_first_chapter`` /
    ``book_last_chapter``; 0 means unknown and the run counts as the whole
    book), so a run over chapters 50-60 gets neither and its closing credits
    cannot take the number of a real chapter.

    Parameters
    ----------
    tasks : list[tuple[int, ExtractedChapter]]
        ``(number, chapter)`` pairs as built by the pipeline.
    config : AudiobookConfig
        Uses ``book_credits``, ``book_title``, ``author``, ``narrator`` and the chapter span.

    Returns
    -------
    list[tuple[int, ExtractedChapter]]
        *tasks* unchanged when credits are off or there is nothing to narrate.
    """
    if not getattr(config, "book_credits", False) or not tasks or not (config.book_title or "").strip():
        return tasks
    opening, closing = credits_text(config.book_title, config.author or "", getattr(config, "narrator", "") or "")
    nums = [num for num, _ in tasks]
    first = int(getattr(config, "book_first_chapter", 0) or 0)
    last = int(getattr(config, "book_last_chapter", 0) or 0)

    def _chapter(num: int, title: str, text: str) -> tuple[int, ExtractedChapter]:
        return num, ExtractedChapter(num=num, title=title, text=text, sentences=[text])

    head = [_chapter(0, OPENING_TITLE, opening)] if first <= 0 or min(nums) <= first else []
    tail = [_chapter(max(nums) + 1, CLOSING_TITLE, closing)] if last <= 0 or max(nums) >= last else []
    return [*head, *tasks, *tail]
