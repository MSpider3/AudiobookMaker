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


def _is_credit(chapter: ExtractedChapter) -> bool:
    if chapter.title == OPENING_TITLE:
        return getattr(chapter, "num", None) == 0
    return chapter.title == CLOSING_TITLE and (chapter.text or "").startswith(_CLOSING_START)


def without_credits(chapters: list[ExtractedChapter]) -> list[ExtractedChapter]:
    """*chapters* minus credit chapters of an earlier run (reloaded from a progress file)."""
    return [chapter for chapter in chapters if not _is_credit(chapter)]


def add_credit_tasks(
    tasks: list[tuple[int, ExtractedChapter]], config
) -> list[tuple[int, ExtractedChapter]]:
    """Adds the opening and closing credit chapters to numbered chapter tasks.

    Parameters
    ----------
    tasks : list[tuple[int, ExtractedChapter]]
        ``(number, chapter)`` pairs as built by the pipeline.
    config : AudiobookConfig
        Uses ``book_credits``, ``book_title``, ``author`` and ``narrator``.

    Returns
    -------
    list[tuple[int, ExtractedChapter]]
        *tasks* unchanged when credits are off or there is nothing to narrate.
    """
    if not getattr(config, "book_credits", False) or not tasks or not (config.book_title or "").strip():
        return tasks
    opening, closing = credits_text(config.book_title, config.author or "", getattr(config, "narrator", "") or "")
    last = max(num for num, _ in tasks)

    def _chapter(num: int, title: str, text: str) -> tuple[int, ExtractedChapter]:
        return num, ExtractedChapter(num=num, title=title, text=text, sentences=[text])

    return [_chapter(0, OPENING_TITLE, opening), *tasks, _chapter(last + 1, CLOSING_TITLE, closing)]
