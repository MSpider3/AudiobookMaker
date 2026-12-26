"""
preview_passages.py
===================
Picks a short, varied sample of a whole book, so it can be heard with the real
settings before the full run. Pure and deterministic: text in, rows out; no
model, no random numbers.

A passage is a run of consecutive narration rows. Passages are taken greedily
by the new kinds of speech each one adds per second.
"""
from __future__ import annotations

import os
import re
from collections import Counter
from dataclasses import dataclass, replace

from .book_matter import _SKIP_TOC_TITLE
from .config import AudiobookConfig
from .estimate import estimate_audio_seconds
from .filename_sanitizer import _sanitize_base_name
from .narration_book import book_rows, script_rows
from .progress_io import read_progress_file, write_progress_file
from .text_extractor import ExtractedChapter

_PASSAGE_SECONDS: float = 45.0
_LONG_ROW_SECONDS: float = 20.0
_SCENE_GAP_MS: int = 2000
_FIRST_WORDS: int = 8
_THOUGHT: re.Pattern[str] = re.compile(
    r"\b(?:he|she|i|they) (?:thought|wondered)\b|\b(?:thought|wondered) to (?:him|her|my)self\b", re.IGNORECASE)
_HARD: re.Pattern[str] = re.compile(r"\d|\b(?:Mr|Mrs|Dr|Prof|St|Capt|Col|Gen|Lt|Sgt)\.|\b[A-Z]{2,}\b")
# A capitalised word inside a sentence: a name or a term (English only; German capitalises every noun).
_NAME: re.Pattern[str] = re.compile(r"(?<=[a-z,;] )[A-Z][a-z]{2,}")
# Row values a reviewer may have set; the address (chapter, id, text, role) is rebuilt.
_CARRIED: tuple[str, ...] = (
    "style", "speaker", "character_id", "locked", "spoken_text", "pause_after_ms", "take", "takes", "region",
)


@dataclass(frozen=True)
class Passage:
    """Rows ``start`` to ``stop`` (exclusive) of one chapter."""

    chapter: int
    title: str
    start: int
    stop: int
    seconds: float
    kinds: frozenset[str]
    first_words: str


def _english(language: str) -> bool:
    return language.lower().split("-")[0] in ("english", "en", "eng")


def _row_seconds(row: dict, speed: float) -> float:
    return estimate_audio_seconds(row.get("spoken_text", row["text"]), speed)


def _kinds(rows: list[dict], english: bool, speed: float) -> frozenset[str]:
    found: set[str] = set()
    for i, row in enumerate(rows):
        text = row["text"]
        if row["role"] == "narration":
            found.add("narration")
            if _row_seconds(row, speed) >= _LONG_ROW_SECONDS:
                found.add("long description")
        elif row["role"] == "dialogue":
            found.add("dialogue")
        if row.get("speaker"):
            found.add(f"speaker {row['speaker']}")
        if row.get("style", "neutral") != "neutral":
            found.add(f"{row['style']} delivery")
        if row.get("emphasis"):
            found.add("emphasis")
        # The change is only heard when the passage goes on after the break.
        if row.get("pause_after_ms", 0) >= _SCENE_GAP_MS and i + 1 < len(rows):
            found.add("scene change")
        if english and _THOUGHT.search(text):
            found.add("inner thought")
        if _HARD.search(text) or (english and _NAME.search(text)):
            found.add("hard words")
    return frozenset(found)


def _passage(chapter: ExtractedChapter, num: int, rows: list[dict], start: int, stop: int,
             english: bool, speed: float) -> Passage:
    part = rows[start:stop]
    words = part[0]["text"].split()
    first = " ".join(words[:_FIRST_WORDS]) + ("…" if len(words) > _FIRST_WORDS else "")
    return Passage(num, chapter.title, start, stop, sum(_row_seconds(r, speed) for r in part),
                   _kinds(part, english, speed), first)


def _candidates(chapter: ExtractedChapter, num: int, rows: list[dict], budget: float,
                english: bool, speed: float) -> list[Passage]:
    """One passage around every row: the row with its neighbours, as many as fit."""
    cap = min(_PASSAGE_SECONDS, budget)
    lengths = [_row_seconds(row, speed) for row in rows]
    spans: dict[tuple[int, int], None] = {}
    for k in range(len(rows)):
        options = ((max(0, k - 1), min(len(rows), k + 2)), (max(0, k - 1), k + 1),
                   (k, min(len(rows), k + 2)), (k, k + 1))
        span = next((s for s in options if sum(lengths[s[0]:s[1]]) <= cap), None)
        if span is None and lengths[k] <= budget:
            span = (k, k + 1)
        if span:
            spans[span] = None
    return [_passage(chapter, num, rows, start, stop, english, speed) for start, stop in spans]


def pick_passages(tasks: list[tuple[int, ExtractedChapter]], rows: list[dict], seconds: float,
                  speed: float = 1.0, language: str = "English") -> list[Passage]:
    """Passages of at most *seconds* of speech in book order; a shorter book is returned whole."""
    by_chapter: dict[int, list[dict]] = {}
    for row in rows:
        by_chapter.setdefault(row["chapter"], []).append(row)
    story = [(num, c) for num, c in tasks
             if not c.probably_matter and not _SKIP_TOC_TITLE.match(c.title or "")] or tasks
    story = [(num, c) for num, c in story if num in by_chapter]
    english = _english(language)

    if sum(_row_seconds(r, speed) for num, _ in story for r in by_chapter[num]) <= seconds:
        return [_passage(c, num, by_chapter[num], 0, len(by_chapter[num]), english, speed) for num, c in story]

    offsets: dict[int, int] = {}
    total = 0
    for num, _ in story:
        offsets[num] = total
        total += len(by_chapter[num])

    def _middle(p: Passage) -> float:
        return offsets[p.chapter] + (p.start + p.stop) / 2

    pool = [p for num, c in story for p in _candidates(c, num, by_chapter[num], seconds, english, speed)]
    chosen: list[Passage] = []
    covered: set[str] = set()
    left = seconds
    while True:
        pool = [p for p in pool if p.seconds <= left and not any(
            p.chapter == q.chapter and p.start < q.stop and q.start < p.stop for q in chosen)]
        if not pool:
            break
        # Most new kinds per second; then furthest from what is chosen; then earliest.
        best = max(pool, key=lambda p: (
            round(len(p.kinds - covered) / max(p.seconds, 1.0), 3),
            min((abs(_middle(p) - _middle(q)) for q in chosen), default=0),
            -_middle(p),
        ))
        chosen.append(best)
        covered |= best.kinds
        left -= best.seconds

    if not chosen and story:  # a passage never cuts a paragraph, so there is nothing to speak
        shortest = min(_row_seconds(r, speed) for num, _ in story for r in by_chapter[num])
        raise ValueError(
            f"every paragraph is longer than {seconds / 60:g} minute(s); the shortest takes about "
            f"{shortest / 60:.1f}. Give more minutes (up to 15) or split the text with blank lines.")
    return sorted(chosen, key=lambda p: (offsets[p.chapter], p.start))


def _preview_chapter(number: int, passage: Passage, source: ExtractedChapter,
                     rows: list[dict]) -> ExtractedChapter:
    """The passage as its own chapter: the book's text from its first row to its last."""
    text = source.text if (source.text or "").strip() else " ".join(source.sentences or [])
    spans = []
    end = 0
    for row in rows[:passage.stop]:
        start = text.index(row["text"], end)
        end = start + len(row["text"])
        spans.append((start, end))
    part = text[spans[passage.start][0]:end]
    name = source.title if re.match(r"chapter\b", source.title, re.IGNORECASE) else (
        f"Chapter {passage.chapter}" + (f": {source.title}" if source.title else ""))
    # A cue applies only to a paragraph that is unique in its chapter; judge that in the book's chapter.
    counts = Counter(row["text"] for row in rows)
    wanted = {row["text"] for row in rows[passage.start:passage.stop] if counts[row["text"]] == 1}
    return ExtractedChapter(
        num=number, title=f"Preview {number} - {name}", text=part, sentences=[part],
        narration_cues={k: v for k, v in (source.narration_cues or {}).items() if k in wanted},
    )


def preview_book(tasks: list[tuple[int, ExtractedChapter]], config: AudiobookConfig,
                 minutes: float) -> tuple[list[ExtractedChapter], list[dict] | None, list[Passage]]:
    """The preview's chapters, its narration script (None for a classic book) and what was picked."""
    rows = script_rows(tasks, config.narration_script, config.language, partial=True,
                       continuity=config.emotional_continuity)
    passages = pick_passages(tasks, rows, minutes * 60, config.speed, config.language)
    reviewed = {row["chapter"] for row in config.narration_script or []}
    sources = dict(tasks)
    chapters: list[ExtractedChapter] = []
    script: list[dict] = []
    for number, passage in enumerate(passages, 1):
        own = [row for row in rows if row["chapter"] == passage.chapter]
        chapter = _preview_chapter(number, passage, sources[passage.chapter], own)
        chapters.append(chapter)
        if passage.chapter in reviewed:
            fresh = book_rows([(number, chapter)], config.language)
            for new, old in zip(fresh, own[passage.start:passage.stop], strict=True):
                script.append(dict(new, **{k: old[k] for k in _CARRIED if k in old}))
    return chapters, None if config.narration_script is None else script, passages


def clear_old_preview(config: AudiobookConfig, chapters: list[ExtractedChapter]) -> None:
    """Removes the last preview's files and marks its chapters unfinished.

    Kept speech is still reused: the pipeline checks each chunk cache against
    the text, voice and settings before it takes anything from it.
    """
    folder = config.output_dir
    if not os.path.isdir(folder):
        return
    progress = os.path.join(folder, "generation_progress.json")
    try:
        saved = read_progress_file(progress)
    except (OSError, ValueError):
        saved = {}
    # The last preview's combined file is named after the title it had then.
    books = {_sanitize_base_name(str(t)) for t in (config.book_title, saved.get("book_title")) if t}
    stems = {book + end for book in books for end in ("", " (complete)")}
    for name in os.listdir(folder):
        path = os.path.join(folder, name)
        ours = (name.startswith("Chapter ") and " - Preview " in name) \
            or os.path.splitext(name)[0] in stems
        if ours and os.path.isfile(path):
            os.remove(path)
    if not os.path.isfile(progress):
        return
    entries = saved.get("chapters", [])
    wanted = {(c.num, c.title) for c in chapters}
    kept = [dict(e, status="pending", completed_chunks=[]) for e in entries
            if (e.get("num"), e.get("title")) in wanted]
    write_progress_file(progress, {"chapters": kept})


def preview_config(config: AudiobookConfig, script: list[dict] | None) -> AudiobookConfig:
    """The run's own settings, pointed at ``<output>/preview``, without credits or library export."""
    return replace(
        config, output_dir=os.path.join(config.output_dir, "preview"), narration_script=script,
        book_credits=False, abs_library_dir="", selected_chapters=[], speak_together=True,
    )
