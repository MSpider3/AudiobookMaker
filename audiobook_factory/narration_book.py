"""Bind reviewed JSONL to extracted chapters before parallel synthesis."""
from __future__ import annotations

import json
import os
import shutil
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from hashlib import sha256
from pathlib import Path

from .chunk_planner import SpeechChunk, plan_chunks
from .config import AudiobookConfig
from .narration_continuity import carried_styles, turn_speakers
from .narration_delivery import Direction
from .narration_plan import plan
from .narration_render import validate_rows
from .narration_rules import classify, cue_code
from .narration_timing import region_gaps
from .text_extractor import ExtractedChapter

_MOVES_DIR: str = "narration_moves"
_FIELDS: frozenset[str] = frozenset({
    "chapter", "id", "text", "role", "emphasis", "style", "speaker",
    "character_id", "locked", "spoken_text", "pause_after_ms", "take", "takes", "region",
})


@dataclass(frozen=True)
class NarratedChunk(SpeechChunk):
    """Speech may span several requests while sharing one original subtitle."""

    row_id: str = ""
    display: str = ""
    style: str = "neutral"
    takes: int = 1
    take: int | None = None
    reviewed: bool = False


def read_book_script(path: str | Path) -> list[dict]:
    """Read JSONL without interpreting any field as a local file path."""
    rows = []
    with open(path, encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"line {number}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"line {number}: expected a JSON object")
            rows.append(row)
    return rows


def _chapter_rows(num: int, chapter: ExtractedChapter, language: str, continuity: bool) -> list[dict]:
    """Rows of one chapter with its markup cues, speakers and (optionally) fading moods.

    Speakers and moods are read in English only.
    """
    english = language.lower().split("-")[0] in ("english", "en", "eng")
    cued = english or cue_code(language) is not None
    rows = plan(chapter.text if (chapter.text or "").strip() else " ".join(chapter.sentences or []), language,
                chapter.narration_cues)
    counts = Counter(r["text"] for r in rows)
    result = []
    for i, source in enumerate(rows):
        text = source["text"]
        row = dict(source, chapter=num, id=f"{num}:{source['id']}")
        if not cued:
            row["style"] = "neutral"
        cues = chapter.narration_cues
        if counts[text] == 1 and text in cues:
            following, spans, *rest = cues[text]
            region = rest[0] if rest else ""
            if following and i + 1 < len(rows) and rows[i + 1]["text"] == following:
                row["pause_after_ms"] = 2000
            if spans:
                row["emphasis"] = spans
            if region:
                row["region"] = region
                if cued and region in ("thought", "letter") and row["style"] == "neutral":
                    row["style"] = "soft"
        result.append(row)
    region_gaps(result)
    if not english:
        return result
    speakers = turn_speakers(result)
    styles = carried_styles(result, speakers) if continuity else [row["style"] for row in result]
    for row, speaker, style in zip(result, speakers, styles):
        row["style"] = style
        if speaker and row["role"] == "dialogue":
            row["speaker"] = speaker
    return result


def book_rows(tasks: list[tuple[int, ExtractedChapter]], language: str = "English",
              *, continuity: bool = False) -> list[dict]:
    """Generate chapter-scoped anchors from the actual extraction, excluding credits."""
    return [row for num, chapter in tasks for row in _chapter_rows(num, chapter, language, continuity)]


def validate_book(tasks: list[tuple[int, ExtractedChapter]], edits: list[dict],
                  language: str = "English", *, partial: bool = False) -> dict[int, list[dict]]:
    """Validate selected chapters in reading order, permitting a full script on subset runs.

    With *partial*, chapters without any row are left out instead of rejected: a saved book
    may have reviewed only some of its chapters.
    """
    grouped = {num: [] for num, _ in tasks}
    selected = []
    for edit in edits:
        if not isinstance(edit, dict) or type(edit.get("chapter")) is not int or edit["chapter"] < 1:
            raise ValueError("Each narration row requires a positive chapter number")
        if edit.keys() - _FIELDS:
            raise ValueError("Unknown narration script field")
        if (not isinstance(edit.get("id"), str) or not edit["id"].startswith(f"{edit['chapter']}:")
                or not isinstance(edit.get("text"), str) or type(edit.get("locked", False)) is not bool
                or not isinstance(edit.get("character_id", ""), str)):
            raise ValueError("Invalid chapter anchor or narration metadata")
        if edit["chapter"] in grouped:
            selected.append(edit)
    if partial:
        reviewed = {edit["chapter"] for edit in selected}
        tasks = [task for task in tasks if task[0] in reviewed]
        grouped = {num: [] for num, _ in tasks}
        if not tasks:
            return {}
    expected = book_rows(tasks, language)
    if not expected:
        raise ValueError("No spoken paragraphs in selected chapters")
    for row, edit in zip(validate_rows(expected, selected), selected):
        # Scripts exported before more speaking verbs were known call some of these lines narration.
        # Only a tag before the quote could have read as narration then.
        older = (row["role"] == "dialogue" and edit.get("role") == "narration"
                 and not row["text"].startswith(('"', "“", "‘", "'")))
        # Scripts exported before this language had its own rules carry the role the English rules gave.
        was_english = cue_code(language) is not None and edit.get("role") == classify(row["text"])[0]
        if older or was_english:
            row["role"] = edit["role"]
        elif edit.get("role", row["role"]) != row["role"]:
            raise ValueError(f"Cannot change source role at {row['id']}")
        for key in ("locked", "character_id"):
            if key in edit:
                row[key] = edit[key]
        grouped[row["chapter"]].append(row)
    for num, rows in grouped.items():
        if not rows:
            raise ValueError(f"No spoken paragraphs in chapter {num}")
    return grouped


def script_rows(tasks: list[tuple[int, ExtractedChapter]], edits: list[dict] | None,
                language: str = "English", *, partial: bool = False, continuity: bool = False) -> list[dict]:
    """Rows to export for review: the edited ones, and fresh ones for chapters without edits."""
    reviewed = {} if edits is None else validate_book(tasks, edits, language, partial=partial)
    return [row for num, chapter in tasks
            for row in reviewed.get(num) or book_rows([(num, chapter)], language, continuity=continuity)]


def plan_rows(rows: list[dict], config: AudiobookConfig, cues_by_text: dict | None = None) -> list[NarratedChunk]:
    """Keep row boundaries and reuse the existing engine-aware sentence packer."""
    from .chapter_text import _prepare_speech_text

    result = []
    for row in rows:
        if row.get("takes", 1) > 1 and "voicedesign" in config.tts_model_name.lower():
            raise ValueError("Use a fixed voice or clone for multiple takes")
        spoken = _prepare_speech_text(row.get("spoken_text", row["text"]), config,
                                      contextual="spoken_text" not in row)
        cue = (cues_by_text or {}).get(row["text"], ())
        dash = cue[3:] if row["role"] == "dialogue" else ()
        cues = {row["text"]: ("", row.get("emphasis", []), "", *dash)} if row.get("emphasis") or dash else None
        pieces = plan_chunks(spoken, None, config.max_len, config.pause, config.pause,
                             pack_sentences=config.pack_sentences, narration_pacing=bool(cues),
                             narration_cues=cues, source_text=row["text"], language=config.language)
        if not pieces:
            raise ValueError(f"No speech left for row {row['id']}")
        for piece in pieces:
            result.append(NarratedChunk(
                **{**vars(piece), "region": row.get("region", "")}, row_id=row["id"], display=row["text"], style=row["style"],
                takes=row.get("takes", 1), take=row.get("take"), reviewed=config.narration_script is not None,
            ))
        gap = row["pause_after_ms"] / 1000
        if config.narration_script is None and not config.narration_pacing:
            gap = config.para_pause
        result[-1] = replace(result[-1], pause_after=gap, scene_end=row["pause_after_ms"] >= 2000)
    if result and config.narration_script is None:
        result[-1] = replace(result[-1], pause_after=config.pause)
    return result


def plan_book(tasks: list[tuple[int, ExtractedChapter]], config: AudiobookConfig) -> dict[int, list[NarratedChunk]]:
    """Chunks of every chapter spoken from narration rows; the others are planned the classic way."""
    reviewed = ({} if config.narration_script is None else
                validate_book(tasks, config.narration_script, config.language, partial=True))
    planned = {num: plan_rows(rows, config) for num, rows in reviewed.items()}
    if config.contextual_pronunciation or config.narration_dictionary:
        plain = replace(config, narration_script=None)
        planned.update((num, plan_rows(book_rows([(num, chapter)], config.language), plain, chapter.narration_cues))
                       for num, chapter in tasks if num not in reviewed)
    return planned


def retain_rows(prior: object, rows: list[dict] | None, chapters: set[int]) -> list[dict] | None:
    """Add the saved rows of chapters that neither this run nor its script covers."""
    if not isinstance(prior, list):
        return rows
    covered = chapters | {row["chapter"] for row in rows or []}
    kept = [row for row in prior if isinstance(row, dict)
            and type(row.get("chapter")) is int and row["chapter"] not in covered]
    return sorted((rows or []) + kept, key=lambda row: row["chapter"]) if kept else rows


def _match_speech(previous: list[str], hashes: list[str], pinned: set[int]) -> dict[int, int]:
    """Map new chunk indices to old ones with the same speech. Reading order tells repeated lines apart."""
    blocks = SequenceMatcher(None, previous, hashes, autojunk=False).get_matching_blocks()
    pairs = [(new + k, was + k) for was, new, size in blocks for k in range(size)]
    return {new: was for new, was in pairs if new == was or was not in pinned}


def reconcile_cache(path: Path, chapter: int, stored: str, current: str, voice: str,
                    chunks: list[NarratedChunk], styles: list[Direction | None] | None,
                    max_len: int, redo: list[int] | None, *,
                    key_file: Path, edited: Iterable[int] = ()) -> tuple[bool, dict[int, int]]:
    """Keep speech whose text, voice and style are unchanged, moving it when a split shifts later chunks.

    Hand-edited chunks (*edited*) hold other words than their manifest entry, so they never move.

    Returns:
        ``(stale, moved)``: whether the whole chunk cache must go, and ``{old index: new index}``.
    """
    from . import chunk_store
    from .chapter_pipeline import _expand_chunks
    from .narration_director import _atomic_write

    owners = []
    texts, _ = _expand_chunks([c.text for c in chunks], max_len, 0, owners=owners)
    hashes = [sha256(json.dumps([voice, text, styles[i] if styles else None]).encode()).hexdigest()
              for text, i in zip(texts, owners)]
    choices = [[chunks[i].takes, chunks[i].take] for i in owners]
    try:
        old = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        old = None
    valid = (stored and isinstance(old, dict) and old.get("key") == stored
             and isinstance(old.get("chunks"), list) and isinstance(old.get("choices"), list)
             and len(old["chunks"]) == len(old["choices"]))
    root = path.parent
    candidates = root / "narration_takes"
    staging = root / _MOVES_DIR
    if staging.exists():
        shutil.rmtree(staging)
    moves: list[tuple[Path, Path]] = []
    moved: dict[int, int] = {}
    if valid:
        previous = old["chunks"]
        source = _match_speech(previous, hashes, set(edited))
        for index in redo or []:
            source.pop(index, None)
        # Switching between existing takes needs a new final chunk, not new candidates.
        final = {new for new, was in source.items() if old["choices"][was] == choices[new]}
        moved = {was: new for new, was in source.items() if new != was}
        for was, new in moved.items():
            audio = chunk_store.existing_chunk(str(root), chapter, was) if new in final else None
            if audio:
                name = chunk_store.chunk_filename(chapter, new, Path(audio).suffix)
                moves.append((Path(audio), root / name))
            if (candidates / str(was)).is_dir():
                moves.append((candidates / str(was), candidates / str(new)))
        # Everything leaves its old place before anything takes a new one.
        if moves:
            staging.mkdir()
        for n, (origin, _) in enumerate(moves):
            os.replace(origin, staging / str(n))
        for index in range(max(len(previous), len(hashes))):
            if source.get(index) != index and (candidates / str(index)).exists():
                shutil.rmtree(candidates / str(index))
        changed = [i for i in range(max(len(previous), len(hashes))) if source.get(i) != i or i not in final]
        chunk_store.remove_chunks(str(root), chapter, changed)
        if any(chunk_store.existing_chunk(str(root), chapter, i) for i in changed):
            raise OSError("Could not invalidate stale narration audio")
        if moves:
            # Without a stored key an interrupted move is discarded, never replayed at the wrong line.
            key_file.unlink(missing_ok=True)
    elif candidates.exists():
        shutil.rmtree(candidates)
    with _atomic_write(path) as stream:
        json.dump({"key": current, "chunks": hashes, "choices": choices}, stream)
    for n, (_, target) in enumerate(moves):
        os.replace(staging / str(n), target)
    if moves:
        staging.rmdir()
    return not valid and stored != current, moved
