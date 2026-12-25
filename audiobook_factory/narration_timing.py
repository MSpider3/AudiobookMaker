"""Timing helpers for narration segments."""

from __future__ import annotations

import re

# A quote of a few words with no tag: two of them in a row are rapid banter.
_BARE_LINE = re.compile(r'\s*["“](?:[^\s"“”]+\s+){0,5}[^\s"“”]+["”]\s*')
# The line is cut off: a dash just inside the closing quote, with at most a short tag after it.
_CUT_OFF = re.compile(r'[—–-][”"’](?=[^"“”]{0,40}$)')
_TRAILING = re.compile(r'(?:…|\.\.\.)\s*(?:[”"’\'](?=[^"“”]{0,40}$)|$)')
# Gap on entering or leaving a passage set apart in the book.
_SET_APART_MS = {"letter": 1200, "poem": 1200, "epigraph": 1200, "quote": 1000}


def target_gap_ms(role: str, next_role: str, text: str = "", next_text: str = "") -> int:
    """Return the desired silence between this paragraph and the next one."""
    if role == "scene_break" or next_role == "scene_break":
        return 2000
    if role == "title":
        return 1500
    if _CUT_OFF.search(text):
        return 150
    gap = 700
    if role == "dialogue" and next_role == "dialogue":
        gap = 200 if _BARE_LINE.fullmatch(text) and _BARE_LINE.fullmatch(next_text) else 300
    return gap + 200 if _TRAILING.search(text) else gap


def region_gaps(rows: list[dict]) -> None:
    """Lengthen, in place, the gaps around letters, verse, epigraphs and quoted blocks."""
    for row, following in zip(rows, rows[1:]):
        here, there = row.get("region"), following.get("region")
        if here != there:
            gap = max(_SET_APART_MS.get(here, 0), _SET_APART_MS.get(there, 0))
            row["pause_after_ms"] = max(row["pause_after_ms"], gap)
