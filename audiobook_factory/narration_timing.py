"""Timing helpers for narration segments."""

from __future__ import annotations


def target_gap_ms(role: str, next_role: str) -> int:
    """Return the desired silence between this role and the next role."""
    if role == "scene_break" or next_role == "scene_break":
        return 2000
    if role == "title":
        return 1500
    if role == "dialogue" and next_role == "dialogue":
        return 300
    return 700
