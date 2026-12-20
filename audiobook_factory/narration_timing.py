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


def added_gap_ms(target: int, trailing: int, leading: int) -> int:
    """Return additional silence needed after accounting for existing edges."""
    if target < 0 or trailing < 0 or leading < 0:
        raise ValueError("gap and silence durations must be non-negative")
    return max(0, target - trailing - leading)
