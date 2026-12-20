"""Match HTML narration cues to paragraphs in the normalized book text."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
import re

from .narration_html import html_blocks
from .narration_rules import classify


def extract_cues(
    fragments: Iterable[str], normalized: str,
) -> dict[str, tuple[str, list[tuple[int, int]]]]:
    """Return scene transitions and emphasis for unambiguous paragraph matches."""
    paragraphs = [part.strip() for part in re.split(r"\r?\n[^\S\r\n]*\r?\n", normalized)]
    spoken = [text for text in paragraphs if text and classify(text)[0] != "scene_break"]
    normalized_counts = Counter(spoken)
    normalized_next = dict(zip(spoken, spoken[1:]))

    source = [block for fragment in fragments for block in html_blocks(fragment)]
    source_counts = Counter(text for text, _ in source)
    cues: dict[str, tuple[str, list[tuple[int, int]]]] = {}
    previous = ""
    scene_break = False
    for text, spans in source:
        if classify(text)[0] == "scene_break":
            scene_break = True
            continue

        if scene_break and source_counts[previous] == normalized_counts[previous] == 1:
            if normalized_next.get(previous) == text:
                cues[previous] = (text, cues.get(previous, ("", []))[1])
        if spans and source_counts[text] == normalized_counts[text] == 1:
            cues[text] = ("", spans)
        previous = text
        scene_break = False
    return cues
