"""Match HTML narration cues to paragraphs in the normalized book text."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
import re

from .narration_alignment import remap_spans
from .narration_languages import speech_ranges
from .narration_html import html_blocks
from .narration_rules import classify


def extract_cues(
    fragments: Iterable[str], normalized: str,
) -> dict[str, tuple]:
    """Return ``(next_text, emphasis[, region[, dash]])`` for unambiguous paragraph matches.

    ``dash`` is ``(paragraph as printed, speech ranges)`` for one that opens with a dash, which the
    chapter text drops; only languages that mark speech with dashes read it.
    """
    from .text_normalizer import TextNormalizer

    normalizer = TextNormalizer()
    paragraphs = [part.strip() for part in re.split(r"\r?\n[^\S\r\n]*\r?\n", normalized)]
    spoken = [text for text in paragraphs if text and classify(text)[0] != "scene_break"]
    normalized_counts = Counter(spoken)
    normalized_next = dict(zip(spoken, spoken[1:]))

    source = []
    for fragment in fragments:
        for text, spans, region in html_blocks(fragment):
            printed = text if text.startswith(("—", "–", "―")) else ""
            # Blocks must be rewritten like the chapter text, or they never match it.
            # Text already found in the chapter needs no rewriting (most paragraphs; saves time).
            if text not in normalized_counts and classify(text)[0] != "scene_break":
                rewritten = normalizer.normalize(text, "", []) or text
                text, spans = rewritten, remap_spans(text, rewritten, spans)
            source.append((text, spans, region, printed))
    source_counts = Counter(row[0] for row in source)
    cues: dict[str, tuple] = {}
    previous = ""
    scene_break = False
    for text, spans, region, printed in source:
        if classify(text)[0] == "scene_break":
            scene_break = True
            continue

        if scene_break and source_counts[previous] == normalized_counts[previous] == 1:
            if normalized_next.get(previous) == text:
                cues[previous] = (text, *cues.get(previous, ("", []))[1:])
        if (spans or region or printed) and source_counts[text] == normalized_counts[text] == 1:
            if printed:
                cues[text] = ("", spans, region or "", (printed, speech_ranges(printed, text)))
            else:
                cues[text] = ("", spans, region) if region else ("", spans)
        previous = text
        scene_break = False
    return cues
