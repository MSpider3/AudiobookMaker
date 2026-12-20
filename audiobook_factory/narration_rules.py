"""Deterministic paragraph-level delivery cues for English audiobooks."""

from __future__ import annotations

import re

_SCENE_BREAK = re.compile(r"\*(?:[^\S\r\n]*\*){2,}")
_CHAPTER = re.compile(
    r"chapter[^\S\r\n]+(?:\d+|[ivxlcdm]+)(?:[^\S\r\n]*[.:—–-][^\r\n]*)?",
    re.IGNORECASE,
)
_QUOTE = re.compile(
    r'"[^"\n]+"|“[^”\n]+”|‘[^\n]+?’(?!\w)|(?<!\w)\'[^\n]+?\'(?!\w)'
)
_ATTRIBUTION = re.compile(
    r"\b(said|asked|answered|replied|whispered|murmured|muttered|"
    r"snapped|hissed|growled|shouted|yelled|cried)\b",
    re.IGNORECASE,
)
_NEGATION = re.compile(
    r"\b(?:not|never|no|hardly|barely)\b|n['’]t\b", re.IGNORECASE
)
_STYLE = {
    "whispered": "soft",
    "murmured": "soft",
    "muttered": "soft",
    "snapped": "tense",
    "hissed": "tense",
    "growled": "tense",
    "shouted": "projected",
    "yelled": "projected",
    "cried": "projected",
}


def classify(text: str) -> tuple[str, str]:
    """Return the role and delivery style of one paragraph."""
    paragraph = text.strip()
    if _SCENE_BREAK.fullmatch(paragraph):
        return "scene_break", "neutral"
    if _CHAPTER.fullmatch(paragraph):
        return "title", "neutral"

    quotes = list(_QUOTE.finditer(paragraph.replace("\n", " ")))
    if not quotes:
        return "narration", "neutral"

    before = paragraph[: quotes[0].start()].strip()
    before = re.split(r"[.!?;]\s+", before)[-1]
    after = paragraph[quotes[-1].end() :].strip()
    between = [
        paragraph[left.end() : right.start()].strip()
        for left, right in zip(quotes, quotes[1:])
    ]
    tags = [before, *between, after]
    prefix_is_tag = not before or (
        before.endswith((",", ":")) and _ATTRIBUTION.search(before)
    )
    if not prefix_is_tag:
        return "narration", "neutral"

    styles = set()
    for tag in tags:
        tag = tag.strip(" ,:;—–")
        first_clause = re.split(r"[.!?;]", tag, maxsplit=1)[0]
        if len(first_clause.split()) > 8 or _NEGATION.search(first_clause):
            continue
        for cue in _ATTRIBUTION.finditer(first_clause):
            style = _STYLE.get(cue[0].lower())
            if style:
                styles.add(style)
    if len(styles) == 1:
        return "dialogue", styles.pop()
    return "dialogue", "neutral"
