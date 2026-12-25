"""Deterministic paragraph-level delivery cues for English audiobooks."""

from __future__ import annotations

import re

_SCENE_BREAK = re.compile(r"\*(?:[^\S\r\n]*\*){2,}")
_UNIT = r"(?:one|two|three|four|five|six|seven|eight|nine)"
_NUMBER_WORD = (
    r"(?:(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[- ]" + _UNIT + r")?"
    r"|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|" + _UNIT + r")"
)
_CHAPTER = re.compile(
    r"chapter[^\S\r\n]+(?:\d+|[ivxlcdm]+|" + _NUMBER_WORD + r")(?:[^\S\r\n]*[.:—–-][^\r\n]*)?",
    re.IGNORECASE,
)
_TITLES = ("Mr", "Mrs", "Ms", "Mx", "Dr", "Prof", "Rev", "Fr", "St", "Capt", "Col", "Gen", "Lt", "Sgt")
_CLAUSE_END = re.compile("".join(rf"(?<!\b{title})" for title in _TITLES) + r"\.|[!?;]")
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
# A verb taking an object is an action; one in a subordinate clause reports other speech.
_OBJECT = re.compile(r"\s+(?:a|an|his|their|its|my|your|our)\b", re.IGNORECASE)
_SUBORDINATE = re.compile(r"\b(?:as|why|when|while|because|how|if|that|after|before|until)\b[^,]*$", re.IGNORECASE)
STYLES = ("neutral", "soft", "tense", "angry", "projected")
_STYLE = {
    "whispered": "soft",
    "murmured": "soft",
    "muttered": "soft",
    "snapped": "angry",
    "hissed": "tense",
    "growled": "angry",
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
    before = re.split(rf"(?:{_CLAUSE_END.pattern})\s+", before)[-1]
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
        first_clause = _CLAUSE_END.split(tag, maxsplit=1)[0]
        if len(first_clause.split()) > 8 or _NEGATION.search(first_clause):
            continue
        for cue in _ATTRIBUTION.finditer(first_clause):
            style = _STYLE.get(cue[0].lower())
            if (
                _SUBORDINATE.search(first_clause[: cue.start()])
                or (cue[0].lower() == "snapped" and _OBJECT.match(first_clause, cue.end()))
            ):
                continue
            if style:
                styles.add(style)
    if len(styles) == 1:
        return "dialogue", styles.pop()
    return "dialogue", "neutral"
