"""Carry explicit dialogue delivery across chunks of one paragraph."""

from __future__ import annotations

import re

from .narration_rules import classify

_DOUBLE_QUOTE = re.compile(r'"[^"“”]+"|“[^"“”]+”')
_QUOTE_MARK = re.compile(r'["“”]')
_ATTRIBUTION = re.compile(
    r"\b(?:said|asked|answered|replied|whispered|murmured|muttered|"
    r"snapped|hissed|growled|shouted|yelled|cried)\b",
    re.IGNORECASE,
)
_CLAUSE_BREAK = re.compile(r"[.!?,;:—–]|\b(?:and|but|then|while)\b", re.IGNORECASE)


def _brief_tag(text: str, *, before: bool) -> bool:
    text = text.strip()
    if not text:
        return True
    if before and not text.endswith((",", ":")):
        return False
    tag = text.strip(" ,:—–").rstrip(".!?")
    return (
        len(tag.split()) <= 8
        and _CLAUSE_BREAK.search(tag) is None
        and len(_ATTRIBUTION.findall(tag)) == 1
    )


def _paragraph_style(texts: list[str]) -> tuple[str, int, int] | None:
    paragraph = " ".join(texts)
    quote = _DOUBLE_QUOTE.search(paragraph)
    if quote is None or len(_QUOTE_MARK.findall(paragraph)) != 2:
        return None

    if not (
        _brief_tag(paragraph[: quote.start()], before=True)
        and _brief_tag(paragraph[quote.end() :], before=False)
    ):
        return None

    role, style = classify(paragraph)
    if role == "dialogue" and style in {"soft", "tense", "projected"}:
        return style, quote.start(), quote.end()
    return None


def dialogue_styles(texts: list[str], paragraph_ends: list[bool]) -> list[str | None]:
    """Return style overrides for chunks that belong to a split quotation."""
    styles: list[str | None] = [None] * len(texts)
    start = 0
    for index in range(len(texts)):
        end = index + 1
        if end < len(texts) and not paragraph_ends[index]:
            continue
        if end - start > 1:
            cue = _paragraph_style(texts[start:end])
            if cue:
                style, left, right = cue
                offset = 0
                for pos in range(start, end):
                    stop = offset + len(texts[pos])
                    if offset < right and stop > left:
                        styles[pos] = style
                    offset = stop + 1
        start = end
    return styles
