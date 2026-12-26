"""Carry delivery across chunks, turns of speech and a speaker's next line."""

from __future__ import annotations

import re

from .narration_delivery import line_style
from .narration_memory import infer_speaker
from .narration_rules import _ATTRIBUTION, _QUOTE, classify, cue_code

_DOUBLE_QUOTE = re.compile(r'"[^"“”]+"|“[^"“”]+”')
_QUOTE_MARK = re.compile(r'["“”]')
_CLAUSE_BREAK = re.compile(r"[.!?,;:—–]|\b(?:and|but|then|while)\b", re.IGNORECASE)
_SCENE_END_MS = 2000
_BEAT_WORDS = 12
# A tag that names nobody, so it cannot contradict whose turn it is.
_PRONOUN_TAG = re.compile(
    rf"(?:(?:he|she|they) (?i:{_ATTRIBUTION.pattern})(?: \w+ly)?)?", re.IGNORECASE
)
_CAPITALISED = re.compile(r"\b[A-Z][\w'’-]*")
_NOT_NAMES = frozenset("a an and but he her his i it she so the their then there they".split())
# One step of fading for the speaker's next line that has no cue of its own.
_FADE = {"angry": "tense", "projected": "tense", "tense": "tense", "soft": "soft"}
_GENTLE_REGIONS = ("thought", "letter")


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
    if role == "dialogue" and style != "neutral":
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


def _fill_exchange(rows: list[dict], run: list[int], beats: str, speakers: list[str | None]) -> None:
    """Name the unnamed lines of one exchange if exactly two people clearly alternate."""
    sides: dict[int, str] = {}
    ready = len(run)
    for turn, index in enumerate(run):
        if name := speakers[index]:
            if sides.setdefault(turn % 2, name).casefold() != name.casefold():
                return
            if len(sides) == 2:
                ready = min(ready, turn)
    names = {name.casefold() for name in sides.values()}
    if len(names) != 2:
        return
    others = {word.casefold() for word in _CAPITALISED.findall(beats)} - _NOT_NAMES
    if others - {part for name in names for part in name.split()}:
        return
    guesses = {index: sides[turn % 2] for turn, index in enumerate(run)
               if turn > ready and not speakers[index]}
    # A beat naming one of the two means the next line is that person's, or the turns are off.
    for previous, index in zip(run, run[1:]):
        beat = " ".join(row["text"] for row in rows[previous + 1:index])
        words = {word.casefold() for word in _CAPITALISED.findall(beat)}
        named = [name for name in names if words & set(name.split())]
        if index in guesses and len(named) == 1 and named[0] != guesses[index].casefold():
            return
    # Calling someone by name means the line is not theirs.
    if any(re.search(rf"\b{re.escape(name)}\b", rows[i]["text"], re.IGNORECASE) for i, name in guesses.items()):
        return
    for index, name in guesses.items():
        speakers[index] = name


def turn_speakers(rows: list[dict]) -> list[str | None]:
    """Speaker of each paragraph row: named beside the quote, or by two people taking turns."""
    speakers = [
        row.get("speaker") or (infer_speaker(row["text"]) if row["role"] == "dialogue" else None)
        for row in rows
    ]
    run: list[int] = []
    beats: list[str] = []
    narration = 0
    for index, row in enumerate([*rows, {"role": "title", "text": ""}]):
        role = row["role"]
        narration = narration + 1 if role == "narration" else 0
        unnamed = role == "dialogue" and not speakers[index]
        tag = " ".join(_QUOTE.sub(" ", row["text"]).split()).strip(" ,;:—–.!?") if unnamed else ""
        over = (
            role not in ("dialogue", "narration") or narration > 1
            or (role == "narration" and len(row["text"].split()) > _BEAT_WORDS)
            or not _PRONOUN_TAG.fullmatch(tag)
        )
        if not over and role == "dialogue":
            run.append(index)
        elif not over:
            beats.append(row["text"])
        if over or row.get("pause_after_ms", 0) >= _SCENE_END_MS:
            _fill_exchange(rows, run, " ".join(beats), speakers)
            run, beats = [], []
    return speakers


def carried_styles(rows: list[dict], speakers: list[str | None]) -> list[str]:
    """Each row's style, with a speaker's mood fading over their next uncued line in the scene."""
    moods: dict[str, str] = {}
    narration = 0
    styles = []
    for row, speaker in zip(rows, speakers):
        style, role = row["style"], row["role"]
        who = (speaker or "").casefold()
        narration = narration + 1 if role == "narration" else 0
        if role == "dialogue" and style != "neutral":
            if who:
                moods[who] = _FADE[style]
            else:
                moods.clear()  # someone new is upset, and we cannot tell who
        elif role == "dialogue":
            style = moods.pop(who, style)
        styles.append(style)
        if role not in ("dialogue", "narration") or narration > 1 or row.get("pause_after_ms", 0) >= _SCENE_END_MS:
            moods.clear()
    return styles


def _paragraphs(chunks: list) -> list[range]:
    ends = [i + 1 for i, chunk in enumerate(chunks) if chunk.paragraph_end or i == len(chunks) - 1]
    return [range(start, end) for start, end in zip([0, *ends], ends)]


def _carry_over_chunks(chunks: list, styles: list[str | None]) -> list[str | None]:
    """Apply :func:`carried_styles` to planned chunks; only quoted speech takes a mood."""
    rows, groups = [], _paragraphs(chunks)
    for group in groups:
        text = " ".join(chunks[i].text for i in group)
        known = [s for i in group if (s := line_style(styles[i], chunks[i].text)) != "neutral"]
        rows.append({"text": text, "role": classify(text)[0], "style": known[0] if known else "neutral",
                     "pause_after_ms": _SCENE_END_MS if chunks[group[-1]].scene_end else 0})
    result = list(styles)
    for group, row, style in zip(groups, rows, carried_styles(rows, turn_speakers(rows))):
        if style == row["style"]:
            continue
        quotes = [match.span() for match in _QUOTE.finditer(row["text"])]
        offset = 0
        for i in group:
            stop = offset + len(chunks[i].text)
            if any(offset < right and stop > left for left, right in quotes):
                result[i] = style
            offset = stop + 1
    return result


def _foreign_styles(chunks: list, code: str) -> list[str | None]:
    """Each chunk's style in a language with its own rules. A chunk without a cue stays None."""
    from .narration_languages import analyse, compose

    styles: list[str | None] = [None] * len(chunks)
    for group in _paragraphs(chunks):
        texts = [compose(chunks[i].text) for i in group]
        _, style, spans = analyse(" ".join(texts).strip(), code)
        offset = 0
        for i, text in zip(group, texts):
            stop = offset + len(text)
            found = getattr(chunks[i], "dash_style", None)
            if found is None:  # not dash dialogue from the book: read the chunk text itself
                speaks = style != "neutral" and any(offset < right and stop > left for left, right in spans)
                found = style if speaks else ""
            if found:
                styles[i] = found
            elif getattr(chunks[i], "region", "") in _GENTLE_REGIONS:
                styles[i] = "soft"
            offset = stop + 1
    return styles


def chunk_styles(chunks: list, continuity: bool = False, language: str | None = "English") -> list[str | None]:
    """Styles for chunks of an unreviewed chapter. None lets the engine read the rules from the text.

    Speakers are only named in English, so mood does not carry over in other languages.
    """
    if code := cue_code(language):
        return _foreign_styles(chunks, code)
    styles = dialogue_styles([c.text for c in chunks], [c.paragraph_end for c in chunks])
    styles = [
        "soft" if getattr(chunk, "region", "") in _GENTLE_REGIONS
        and line_style(style, chunk.text) == "neutral" else style
        for style, chunk in zip(styles, chunks)
    ]
    return _carry_over_chunks(chunks, styles) if continuity else styles
