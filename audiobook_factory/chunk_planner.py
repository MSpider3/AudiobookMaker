"""
audiobook_factory/chunk_planner.py
===================================
Turns a chapter's text into the list of chunks sent to the TTS model.

A chunk is what one TTS call speaks. How the text is cut decides how the
narration sounds:

* One sentence per call gives the model no context, so every sentence starts
  with the same reset intonation and very short lines ("Yes.") clone badly.
  Consecutive sentences of a paragraph are therefore packed into one chunk up
  to ``max_len`` characters.
* A dialogue tag split from its quote (``"No!" he cried.``) is read as two
  unrelated utterances, so a fragment that starts in lower case is re-joined
  to the sentence before it.
* The silence after a chunk depends on what follows: the sentence pause inside
  a paragraph, the longer paragraph pause at its end.
* ``max_len`` is a character count calibrated on Latin text (399 characters is
  about 25 seconds of speech). A Chinese character is a whole syllable, so the
  same count would be over a minute of audio in one TTS call; the limit is
  scaled down by how long the script takes to say.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace

from audiobook_factory.text_processing import smart_sentence_splitter

_CLOSING_QUOTES: str = "\"'”’)]"

# Speaking time of one character relative to a Latin letter.
_HAN_WEIGHT: float = 3.0
_KANA_WEIGHT: float = 1.5
_HANGUL_WEIGHT: float = 2.2
_MIN_CHAR_LIMIT: int = 40  # never cut finer than a short sentence


def _char_weight(char: str) -> float:
    """How long *char* takes to say, relative to a Latin letter."""
    code = ord(char)
    if 0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF or 0xF900 <= code <= 0xFAFF or code >= 0x20000:
        return _HAN_WEIGHT
    if 0x3040 <= code <= 0x30FF or 0x31F0 <= code <= 0x31FF:
        return _KANA_WEIGHT
    if 0xAC00 <= code <= 0xD7A3 or 0x1100 <= code <= 0x11FF or 0x3130 <= code <= 0x318F:
        return _HANGUL_WEIGHT
    return 1.0


def _is_spaceless(char: str) -> bool:
    """True for characters of scripts written without spaces between words."""
    code = ord(char)
    return (
        0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF or 0xF900 <= code <= 0xFAFF
        or 0x3040 <= code <= 0x30FF          # hiragana, katakana
        or 0x3000 <= code <= 0x303F          # CJK punctuation
        or 0xFF00 <= code <= 0xFFEF          # full-width forms
        or code >= 0x20000
    )


def char_limit(text: str, max_len: int) -> int:
    """``max_len`` adjusted for how long the script of *text* takes to say.

    Parameters
    ----------
    text : str
        The text about to be cut into chunks.
    max_len : int
        Chunk limit in characters of Latin text.

    Returns
    -------
    int
        Character limit that gives chunks of about the same spoken length:
        ``max_len`` for Latin, Cyrillic or Devanagari text, about a third of
        it for Chinese, between the two for Japanese and Korean.
    """
    max_len = max(1, int(max_len))
    counted = [char for char in text if not char.isspace()]
    if not counted:
        return max_len
    weight = sum(_char_weight(char) for char in counted) / len(counted)
    if weight <= 1.05:
        return max_len
    return max(min(_MIN_CHAR_LIMIT, max_len), int(max_len / weight))


def _chunk(text: str, max_len: int) -> list[str]:
    """Split a long string at sentence boundaries to stay under max_len.

    ``max_len`` counts Latin characters; the limit is lowered for scripts
    that take longer to say per character (Chinese, Japanese, Korean).
    """
    limit = char_limit(text, max_len)
    if len(text) <= limit:
        return [text]
    return smart_sentence_splitter(text, limit)


_BOUNDARY_MARKS: str = "\"'“”‘’()[]"


def _edge_char(text: str, last: bool) -> str:
    """The first or last character of *text* that is not a quote or bracket."""
    for char in (reversed(text) if last else text):
        if char not in _BOUNDARY_MARKS and not char.isspace():
            return char
    return ""


def join_sentences(sentences: tuple[str, ...] | list[str]) -> str:
    """Joins sentences into chunk text: no space where the script uses none.

    The script is judged by the text on either side of the join, looking
    past quotes: straight quotes are used in Chinese text too.
    """
    text = ""
    for sentence in sentences:
        if not sentence:
            continue
        before, after = _edge_char(text, last=True), _edge_char(sentence, last=False)
        spaceless = (before and _is_spaceless(before)) or (after and _is_spaceless(after))
        if text and not spaceless:
            text += " "
        text += sentence
    return text


@dataclass(frozen=True)
class SpeechChunk:
    """One TTS call.

    Attributes
    ----------
    text : str
        Text spoken by this call (at most ``max_len`` characters).
    pause_after : float
        Seconds of silence inserted after the chunk's audio.
    sentences : tuple[str, ...]
        The sentences packed into ``text``, in order; used to give subtitles
        sentence-level timing inside a multi-sentence chunk.
    paragraph_end : bool
        True when this chunk closes a paragraph.
    scene_end : bool
        True when a scene break follows; set with narration pacing on or off.
    """

    text: str
    pause_after: float
    sentences: tuple[str, ...] = field(default_factory=tuple)
    paragraph_end: bool = False
    emphasis: tuple[tuple[int, int], ...] = ()
    region: str = ""
    scene_end: bool = False
    # Set only for dash dialogue: the style of a chunk that holds speech, "" for any other of its chunks.
    dash_style: str | None = None


def _dash_readings(text: str, cues: dict | None, source_text: str | None, language: str) -> dict[str, tuple]:
    """``{paragraph: (style, speech ranges)}`` for the paragraphs *cues* show to be dash dialogue."""
    if not any(len(cue) > 3 for cue in (cues or {}).values()):
        return {}
    from audiobook_factory.narration_alignment import align_cues
    from audiobook_factory.narration_languages import dash_reading
    from audiobook_factory.narration_plan import plan

    paragraphs = [row["text"] for row in plan(text)]
    if source_text is not None and source_text != text:
        cues = align_cues(source_text, paragraphs, cues)
    counts = Counter(paragraphs)
    return {p: reading for p in paragraphs
            if counts[p] == 1 and (reading := dash_reading(cues.get(p), language))}


def _speech_styles(paragraph: str, groups: list, reading: tuple) -> list[str]:
    """*reading*'s style for each group of sentences that holds speech, "" for the rest."""
    from audiobook_factory.narration_alignment import remap_spans

    style, ranges = reading
    packed = join_sentences([join_sentences(group) for group in groups])
    ranges = remap_spans(paragraph, packed, ranges)
    result, offset = [], 0
    for group in groups:
        spoken = join_sentences(group)
        start = packed.find(spoken, offset)
        if start >= 0:
            offset = start + len(spoken)
        speaks = start >= 0 and any(a < offset and b > start for a, b in ranges)
        result.append(style if speaks and style != "neutral" else "")
    return result


def _scene_ends(paragraphs: list[str], cues: dict | None, source_text: str | None, text: str) -> list[bool]:
    """Per paragraph, whether a star divider or an extracted scene cue follows it."""
    from audiobook_factory.narration_rules import classify

    stripped = [paragraph.strip() for paragraph in paragraphs]
    spoken = [p for p in stripped if p and classify(p)[0] != "scene_break"]
    if cues and source_text is not None and source_text != text:
        from audiobook_factory.narration_alignment import align_cues

        cues = align_cues(source_text, spoken, cues)
    counts = Counter(spoken)
    ends = [False] * len(paragraphs)
    previous = None
    for index, paragraph in enumerate(stripped):
        if not paragraph:
            continue
        if classify(paragraph)[0] == "scene_break":
            if previous is not None:
                ends[previous] = True
            continue
        if cues and previous is not None:
            before = stripped[previous]
            if counts[before] == 1 and before in cues and cues[before][0] == paragraph:
                ends[previous] = True
        previous = index
    return ends


def _rejoin_dialogue_tags(sentences: list[str], max_len: int) -> list[str]:
    """Merges a lower-case continuation into the sentence it belongs to.

    ``['"No!"', 'he cried.']`` becomes ``['"No!" he cried.']``. Only applies
    when the previous piece ends in a closing quote/bracket, which is what a
    sentence tokenizer leaves behind when it splits after quoted punctuation.
    """
    merged: list[str] = []
    for sentence in sentences:
        previous = merged[-1] if merged else ""
        if (
            previous
            and sentence[:1].islower()
            and previous[-1:] in _CLOSING_QUOTES
            and len(previous) + 1 + len(sentence) <= max_len
        ):
            merged[-1] = f"{previous} {sentence}"
        else:
            merged.append(sentence)
    return merged


def _pack(sentences: list[str], max_len: int) -> list[tuple[str, ...]]:
    """Greedily groups consecutive sentences into runs of at most ``max_len`` chars."""
    groups: list[tuple[str, ...]] = []
    current: list[str] = []
    current_len = 0
    for sentence in sentences:
        added = len(sentence) + (1 if current else 0)
        if current and current_len + added > max_len:
            groups.append(tuple(current))
            current, current_len = [], 0
            added = len(sentence)
        current.append(sentence)
        current_len += added
    if current:
        groups.append(tuple(current))
    return groups


def plan_chunks(
    text: str,
    sentences: list[str] | None,
    max_len: int,
    pause: float,
    para_pause: float,
    pack_sentences: bool = True,
    narration_pacing: bool = False,
    narration_cues: dict[str, tuple[str, list[tuple[int, int]]]] | None = None,
    source_text: str | None = None,
    language: str = "English",
) -> list[SpeechChunk]:
    """Plans the TTS chunks for one chapter.

    Parameters
    ----------
    text : str
        Chapter text with paragraphs separated by blank lines. When empty,
        ``sentences`` is used instead and treated as a single paragraph.
    sentences : list[str] | None
        Pre-split sentences, used only when ``text`` is empty.
    max_len : int
        Maximum characters per chunk of Latin text; scaled down for scripts
        that take longer to say per character (see :func:`char_limit`).
    pause : float
        Silence after a chunk inside a paragraph, in seconds.
    para_pause : float
        Silence after the last chunk of a paragraph, in seconds.
    pack_sentences : bool
        Pack consecutive sentences of a paragraph into one chunk. When False
        every sentence is its own chunk.

    narration_pacing : bool
        Use scene, heading and dialogue gaps on structured text.
    narration_cues : dict, optional
        Extracted scene transitions and paragraph-relative emphasis spans.
    source_text : str, optional
        Chapter before pronunciation and speech normalization.
    language : str
        Book language, for the dialogue rules of narration pacing and dash dialogue.

    Returns
    -------
    list[SpeechChunk]
        Chunks in reading order. The last chunk of the chapter keeps the
        sentence pause so the chapter does not end on a long silence.
    """
    max_len = max(1, int(max_len))
    # Each paragraph with the limit that suits its script.
    counts: Counter[str] = Counter()
    regions: dict[str, str] = {}
    paragraphs: list[tuple[list[str], int, float, str, bool]] = []
    dashed = _dash_readings(text or "", narration_cues, source_text, language)

    if text and text.strip():
        if narration_pacing:
            from audiobook_factory.narration_plan import plan
            from audiobook_factory.narration_timing import region_gaps

            rows = plan(text, language)
            if narration_cues and source_text is not None and source_text != text:
                from audiobook_factory.narration_alignment import align_cues

                narration_cues = align_cues(source_text, [row["text"] for row in rows], narration_cues)
            if dashed:
                rows = plan(text, language, narration_cues)
            if narration_cues:
                counts = Counter(row["text"] for row in rows)
                for row, following in zip(rows, rows[1:]):
                    key = row["text"]
                    if counts[key] == 1 and key in narration_cues and narration_cues[key][0] == following["text"]:
                        row["pause_after_ms"] = 2000
                for row in rows:
                    cue = narration_cues.get(row["text"], ())
                    if counts[row["text"]] == 1 and len(cue) > 2 and cue[2]:
                        row["region"] = cue[2]
                        regions[row["text"]] = cue[2]
                region_gaps(rows)
            blocks = ((row["text"], row["pause_after_ms"] / 1000, row["pause_after_ms"] >= 2000) for row in rows)
        else:
            raw = text.split("\n\n")
            ends = _scene_ends(raw, narration_cues, source_text, text)
            blocks = ((paragraph, para_pause, end) for paragraph, end in zip(raw, ends))
        for paragraph, gap, scene_end in blocks:
            limit = char_limit(paragraph, max_len)
            pieces = smart_sentence_splitter(paragraph, limit)
            if pieces:
                paragraphs.append((pieces, limit, gap, paragraph, scene_end))
    else:
        # No paragraph structure survives in a flat sentence list, so it is
        # read as one paragraph rather than pausing long after every line.
        flat: list[str] = []
        limit = char_limit(" ".join(sentences or []), max_len)
        for sentence in sentences or []:
            if sentence and sentence.strip():
                flat.extend(smart_sentence_splitter(sentence, limit))
        if flat:
            paragraphs.append((flat, limit, para_pause, "", False))

    chunks: list[SpeechChunk] = []
    for pieces, limit, gap, paragraph, scene_end in paragraphs:
        offset = 0
        spans = ()
        region = regions.get(paragraph, "")
        if narration_pacing and narration_cues and paragraph in narration_cues and counts[paragraph] == 1:
            spans = narration_cues[paragraph][1]
        pieces = _rejoin_dialogue_tags(pieces, limit)
        groups = _pack(pieces, limit) if pack_sentences else [(p,) for p in pieces]
        reading = dashed.get(paragraph.strip())
        speech = _speech_styles(paragraph.strip(), groups, reading) if reading else [None] * len(groups)
        if spans:
            packed = join_sentences([join_sentences(group) for group in groups])
            if packed != paragraph:
                from audiobook_factory.narration_alignment import remap_spans

                spans = remap_spans(paragraph, packed, spans)
                paragraph = packed
        for position, group in enumerate(groups):
            last = position == len(groups) - 1
            spoken = join_sentences(group)
            emphasis = ()
            if spans:
                start = paragraph.find(spoken, offset)
                if start < 0:
                    spans = ()
                else:
                    offset = start + len(spoken)
                    emphasis = tuple((max(a, start) - start, min(b, offset) - start)
                                     for a, b in spans if a < offset and b > start)
            chunks.append(SpeechChunk(
                text=spoken,
                emphasis=emphasis,
                region=region,
                pause_after=float(gap if last else pause),
                sentences=group,
                paragraph_end=last,
                scene_end=last and scene_end,
                dash_style=speech[position],
            ))

    if chunks:
        final = chunks[-1]
        chunks[-1] = replace(final, pause_after=float(pause))
    return chunks
