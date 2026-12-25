"""Map dialogue delivery cues to backend-specific synthesis controls."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from collections.abc import Iterable, Iterator, Sequence

from .narration_rules import classify

# A style, or a style with the words to stress: ``("neutral", ["second"])``.
Direction = str | tuple[str | None, list[str]]

_DIRECTIONS: ContextVar[Direction | dict[str, Direction] | None] = ContextVar("narration_delivery", default=None)
_MAX_STRESSED_WORDS = 3
_MAX_STRESSES = 3


@contextmanager
def delivery_scope(directions: Direction | dict[str, Direction] | None) -> Iterator[None]:
    """Direct every line spoken inside, or each line of a batch by its text, through retries."""
    token = _DIRECTIONS.set(directions)
    try:
        yield
    finally:
        _DIRECTIONS.reset(token)


def current_directions() -> Direction | dict[str, Direction] | None:
    """Return the active scope, so an engine in another process can enter it too."""
    return _DIRECTIONS.get()


def emphasis_words(text: str, spans: Iterable[Sequence[int]]) -> list[str]:
    """Return short stressed phrases. Longer italics are thoughts, and capitalised ones are titles."""
    found = []
    for start, end in spans:
        phrase = text[start:end].strip(" \t\n.,;:!?—–-\"'“”‘’")
        words = phrase.split()
        if not 1 <= len(words) <= _MAX_STRESSED_WORDS or '"' in phrase:
            continue
        if len(words) > 1 and all(word[0].isupper() for word in words):
            continue
        if phrase not in found:
            found.append(phrase)
    return found[:_MAX_STRESSES]


def with_emphasis(style: str | None, text: str, spans: Iterable[Sequence[int]]) -> Direction | None:
    """Add stressed words to a style. A line without any keeps its plain style and cache key."""
    words = emphasis_words(text, spans)
    return (style, words) if words else style


# IndexTTS order: happy, angry, sad, afraid, disgusted, melancholic, surprised, calm.
_EMOTIONS = {
    "soft": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.35),
    "tense": (0.0, 0.18, 0.0, 0.14, 0.0, 0.0, 0.0, 0.0),
    "angry": (0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "projected": (0.0, 0.22, 0.0, 0.0, 0.0, 0.0, 0.18, 0.0),
}

_QWEN_DIRECTIONS = {
    "soft": "Use a softer delivery while keeping the same speaker.",
    "tense": "Use a restrained, tense delivery while keeping the same speaker.",
    "angry": "Speak with open anger, sharp, clipped and forceful, while keeping the same speaker.",
    "projected": "Project the voice more strongly while keeping the same speaker.",
}


def line_style(style: str | None, text: str) -> str:
    """A known *style* as given; otherwise the one the rules read from dialogue in *text*."""
    if style == "neutral" or style in _EMOTIONS:
        return style
    role, style = classify(text)
    return style if role == "dialogue" else "neutral"


def _direction(text: str) -> tuple[str, list[str]]:
    """Return the style of one line and the words to stress in it."""
    scoped = _DIRECTIONS.get()
    if isinstance(scoped, dict):
        scoped = scoped.get(text)
    style, words = (scoped, []) if scoped is None or isinstance(scoped, str) else scoped
    return line_style(style, text), [word for word in words if word in text]


def index_emotion(text: str) -> list[float] | None:
    """Return a fresh emotion vector for dialogue with a delivery cue."""
    vector = _EMOTIONS.get(_direction(text)[0])
    return list(vector) if vector is not None else None


def qwen_instructions(texts: list[str], base: str) -> list[str]:
    """Return one delivery instruction per text in synthesis order."""
    instructions = []
    for text in texts:
        style, words = _direction(text)
        parts = [base, _QWEN_DIRECTIONS.get(style, "")]
        if words:
            parts.append("Put clear vocal stress on " + " and ".join(f'"{word}"' for word in words) + ".")
        instructions.append(" ".join(part for part in parts if part))
    return instructions
