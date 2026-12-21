"""Map dialogue delivery cues to backend-specific synthesis controls."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from collections.abc import Iterator

from .narration_rules import classify

_STYLE: ContextVar[str | None] = ContextVar("narration_delivery", default=None)


@contextmanager
def delivery_scope(style: str) -> Iterator[None]:
    """Keep one split line's direction through synthesis and verification retries."""
    token = _STYLE.set(style)
    try:
        yield
    finally:
        _STYLE.reset(token)


# IndexTTS order: happy, angry, sad, afraid, disgusted, melancholic, surprised, calm.
_EMOTIONS = {
    "soft": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.35),
    "tense": (0.0, 0.18, 0.0, 0.14, 0.0, 0.0, 0.0, 0.0),
    "projected": (0.0, 0.22, 0.0, 0.0, 0.0, 0.0, 0.18, 0.0),
}

_QWEN_DIRECTIONS = {
    "soft": "Use a softer delivery while keeping the same speaker.",
    "tense": "Use a restrained, tense delivery while keeping the same speaker.",
    "projected": "Project the voice more strongly while keeping the same speaker.",
}


def _dialogue_style(text: str) -> str:
    inherited = _STYLE.get()
    if inherited == "neutral":
        return "neutral"
    if inherited is not None and inherited in _EMOTIONS:
        return inherited
    role, style = classify(text)
    return style if role == "dialogue" else "neutral"


def index_emotion(text: str) -> list[float] | None:
    """Return a fresh emotion vector for dialogue with a delivery cue."""
    vector = _EMOTIONS.get(_dialogue_style(text))
    return list(vector) if vector is not None else None


def qwen_instructions(texts: list[str], base: str) -> list[str]:
    """Return one delivery instruction per text in synthesis order."""
    prefix = f"{base} " if base else ""
    instructions = []
    for text in texts:
        direction = _QWEN_DIRECTIONS.get(_dialogue_style(text))
        instructions.append(prefix + direction if direction is not None else base)
    return instructions
