"""Map dialogue delivery cues to IndexTTS emotion vectors."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from collections.abc import Iterator

from .narration_rules import classify

_STYLE: ContextVar[str | None] = ContextVar("index_delivery", default=None)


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


def index_emotion(text: str) -> list[float] | None:
    """Return a fresh emotion vector for dialogue with a delivery cue."""
    inherited = _STYLE.get()
    if inherited in _EMOTIONS:
        return list(_EMOTIONS[inherited])
    role, style = classify(text)
    if role != "dialogue":
        return None

    vector = _EMOTIONS.get(style)
    return list(vector) if vector is not None else None
