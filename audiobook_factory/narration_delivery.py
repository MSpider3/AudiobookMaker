"""Map dialogue delivery cues to IndexTTS emotion vectors."""

from __future__ import annotations

from .narration_rules import classify


# IndexTTS order: happy, angry, sad, afraid, disgusted, melancholic, surprised, calm.
_EMOTIONS = {
    "soft": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.35),
    "tense": (0.0, 0.18, 0.0, 0.14, 0.0, 0.0, 0.0, 0.0),
    "projected": (0.0, 0.22, 0.0, 0.0, 0.0, 0.0, 0.18, 0.0),
}


def index_emotion(text: str) -> list[float] | None:
    """Return a fresh emotion vector for dialogue with a delivery cue."""
    role, style = classify(text)
    if role != "dialogue":
        return None

    vector = _EMOTIONS.get(style)
    return list(vector) if vector is not None else None
