"""Map dialogue delivery cues to backend-specific synthesis controls."""

from __future__ import annotations

import re
from contextlib import contextmanager
from contextvars import ContextVar
from collections.abc import Iterable, Iterator, Sequence

from .narration_rules import classify, cue_code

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
    # Upstream's own examples use 0.8; at 0.5 a listener heard no anger.
    "angry": (0.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "projected": (0.0, 0.22, 0.0, 0.0, 0.0, 0.0, 0.18, 0.0),
}

_QWEN_DIRECTIONS = {
    "soft": "Use a softer delivery while keeping the same speaker.",
    "tense": "Use a restrained, tense delivery while keeping the same speaker.",
    "angry": "Speak with open anger, sharp, clipped and forceful, while keeping the same speaker.",
    "projected": "Project the voice more strongly while keeping the same speaker.",
}

# Documented tags; Fish also takes free-form ones. A style without a close match is read plainly.
_TAGS = {
    "fish": {"soft": "[low voice] ", "tense": "[tense] ", "angry": "[angry] ", "projected": "[loud] "},
    "higgs": {"soft": "<|prosody:expressive_low|>", "angry": "<|emotion:anger|>", "projected": "<|style:shouting|>"},
    # Kitten also documents [angry]; a listener heard no emotion from it, only a forced reading.
    "kitten": {"soft": "[tender] ", "tense": "[stern] "},
}
_STRESS = {"fish": "[emphasis] {}", "kitten": "((({})))"}

# A very small pace change on the engine's own speed control; a shout has no pace of its own.
_PACE = {"soft": 0.95, "tense": 1.04, "angry": 1.04}
# Numbers, not words, so they direct any language that has cue rules and that the engine speaks.
_LANGUAGE_FREE = frozenset({"indextts", "chatterbox", "kokoro", "f5tts"})
_LANGUAGE_NAMES = {"es": "Spanish", "fr": "French", "de": "German", "it": "Italian", "pt": "Portuguese"}
# Engines that take a line's style beside its text. A missing style is read plainly.
_CONTROLS = {
    # Breeze "voice direction" reads the same kind of written instruction as Qwen.
    "breeze": _QWEN_DIRECTIONS,
    # Upstream: more exaggeration for drama, with a lower cfg_weight to keep the pace. 0.5 / 0.5 is neutral.
    "chatterbox": {"soft": {"exaggeration": 0.4}, "tense": {"exaggeration": 0.6, "cfg_weight": 0.4},
                   "angry": {"exaggeration": 0.7, "cfg_weight": 0.3},
                   "projected": {"exaggeration": 0.65, "cfg_weight": 0.35}},
    # VoxCPM2 "controllable cloning": a leading parenthesis steers the delivery and is not spoken.
    "voxcpm": {"soft": "(softer, quieter voice)", "tense": "(tense, restrained tone)",
               "angry": "(angry, firm tone)", "projected": "(louder, projected voice)"},
    "f5tts": _PACE,
    "kokoro": _PACE,
}


def uses_tags(engine: str, language: str | None) -> bool:
    """Whether *engine* takes delivery tags in its text. The tags are English."""
    return engine in _TAGS and _english(language)


def takes_style(engine: str, language: str | None) -> bool:
    """Whether *engine* can read a line's style, as a tag, setting or emotion vector, in this language.

    Written instructions and tags stay English: neither Fish nor Higgs documents its tags for
    other languages (docs.fish.audio/developer-guide/core-features/emotions,
    docs.boson.ai/models/higgs-tts/languages; both only say speech is multilingual).
    """
    if engine not in _TAGS and engine not in _CONTROLS and engine != "indextts":
        return False
    if _english(language):
        return True
    code = cue_code(language)
    if engine not in _LANGUAGE_FREE or code is None:
        return False
    from .tts_providers.registry import provider_info

    return _LANGUAGE_NAMES[code] in provider_info(engine).languages


def _english(language: str | None) -> bool:
    return (language or "english").strip().lower() in ("english", "en")


def line_control(engine: str, language: str | None, text: str) -> str | float | dict | None:
    """What *engine* is given beside *text* to read it in its style, or None to read it as usual."""
    if engine not in _CONTROLS or not takes_style(engine, language):
        return None
    control = _CONTROLS[engine].get(direction(text, language)[0])
    return dict(control) if isinstance(control, dict) else control


def needs_no_transcript(engine: str, transcript: str | None) -> bool:
    """False when the narrator's transcript rules out a style: VoxCPM2 would read the parenthesis aloud."""
    # Only the configured text counts: a book run hands the engine the clip as bytes, without its .txt.
    return engine != "voxcpm" or not (transcript or "").strip()


def stresses_words(engine: str) -> bool:
    """Whether *engine* documents a way to stress one word. Qwen ignored a written request for it."""
    return engine in _STRESS


def direction_option(engine: str) -> str | None:
    """The ``tts_options`` key that turns on *engine*'s own per-line delivery, or None."""
    if engine == "indextts":
        return "emotion_mode"
    return "dialogue_delivery" if engine == "qwen" or engine in _TAGS or engine in _CONTROLS else None


def _can_direct(engine: str, model: str | None, language: str | None) -> bool:
    """Whether this checkpoint and book language can be directed."""
    from .tts_providers.registry import provider_info

    if direction_option(engine) is None:
        return False
    info = provider_info(engine)
    model = model if model in info.models else info.default_model
    if engine == "qwen":
        from .tts_providers.qwen_provider import supports_dialogue_direction
        return supports_dialogue_direction(model, language or "English")
    if engine == "kitten" and model != info.default_model:
        return False
    return takes_style(engine, language)


def mode_tts_options(settings: dict, directed: bool) -> tuple[dict, str | None]:
    """``tts_options`` for a reading style, and a sentence when its delivery part is not applied.

    *settings* holds AudiobookConfig field names. A new dict is returned; the
    user's other options, and an emotion source they chose, are kept.
    """
    from .tts_providers.registry import canonical_name

    engine = canonical_name(settings.get("tts_provider_name") or "qwen")
    options = dict(settings.get("tts_options") or {})
    key = direction_option(engine)
    if not directed:
        if key and options.get(key) == "directed":
            del options[key]
        return options, None
    if not (_can_direct(engine, settings.get("tts_model_name"), settings.get("language"))
            and needs_no_transcript(engine, settings.get("voice_transcript"))):
        return options, ("This engine, model or book language has no delivery of its own for single lines; "
                         "the rest of the reading style still applies.")
    current = options.get(key) or ""
    own = current not in ("", "off", "auto", "directed")
    if engine == "indextts" and current in ("", "auto"):
        # "auto" already follows a description, vector or clip the user gave.
        own = any((settings.get("tts_instruct"), options.get("emo_vector"), options.get("emo_audio_prompt")))
    if own:
        return options, "Your own emotion setting for this engine is kept."
    return {**options, key: "directed"}, None


def tagged_line(engine: str, text: str, spoken: str) -> str:
    """Add the tags for the line *text* to *spoken*, what the engine will read of it."""
    style, words = direction(text)
    for word in words if engine in _STRESS else ():
        pattern = re.compile(rf"(?<!\w){re.escape(word)}(?!\w)")
        # A word said twice stays plain: the wrong one could be stressed.
        if len(pattern.findall(spoken)) == 1:
            spoken = pattern.sub(lambda m: _STRESS[engine].format(m[0]), spoken)
    return _TAGS[engine].get(style, "") + spoken


def line_style(style: str | None, text: str, language: str | None = "English") -> str:
    """A known *style* as given; otherwise the one the rules read from dialogue in *text*."""
    if style == "neutral" or style in _EMOTIONS:
        return style
    role, style = classify(text, language)
    return style if role == "dialogue" else "neutral"


def direction(text: str, language: str | None = "English") -> tuple[str, list[str]]:
    """Return the style of one line and the words to stress in it."""
    scoped = _DIRECTIONS.get()
    if isinstance(scoped, dict):
        scoped = scoped.get(text)
    style, words = (scoped, []) if scoped is None or isinstance(scoped, str) else scoped
    return line_style(style, text, language), [word for word in words if word in text]


def index_emotion(text: str, language: str | None = "English") -> list[float] | None:
    """Return a fresh emotion vector for dialogue with a delivery cue."""
    vector = _EMOTIONS.get(direction(text, language)[0])
    return list(vector) if vector is not None else None


def qwen_instructions(texts: list[str], base: str) -> list[str]:
    """Return one delivery instruction per text in synthesis order."""
    instructions = []
    for text in texts:
        parts = [base, _QWEN_DIRECTIONS.get(direction(text)[0], "")]
        instructions.append(" ".join(part for part in parts if part))
    return instructions
