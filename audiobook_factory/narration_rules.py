"""Deterministic paragraph-level delivery cues; English here, other languages in ``narration_languages``."""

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
# The one list of speaking verbs. A style verb also says how the line is spoken.
_STYLE = {
    "whispered": "soft", "murmured": "soft", "muttered": "soft", "breathed": "soft", "sighed": "soft",
    "hissed": "tense", "begged": "tense", "pleaded": "tense", "sobbed": "tense", "stammered": "tense",
    "stuttered": "tense", "warned": "tense", "demanded": "tense", "urged": "tense", "sneered": "tense",
    "snapped": "angry", "growled": "angry", "snarled": "angry", "barked": "angry", "roared": "angry",
    "shouted": "projected", "yelled": "projected", "cried": "projected", "screamed": "projected",
    "bellowed": "projected", "called": "projected",
}
# Verbs that only say who spoke.
_PLAIN = (
    "said", "asked", "answered", "replied", "told", "added", "continued", "went on", "remarked",
    "explained", "observed", "noted", "agreed", "admitted", "announced", "repeated", "declared",
    "insisted", "suggested", "offered", "began", "finished", "wondered", "responded", "informed",
)
_ATTRIBUTION = re.compile(rf"\b({'|'.join((*_PLAIN, *_STYLE))})\b", re.IGNORECASE)
_PHRASES = {
    "angry": r"angrily|furiously|savagely|in a rage|through (?:gritted|clenched) teeth",
    "soft": r"softly|quietly|gently|in a (?:low|soft|quiet|small|hushed) voice|in a whisper"
            r"|under (?:his|her|their) breath",
    "tense": r"nervously|anxiously|urgently|tensely|fearfully|desperately",
    "projected": r"loudly|at the top of (?:his|her|their) (?:voice|lungs)",
}
_PHRASE = "|".join(f"(?P<{style}>{words})" for style, words in _PHRASES.items())
# A manner phrase right beside the verb: "angrily said", "said Ada softly".
_MANNER_BEFORE = re.compile(rf"\b(?:{_PHRASE})\s+$", re.IGNORECASE)
_MANNER_AFTER = re.compile(
    r"(?:\s+(?:he|she|they|him|her|them|the \w+|(?:to|at) \w+|(?-i:[A-Z])[\w'’-]*)){0,2}"
    rf"\s*,?\s*\b(?:{_PHRASE})(?=\s*(?:$|[,:—–]|(?:and|as|to)\b))",
    re.IGNORECASE,
)
_MANNER = re.compile(rf",?\s*\b(?:{_PHRASE})\b", re.IGNORECASE)
REGIONS = ("quote", "poem", "letter", "epigraph", "thought")
_NEGATION = re.compile(
    r"\b(?:not|never|no|hardly|barely)\b|n['’]t\b", re.IGNORECASE
)
# A verb taking an object is an action; one in a subordinate clause reports other speech.
_OBJECT = re.compile(r"\s+(?:a|an|his|their|its|my|your|our)\b", re.IGNORECASE)
_SUBORDINATE = re.compile(
    r"\b(?:as|why|when|while|because|how|if|that|after|before|until|what|which|who|where)\b[^,]*$",
    re.IGNORECASE,
)
STYLES = ("neutral", "soft", "tense", "angry", "projected")
# These verbs are also plain actions: "called her mother", "barked his shin", "breathed deeply".
_ACTION = re.compile(
    r"\s+(?:a|an|the|his|her|him|their|them|its|my|me|your|our|us|in|on|for|deeply)\b", re.IGNORECASE
)
_ALSO_ACTIONS = frozenset({"called", "breathed", "barked", "demanded", "sighed", "urged", "warned"})
_NOT_A_PERSON = re.compile(r"\b(?:dog|hound|wind|engine|sea|fire|crowd|thunder|gun|door)s?\s+$", re.IGNORECASE)
# "He roared with laughter" is not speech; "the man called Smith" is a name.
_WITH_GLEE = re.compile(r"\s+with\s+(?:\w+\s+)?(?:laughter|joy|delight|mirth)\b", re.IGNORECASE)
_NAMED_THING = re.compile(
    r"\b(?:man|boy|girl|woman|lady|child|person|fellow|place|town|village|house|ship|dog|one)\s+$",
    re.IGNORECASE,
)
_PROPER_NAME = re.compile(r"\s+[A-Z]")


def _is_action(clause: str, cue: re.Match[str]) -> bool:
    """Whether the verb is something done, or reports other speech, rather than this line."""
    verb, before = cue[0].lower(), clause[: cue.start()]
    if _SUBORDINATE.search(before):
        return True
    if verb == "snapped":
        return bool(_OBJECT.match(clause, cue.end()))
    if verb in ("roared", "screamed", "sobbed") and _WITH_GLEE.match(clause, cue.end()):
        return True
    if verb == "called" and _NAMED_THING.search(before) and _PROPER_NAME.match(clause, cue.end()):
        return True
    if verb not in _STYLE or verb in ("whispered", "murmured", "muttered", "shouted", "yelled", "cried"):
        return False
    return bool(_NOT_A_PERSON.search(before)
                or (verb in _ALSO_ACTIONS and _ACTION.match(clause, cue.end())))


def _cue_styles(clause: str) -> set[str]:
    """Styles named by the speaking verbs of one clause and the words beside them."""
    styles = set()
    for cue in _ATTRIBUTION.finditer(clause):
        if _is_action(clause, cue):
            continue
        styles.add(_STYLE.get(cue[0].lower()))
        for manner in (_MANNER_BEFORE.search(clause[: cue.start()]), _MANNER_AFTER.match(clause, cue.end())):
            if manner:
                styles.add(manner.lastgroup)
    return styles - {None}


_CUE_LANGUAGES: dict[str, str] = {
    name: code for code, names in {
        "es": ("es", "spa", "spanish"), "fr": ("fr", "fra", "fre", "french"), "de": ("de", "deu", "ger", "german"),
        "it": ("it", "ita", "italian"), "pt": ("pt", "por", "portuguese"),
    }.items() for name in names
}


def cue_code(language: str | None) -> str | None:
    """``es``, ``fr``, ``de``, ``it`` or ``pt`` for a book language with its own rules, else None."""
    return _CUE_LANGUAGES.get((language or "").strip().lower().split("-")[0])


def classify(text: str, language: str | None = "English") -> tuple[str, str]:
    """Return the role and delivery style of one paragraph.

    Languages without rules of their own are read by the English ones.
    """
    paragraph = text.strip()
    if _SCENE_BREAK.fullmatch(paragraph):
        return "scene_break", "neutral"
    if _CHAPTER.fullmatch(paragraph):
        return "title", "neutral"
    if code := cue_code(language):
        from .narration_languages import analyse, compose

        return analyse(compose(paragraph), code)[:2]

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
        if len(first_clause.split()) <= 8 and not _NEGATION.search(first_clause):
            styles |= _cue_styles(first_clause)
    if styles == {"angry", "projected"}:  # "shouted angrily" is anger, out loud
        styles = {"angry"}
    if len(styles) == 1:
        return "dialogue", styles.pop()
    return "dialogue", "neutral"
