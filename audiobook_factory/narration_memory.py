"""Track explicit dialogue speakers and reviewed as-of story context."""

from __future__ import annotations

import re
from collections.abc import Collection
from dataclasses import dataclass, field

from .narration_rules import _ATTRIBUTION, _MANNER, _QUOTE, _TITLES, STYLES

_SPEAKER: re.Pattern[str] = re.compile(r"[^\W\d_][\w .'’\-]{0,39}")
_MAX_SPEAKERS: int = 64
_MAX_NOTES_PER_SCOPE: int = 4
_MAX_NOTE_LENGTH: int = 240
_NAME: str = r"[^\W\d_]+(?:[-'’][^\W\d_]+)*"
_NAME_RUN: str = (
    rf"(?:(?:{'|'.join(_TITLES)})\. )?{_NAME}(?: {_NAME}){{0,2}}"
)
_TAG: re.Pattern[str] = re.compile(
    rf"(?P<name_first>{_NAME_RUN}) (?i:{_ATTRIBUTION.pattern})"
    rf"|(?i:{_ATTRIBUTION.pattern}) (?P<verb_first>{_NAME_RUN})"
)
_OPENERS: re.Pattern[str] = re.compile(
    r"^(?:(?:and|but|so|then|when|as|while|after|before|finally|yet|now|later|suddenly|"
    r"soon|once|instead|still|again|also|however|meanwhile|eventually|perhaps|only|just) )+",
    re.IGNORECASE,
)
_NON_NAMES: frozenset[str] = frozenset({
    "i", "he", "she", "it", "we", "you", "they", "someone", "somebody",
    "anyone", "anybody", "everyone", "everybody", "nobody", "no one", "both",
    "all", "one", "another", "the", "a", "an",
})


def _is_style(value: object) -> bool:
    return isinstance(value, str) and value in STYLES


def _is_speaker(value: object) -> bool:
    return (
        isinstance(value, str)
        and value == value.strip()
        and _SPEAKER.fullmatch(value) is not None
    )


def _remember(memory: dict[str, str], speaker: str, style: str) -> None:
    existing = next((name for name in memory if name.casefold() == speaker.casefold()), speaker)
    memory.pop(existing, None)
    memory[existing] = style
    if len(memory) > _MAX_SPEAKERS:
        del memory[next(iter(memory))]


def infer_speaker(text: str, known: Collection[str] = ()) -> str | None:
    """Return an explicit name beside one English quotation, if unambiguous.

    A "the Captain" style tag is only accepted when `known` (casefolded
    character names and aliases) contains it, with or without "the".
    """
    paragraph = " ".join(text.split())
    quotes = list(_QUOTE.finditer(paragraph))
    if len(quotes) != 1:
        return None
    quote = quotes[0]
    before = paragraph[:quote.start()].rstrip()
    after = paragraph[quote.end():].strip(" ,;:—–.!?")
    if before and not before.endswith((",", ":")):
        return None
    names = []
    for tag in (before.rstrip(" ,:"), after):
        if not tag:
            continue
        match = _TAG.fullmatch(_MANNER.sub("", tag))
        if match is None:
            return None
        name = _OPENERS.sub("", match["name_first"] or match["verb_first"])
        if name.startswith("the "):
            name = next((n for n in (name, name[4:]) if n.casefold() in known), None)
            if name is None:
                return None
        if (
            not _is_speaker(name)
            or name.casefold() in _NON_NAMES
            or not all(word[0].isupper() for word in name.removeprefix("the ").split())
        ):
            return None
        names.append(name)
    if names and all(name.casefold() == names[0].casefold() for name in names):
        return names[0]
    return None


def _chapter_entries(data: object) -> dict[int, dict]:
    if not isinstance(data, dict):
        raise ValueError("chapter memory sections must be JSON objects")
    chapters = {}
    for number, entries in data.items():
        if (
            not isinstance(number, str) or not number.isascii() or not number.isdecimal()
            or int(number) < 1 or number != str(int(number))
            or not isinstance(entries, dict)
        ):
            raise ValueError("chapter memory requires positive chapter numbers and JSON objects")
        chapters[int(number)] = entries
    return chapters


def _canonical_name(speaker: str, aliases: dict[str, str]) -> str:
    visited: set[str] = set()
    while (key := speaker.casefold()) in aliases:
        target = aliases[key]
        if target.casefold() == key:
            return target
        if key in visited:
            raise ValueError("chapter memory contains a circular alias")
        visited.add(key)
        speaker = target
    return speaker


@dataclass
class ChapterMemory:
    """Store chapter observations and reviewed preferences, aliases, and notes."""

    chapters: dict[int, dict[str, str]] = field(default_factory=dict)
    aliases: dict[int, dict[str, str]] = field(default_factory=dict)
    preferences: dict[int, dict[str, str]] = field(default_factory=dict)
    notes: dict[int, dict[str, list[str]]] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> ChapterMemory:
        """Read the JSON representation and validate its contents."""
        if data.keys() - {"chapters", "aliases", "preferences", "notes"}:
            raise ValueError("chapter memory accepts chapters, aliases, preferences and notes")
        chapters = _chapter_entries(data.get("chapters", {}))
        aliases = _chapter_entries(data.get("aliases", {}))
        preferences = _chapter_entries(data.get("preferences", {}))
        notes = _chapter_entries(data.get("notes", {}))
        for section in (chapters, preferences):
            for entries in section.values():
                if any(not _is_speaker(name) or not _is_style(style) for name, style in entries.items()):
                    raise ValueError("chapter memory contains an invalid speaker style")
        for entries in aliases.values():
            if any(not _is_speaker(name) or not _is_speaker(target) for name, target in entries.items()):
                raise ValueError("chapter memory contains an invalid alias")
            if len({name.casefold() for name in entries}) != len(entries):
                raise ValueError("chapter memory contains duplicate aliases")
        for chapter, scopes in notes.items():
            for scope, entries in scopes.items():
                if scope != "chapter" and (
                    not isinstance(scope, str) or not scope.startswith(f"{chapter}:")
                    or len(scope) <= len(str(chapter)) + 1
                ):
                    raise ValueError("story notes require 'chapter' or a chapter-prefixed scene-start row ID")
                if (
                    not isinstance(entries, list)
                    or len(entries) > _MAX_NOTES_PER_SCOPE
                    or any(
                        not isinstance(note, str) or not note.strip() or len(note) > _MAX_NOTE_LENGTH
                        for note in entries
                    )
                ):
                    raise ValueError("each story note scope accepts up to four nonempty strings of 240 characters")
        return cls(chapters=chapters, aliases=aliases, preferences=preferences, notes=notes)

    def to_dict(self) -> dict[str, object]:
        """Return the serializable memory, preserving the legacy sections."""
        data: dict[str, object] = {"chapters": self.chapters, "aliases": self.aliases}
        if self.preferences:
            data["preferences"] = self.preferences
        if self.notes:
            data["notes"] = self.notes
        return data

    def before(self, chapter: int) -> tuple[dict[str, str], dict[str, str]]:
        """Return reviewed preferences and aliases effective in this chapter."""
        aliases = {
            alias.casefold(): name
            for number in sorted(self.aliases) if number <= chapter
            for alias, name in self.aliases[number].items()
        }
        aliases = {alias: _canonical_name(name, aliases) for alias, name in aliases.items()}
        preferences: dict[str, str] = {}
        for number in sorted(self.preferences):
            if number > chapter:
                break
            for speaker, style in self.preferences[number].items():
                _remember(preferences, aliases.get(speaker.casefold(), speaker), style)
        return preferences, aliases

    def prior_speakers(self, chapter: int, aliases: dict[str, str]) -> list[str]:
        """Return up to 16 recent names from earlier chapters without their styles."""
        names: dict[str, str] = {}
        for number in sorted(self.chapters, reverse=True):
            if number >= chapter:
                continue
            for speaker in reversed(self.chapters[number]):
                name = aliases.get(speaker.casefold(), speaker)
                names.setdefault(name.casefold(), name)
                if len(names) == 16:
                    return list(names.values())
        return list(names.values())

    def notes_for(self, chapter: int, scene_start: object) -> list[str]:
        """Return reviewed notes scoped to this chapter and active scene."""
        scopes = self.notes.get(chapter, {})
        if isinstance(scene_start, str) and scene_start.startswith(f"{chapter}:"):
            return scopes.get("chapter", []) + scopes.get(scene_start, [])
        return scopes.get("chapter", [])


def series_memory(data: object, volume: int) -> ChapterMemory:
    """Return one volume's memory, with earlier volumes' names and choices as chapter 0.

    Notes are not carried over, and later volumes are only validated.
    """
    if not isinstance(data, dict) or data.keys() != {"volumes"}:
        raise ValueError('series memory must be a JSON object like {"volumes": {"1": {...}}}')
    try:
        sections = _chapter_entries(data["volumes"])
    except ValueError:
        raise ValueError("series memory volumes require positive numbers and JSON objects") from None
    volumes = {}
    for number, section in sections.items():
        try:
            volumes[number] = ChapterMemory.from_dict(section)
        except ValueError as error:
            raise ValueError(f"series volume {number}: {error}") from None
    memory = volumes.get(volume, ChapterMemory())
    names: dict[str, str] = {}
    aliases: dict[str, str] = {}
    preferences: dict[str, str] = {}
    for number in sorted(number for number in volumes if number < volume):
        earlier = volumes[number]
        for chapter in sorted(earlier.aliases):
            aliases.update({alias.casefold(): name for alias, name in earlier.aliases[chapter].items()})
        # Names are resolved as of this volume, so a later re-pointed alias cannot move them.
        for source, carried in ((earlier.chapters, names), (earlier.preferences, preferences)):
            for chapter in sorted(source):
                for speaker, style in source[chapter].items():
                    _remember(carried, _canonical_name(speaker, aliases), style)
    for section, carried in (
        (memory.chapters, names), (memory.aliases, aliases), (memory.preferences, preferences),
    ):
        if carried:
            section[0] = carried
    return memory
