"""Resolve approved pronunciation entries and clear English senses for speech."""
from __future__ import annotations

import dataclasses
import json
import os
import re
from typing import TYPE_CHECKING

from .filename_sanitizer import _sanitize_base_name

if TYPE_CHECKING:
    from .config import AudiobookConfig

_SOURCE_PRIORITY: dict[str, int] = {"series": 3, "book": 2, "user": 2, "ai": 0}
_FROM_FILE: str = "series_file"  # marks a saved entry that came from the series file
_SUBJECT: str = r"\b(?:i|you|he|she|we|they)[ \t]+"
_MODAL: str = r"(?:will|can|could|should|must|may|might)[ \t]+"
_ENGLISH_RULES: tuple[tuple[str, str], ...] = (
    (_SUBJECT + _MODAL + r"(?P<term>lead)\b", "leed"),
    (r"\b(?:made|disc|disk|sheet|block|bar|piece)[ \t]+of[ \t]+(?P<term>lead)\b", "led"),
    (r"\btake[ \t]+the[ \t]+(?P<term>lead)\b", "leed"),
    (r"\b(?P<term>lead)(?=[ \t]+(?:pipe|pipes|poisoning)\b)", "led"),
    (_SUBJECT + _MODAL + r"(?P<term>read)\b", "reed"),
    (r"\byesterday[ \t]*,?[ \t]+" + _SUBJECT + r"(?P<term>read)\b", "red"),
    (_SUBJECT + r"(?P<term>read)(?=[ \t]+(?:the|a)[ \t]+(?:book|letter)[ \t]+yesterday\b)", "red"),
    (r"\b(?P<term>wind)(?=[ \t]+(?:the|a)[ \t]+(?:clock|watch)\b)", "wined"),
    (r"\bthe[ \t]+(?P<term>wind)(?=[ \t]+(?:blew|blows)\b)", "wind"),
)

# Extra two-way English words (``extended_pronunciation``). Only the sense an engine is likely
# to miss is respelled, mostly as a real word that sounds right. object, present, record and
# content differ only in stress, which no spelling moves reliably, so they are left alone.
_TO: str = r"\b(?:to|will|would|can|could|should|must|may|might|never|not|won['’]t|don['’]t|didn['’]t)[ \t]+"
_THEY: str = r"\b(?:i|he|she|we|they|it)[ \t]+"
_EXTENDED_RULES: tuple[tuple[str, str], ...] = (
    (r"\b(?:a|one|another)[ \t]+(?:single[ \t]+)?(?P<term>tear)(?=[ \t]+(?:rolled|ran|slid|slipped|fell"
     r"|trickled|escaped|welled|glistened|streaked)\b)", "tier"),
    (r"\b(?:shed|shedding|wiped[ \t]+away|brushed[ \t]+away|blinked[ \t]+back)[ \t]+(?:a|one|another)[ \t]+"
     r"(?:single[ \t]+)?(?P<term>tear)\b(?![ \t]+gas\b)", "tier"),
    (r"\b(?P<term>tear)(?=[ \t]+in[ \t]+(?:her|his|my)[ \t]+eyes?\b)", "tier"),
    (_TO + r"(?P<term>tear)(?=[ \t]+(?:(?:it|them|him|her|me|us)[ \t]+)?(?:apart|down|off|open"
     r"|in[ \t]+(?:two|half)|to[ \t]+(?:pieces|shreds))\b)", "tare"),
    (_TO + r"(?P<term>tear)(?=[ \t]+(?:(?:it|them|him|her|me|us)[ \t]+up\b|up[ \t]+(?:the|a|this|that|his|her)"
     r"[ \t]+(?:paper|page|letter|fabric|cloth|envelope|contract|map|note|floorboards)\b))", "tare"),
    (_TO + r"(?P<term>tear)(?=[ \t]+(?:the|a|this|that)[ \t]+(?:paper|page|letter|fabric|cloth|envelope)\b)", "tare"),
    (r"\bwear[ \t]+and[ \t]+(?P<term>tear)\b", "tare"),
    (r"\b(?:take|takes|took|taking)[ \t]+a[ \t]+(?P<term>bow)"
     r"(?=[ \t]*(?:[.!?]|$)|[ \t]+(?:to|before)[ \t]+the[ \t]+audience\b)", "bough"),
    (_TO + r"(?P<term>bow)(?=[ \t]+(?:to|before|down|low|deeply|politely)\b)", "bough"),
    (_TO + r"(?P<term>bow)(?=[ \t]+(?:his|her|their|my|your|our)[ \t]+heads?\b)", "bough"),
    (r"\b(?P<term>bow)(?=[ \t]+of[ \t]+the[ \t]+(?:ship|boat|vessel|canoe)\b)", "bough"),
    (r"\b(?:a|the|on|some|with|of|for|in|used|using|fired)[ \t]+(?P<term>live)(?=[ \t]+(?:music|broadcast|wire|ammunition"
     r"|audience|television|grenade|coverage|performance|bait)\b)", "lyve"),
    (r"(?:" + _TO + r"|\b(?:please|let[ \t]+me)[ \t]+)(?P<term>close)(?=[ \t]+(?:the|a|your|his|her|my|their"
     r"|its|that|this)[ \t]+(?:door|window|gate|lid|book|eyes|curtains?|shutters|shop|mouth|drawer|hatch)\b)", "cloze"),
    (r"\b(?:every|in|the|a|such)[ \t]+(?P<term>minute)(?=[ \t]+(?:detail|details|particles?|traces?"
     r"|quantity|quantities|amounts?|fragments?|cracks?)\b)", "mynewt"),
    (r"\b(?:had|has|have)[ \t]+(?P<term>wound)(?=[ \t]+(?:(?:the|her|his|its)[ \t]+(?:clock|watch|rope|scarf"
     r"|wire|thread|string)|around|round|up)\b)", "wownd"),
    (_THEY + r"(?P<term>wound)(?=[ \t]+(?:around|round|up|the[ \t]+(?:clock|watch|rope|scarf))\b)", "wownd"),
    (r"\b(?:path|road|river|stream|track|trail|staircase|stair)[ \t]+(?P<term>wound)\b", "wownd"),
    (r"\b(?:terrible|blazing|furious|flaming|almighty|awful|bitter)[ \t]+(?P<term>row)\b(?![ \t]+of\b)", "raow"),
    (r"\b(?:had|having|have)[ \t]+a[ \t]+(?P<term>row)(?=[ \t]+with\b)", "raow"),
    (r"\b(?P<term>sow)(?=[ \t]+and[ \t]+(?:her|the|its)[ \t]+(?:piglets|litter)\b)", "saow"),
    (r"\b(?:a|an|the)[ \t]+(?:old|fat|pregnant|nursing)[ \t]+(?P<term>sow)\b(?![ \t]+seeds?\b)", "saow"),
    (r"\b(?P<term>sow)(?=['’]s[ \t]+ear\b)", "saow"),
    (_THEY + r"(?P<term>dove)(?=[ \t]+(?:into|under|behind|off|through|headfirst|for[ \t]+(?:cover|the))\b)", "dohve"),
    (r"\b(?P<term>dove)(?=[ \t]+(?:headfirst|for[ \t]+cover)\b)", "dohve"),
    (r"\b(?:sea|striped|largemouth|smallmouth|freshwater)[ \t]+(?P<term>bass)\b"
     r"(?![ \t]+(?:guitar|line|drum|note|player)\b)", "bas"),
    (r"\b(?:caught|catch|catching|hooked|fishing[ \t]+for|grilled|fried)[ \t]+(?:(?:a|some)[ \t]+)?"
     r"(?P<term>bass)\b(?![ \t]+(?:guitar|line|drum|note|player)\b)", "bas"),
    (_TO + r"(?P<term>desert)(?=[ \t]+(?:him|her|them|us|me|you|(?:his|her|their)[ \t]+post|the[ \t]+army)\b)",
     "dessert"),
    (r"\bjust[ \t]+(?P<term>deserts)\b", "desserts"),
    (r"\b(?:the|household|kitchen|garden)[ \t]+(?P<term>refuse)(?=[ \t]+(?:collection|collectors?|bins?"
     r"|heap|dump|sacks?|bags?|tip)\b)", "reffuse"),
    (r"\b(?:pile|heap|piles|heaps|sacks|bags)[ \t]+of[ \t]+(?P<term>refuse)\b", "reffuse"),
)
# Respelling -> the word it stands for, so a transcript with either spelling counts as right.
RESPELLINGS: dict[str, str] = {
    "leed": "lead", "led": "lead", "reed": "read", "red": "read", "wined": "wind", "tier": "tear",
    "tare": "tear", "bough": "bow", "lyve": "live", "cloze": "close", "mynewt": "minute",
    "wownd": "wound", "raow": "row", "saow": "sow", "dohve": "dove", "bas": "bass",
    "dessert": "desert", "desserts": "deserts", "reffuse": "refuse",
}
# Respellings no book would hold by itself, so meeting one means a rule fired. "red", "led" or
# "bough" are ordinary words and would send plain lines to the transcript check.
INVENTED_RESPELLINGS: tuple[str, ...] = ("leed", "lyve", "mynewt", "wownd", "raow", "saow", "dohve", "reffuse")


def series_dictionary_path(series: str, folders: list[str]) -> str:
    """``<series>.dictionary.json`` in the first of *folders* that has it (any case), or ``""``."""
    wanted = f"{_sanitize_base_name(series)}.dictionary.json".casefold()
    for folder in filter(os.path.isdir, filter(None, folders)):
        for name in sorted(os.listdir(folder)):
            if name.casefold() == wanted and os.path.isfile(os.path.join(folder, name)):
                return os.path.join(folder, name)
    return ""


def _entry_key(entry: dict) -> tuple[str, str, str]:
    return entry["term"].strip().lower(), _locale(entry["locale"]), entry.get("context", "").strip().lower()


def _series_entries(config: AudiobookConfig) -> tuple[list[dict] | None, str]:
    """Approved entries of the series file and one line to log; ``None`` keeps what an earlier run saved."""
    if not (config.series_dictionary and config.contextual_pronunciation and config.series.strip()):
        return [], ""
    path = ""
    try:
        path = series_dictionary_path(config.series.strip(), [
            os.path.dirname(os.path.abspath(config.book_path)) if config.book_path else "",
            os.path.dirname(os.path.abspath(config.output_dir)),
        ])
        if not path:
            return None, ""  # moved to another machine: keep the sound of the earlier run
        with open(path, encoding="utf-8-sig") as fh:
            entries = json.load(fh)
        validate_entries(entries)
    except (OSError, ValueError) as exc:
        name = os.path.basename(path) or config.series
        return None, f"⚠ Series dictionary not used, {name} could not be read: {exc}"
    approved = [e for e in entries if e["approved"]]
    return approved, f"Series dictionary used: {os.path.basename(path)} ({len(approved)} approved entries)."


def add_series_dictionary(config: AudiobookConfig) -> tuple[AudiobookConfig, str]:
    """*config* with the approved entries of its series' dictionary file, and one line to log.

    Looks next to the book and in the folder that holds the book's output folder, nowhere else.
    An entry of the run's own dictionary replaces the series entry for the same word. Entries from
    the file are marked, so a resume takes them from the file as it is now, not from the saved copy.
    """
    found, note = _series_entries(config)
    if found is None:
        return config, note
    own = [e for e in config.narration_dictionary if not e.get(_FROM_FILE)]
    taken = {_entry_key(e) for e in own if e["approved"]}
    merged = own + [{**e, _FROM_FILE: True} for e in found if _entry_key(e) not in taken]
    if merged == config.narration_dictionary:
        return config, note
    return dataclasses.replace(config, narration_dictionary=merged), note


def _escape(text: str) -> str:
    return re.sub("['’‘]", "['’‘]", re.escape(text))


def _literal(term: str) -> str:
    return rf"(?<!\w){_escape(term)}(?!\w)"


def _locale(value: str) -> str:
    value = value.strip().lower().replace("_", "-")
    return "en" if value in {"english", "eng"} else value


def validate_entries(entries: list[dict]) -> None:
    """Validate editable dictionary data, including unapproved suggestions."""
    if not isinstance(entries, list):
        raise ValueError("Narration dictionary must be a list")
    for index, entry in enumerate(entries, start=1):
        prefix = f"Narration dictionary entry {index}"
        if not isinstance(entry, dict):
            raise ValueError(f"{prefix} must be an object")
        for field in ("term", "locale", "rendering", "source"):
            if not isinstance(entry.get(field), str) or not entry[field].strip():
                raise ValueError(f"{prefix} requires a nonblank {field}")
        if entry["source"] not in _SOURCE_PRIORITY:
            raise ValueError(f"{prefix} has an unknown source")
        for field in ("approved", "locked"):
            if not isinstance(entry.get(field), bool):
                raise ValueError(f"{prefix} requires a boolean {field}")
        if entry["locked"] and not entry["approved"]:
            raise ValueError(f"{prefix} must be approved before locking")
        confidence = entry.get("confidence")
        if type(confidence) not in (int, float) or not 0 <= confidence <= 1:
            raise ValueError(f"{prefix} requires confidence between 0 and 1")
        for field in ("context", "sense"):
            if not isinstance(entry.get(field, ""), str):
                raise ValueError(f"{prefix} requires text for {field}")
        context = entry.get("context", "").strip()
        if context and len(re.findall(_literal(entry["term"].strip()), context, re.IGNORECASE)) != 1:
            raise ValueError(f"{prefix} context must contain the term exactly once")


def resolve_pronunciation(text: str, language: str, entries: list[dict], extended: bool = False) -> str:
    """Apply approved dictionary entries and contextual rules to speech text.

    Matching uses literal, case-insensitive terms and optional surrounding
    context. Dictionary renderings keep their spelling. Each span is matched
    against the input text so an inserted rendering cannot trigger another rule.
    *extended* adds the rules for more two-way English words.
    """
    validate_entries(entries)
    locale = _locale(language)
    base_locale = locale.split("-", 1)[0]
    matches: dict[tuple[int, int, int, int, int], set[str]] = {}

    folded = text.lower() if entries and text.isascii() else None
    for entry in entries:
        term = entry["term"].strip()
        if folded is not None and term.isascii() and term.lower() not in folded:
            continue
        entry_locale = _locale(entry["locale"])
        if not entry["approved"] or entry_locale not in {locale, base_locale, "*"}:
            continue
        context = entry.get("context", "").strip()
        pattern = rf"(?P<term>{_literal(term)})"
        if context:
            found = re.search(_literal(term), context, re.IGNORECASE)
            prefix, suffix = context[:found.start()], context[found.end():]
            pattern = rf"(?<!\w){_escape(prefix)}{pattern}{_escape(suffix)}(?!\w)"
        priority = 4 if entry["locked"] else _SOURCE_PRIORITY[entry["source"]]
        specificity = (entry_locale == locale) + (entry_locale != "*")
        for match in re.finditer(rf"(?={pattern})", text, re.IGNORECASE):
            start, end = match.span("term")
            key = (priority, specificity, bool(context), start, end)
            matches.setdefault(key, set()).add(entry["rendering"].strip())

    if base_locale == "en":
        for pattern, rendering in _ENGLISH_RULES + (_EXTENDED_RULES if extended else ()):
            for match in re.finditer(pattern, text, re.IGNORECASE):
                start, end = match.span("term")
                word = match["term"]
                replacement = rendering.upper() if word.isupper() else rendering
                if word.istitle():
                    replacement = rendering.capitalize()
                matches.setdefault((1, 0, 0, start, end), set()).add(replacement)

    if not matches:
        return text
    occupied = bytearray(len(text))
    edits: list[tuple[int, int, str]] = []
    for key in sorted(matches, key=lambda k: (-k[0], -k[1], -k[2], k[3] - k[4], k[3])):
        start, end = key[-2:]
        if any(occupied[start:end]):
            continue
        occupied[start:end] = b"\x01" * (end - start)
        if len(matches[key]) == 1:
            edits.append((start, end, next(iter(matches[key]))))

    parts: list[str] = []
    cursor = 0
    for start, end, rendering in sorted(edits):
        parts.extend((text[cursor:start], rendering))
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)
