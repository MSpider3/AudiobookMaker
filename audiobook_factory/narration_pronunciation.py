"""Resolve approved pronunciation entries and clear English senses for speech."""
from __future__ import annotations

import re

_SOURCE_PRIORITY: dict[str, int] = {"series": 3, "book": 2, "user": 2, "ai": 0}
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


def resolve_pronunciation(text: str, language: str, entries: list[dict]) -> str:
    """Apply approved dictionary entries and contextual rules to speech text.

    Matching uses literal, case-insensitive terms and optional surrounding
    context. Dictionary renderings keep their spelling. Each span is matched
    against the input text so an inserted rendering cannot trigger another rule.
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
        for pattern, rendering in _ENGLISH_RULES:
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
