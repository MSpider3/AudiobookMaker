"""Per-book pronunciation dictionary helpers.

The rules themselves live in ``AudiobookConfig.pronunciation_map`` (stored with
the book's config, applied by ``chapter_text._apply_pronunciation``). This module
adds two advisory features that never change the rules on their own:

* :func:`validate_rules` warns about broken or never-matching rules.
* :class:`MismatchTally` turns Whisper transcript mismatches into
  suggestions ("source word -> heard word, count").
"""
from __future__ import annotations

import difflib
import logging
import threading
from collections import Counter

import regex

logger = logging.getLogger(__name__)

_SUGGESTION_MIN_COUNT: int = 3
_REGEX_TIMEOUT_SEC: float = 1.0


def validate_rules(rules: dict, texts: list[str]) -> list[str]:
    """Checks pronunciation rules against a book's text.

    Parameters
    ----------
    rules : dict
        ``{regex_pattern: replacement}``.
    texts : list[str]
        The book's extracted text (one string per chapter).

    Returns
    -------
    list[str]
        One warning per invalid regex or per rule that matches nothing.
        Never raises; warnings are also logged.
    """
    warnings: list[str] = []
    for pattern in rules or {}:
        try:
            compiled = regex.compile(pattern)
        except regex.error as exc:
            warnings.append(f"Pronunciation rule {pattern!r} is not a valid regex ({exc}); it is used as plain text.")
            compiled = None
        try:
            if compiled is not None:
                hit = any(compiled.search(t, timeout=_REGEX_TIMEOUT_SEC) for t in texts)
            else:
                hit = any(pattern in t for t in texts)
        except TimeoutError:
            warnings.append(f"Pronunciation rule {pattern!r} is too slow to check; skipped.")
            continue
        if not hit:
            warnings.append(f"Pronunciation rule {pattern!r} never matches the book text.")
    for message in warnings:
        logger.warning("[pronunciation] %s", message)
    return warnings


class MismatchTally:
    """Counts source words that Whisper repeatedly hears as another word."""

    def __init__(self, min_count: int = _SUGGESTION_MIN_COUNT) -> None:
        self.min_count = min_count
        self._pairs: Counter[tuple[str, str]] = Counter()
        self._seen: set[tuple[tuple[str, ...], str, str]] = set()
        self._lock = threading.Lock()

    def record(self, reference_tokens: list[str], heard_tokens: list[str]) -> None:
        """Records 1:1 word substitutions between a source chunk and its transcript.

        Each (chunk, source word, heard word) counts once: re-synthesizing one bad
        chunk until it passes must not reach the suggestion threshold on its own.
        The words are the chunk's spoken text (after the pronunciation rules and
        number normalisation), not the book text: no cheap mapping back exists.
        """
        matcher = difflib.SequenceMatcher(a=reference_tokens, b=heard_tokens, autojunk=False)
        found = [
            (reference_tokens[i1 + k], heard_tokens[j1 + k])
            for tag, i1, i2, j1, j2 in matcher.get_opcodes()
            if tag == "replace" and i2 - i1 == j2 - j1
            for k in range(i2 - i1)
        ]
        chunk = tuple(reference_tokens)
        with self._lock:
            new = {(src, heard) for src, heard in found if (chunk, src, heard) not in self._seen}
            self._seen.update((chunk, src, heard) for src, heard in new)
            self._pairs.update(new)

    def suggestions(self) -> list[tuple[str, str, int]]:
        """One ``(source, heard, count)`` per source word, most-frequent first.

        A source word heard several different ways yields only its most
        common reading, and only if that reading reached ``min_count``.
        """
        with self._lock:
            best: dict[str, tuple[str, int]] = {}
            for (src, heard), n in self._pairs.items():
                if n >= self.min_count and n > best.get(src, ("", 0))[1]:
                    best[src] = (heard, n)
        return sorted(((s, h, n) for s, (h, n) in best.items()), key=lambda t: (-t[2], t[0]))

    def report_lines(self) -> list[str]:
        """Human-readable suggestion lines (empty when there are none)."""
        return [
            f"Pronunciation suggestion: '{s}' was heard as '{h}' {n} times; consider a rule for '{s}'."
            for s, h, n in self.suggestions()
        ]
