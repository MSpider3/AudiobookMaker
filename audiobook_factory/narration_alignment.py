"""Map emphasis offsets through narration text rewrites."""

from __future__ import annotations

import re
from collections import Counter
from difflib import SequenceMatcher

_TOKEN = re.compile(r"\w+|[^\w\s]")
_MAX_TOKENS = 500


def _tokens(text: str) -> list[re.Match[str]]:
    """Read at most one token beyond the alignment limit."""
    matches = []
    for match in _TOKEN.finditer(text):
        matches.append(match)
        if len(matches) > _MAX_TOKENS:
            break
    return matches


def _gap_parts(
    before: str, after: str, start: int, end: int, new_start: int, new_end: int
) -> list[tuple[int, int, int, int]]:
    """Keep matching whitespace beside edited tokens independently mappable."""
    old_gap, new_gap = before[start:end], after[new_start:new_end]
    if old_gap == new_gap or (not old_gap.strip() and not new_gap.strip()):
        return [(start, end, new_start, new_end)]

    if old_gap.strip() and new_gap.strip():
        old_left = end - len(old_gap.lstrip())
        old_right = start + len(old_gap.rstrip())
        new_left = new_end - len(new_gap.lstrip())
        new_right = new_start + len(new_gap.rstrip())
        return [
            (start, old_left, new_start, new_left),
            (old_left, old_right, new_left, new_right),
            (old_right, end, new_right, new_end),
        ]

    prefix = 0
    while (
        prefix < min(len(old_gap), len(new_gap))
        and old_gap[prefix].isspace()
        and old_gap[prefix] == new_gap[prefix]
    ):
        prefix += 1

    suffix = 0
    while (
        suffix < min(len(old_gap), len(new_gap)) - prefix
        and old_gap[-suffix - 1].isspace()
        and old_gap[-suffix - 1] == new_gap[-suffix - 1]
    ):
        suffix += 1

    return [
        (start, start + prefix, new_start, new_start + prefix),
        (start + prefix, end - suffix, new_start + prefix, new_end - suffix),
        (end - suffix, end, new_end - suffix, new_end),
    ]


def remap_spans(
    before: str, after: str, spans: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Project valid half-open spans, dropping unresolved or deleted emphasis."""
    valid = [(start, end) for start, end in spans if 0 <= start < end <= len(before)]
    if not valid or before == after:
        return valid

    old_tokens, new_tokens = _tokens(before), _tokens(after)
    if max(len(old_tokens), len(new_tokens)) > _MAX_TOKENS:
        return []

    # A repeated token that lost or gained an occurrence cannot be
    # attributed reliably to one source occurrence by matching text alone.
    old_counts = Counter(token.group() for token in old_tokens)
    new_counts = Counter(token.group() for token in new_tokens)
    ambiguous = [token.span() for token in old_tokens
                 if new_counts[token.group()] and old_counts[token.group()] != new_counts[token.group()]]
    matcher = SequenceMatcher(
        None,
        [match.group() for match in old_tokens],
        [match.group() for match in new_tokens],
        autojunk=False,
    )
    parts = []
    old_pos = new_pos = 0
    for match in matcher.get_matching_blocks():
        for offset in range(match.size):
            old = old_tokens[match.a + offset]
            new = new_tokens[match.b + offset]
            parts.extend(_gap_parts(before, after, old_pos, old.start(), new_pos, new.start()))
            parts.append((old.start(), old.end(), new.start(), new.end()))
            old_pos, new_pos = old.end(), new.end()
    parts.extend(_gap_parts(before, after, old_pos, len(before), new_pos, len(after)))

    result = []
    for start, end in valid:
        if any(a < end and b > start for a, b in ambiguous):
            continue
        new_bounds = []
        for left, right, new_left, new_right in parts:
            overlap_start = max(start, left)
            overlap_end = min(end, right)
            if overlap_start >= overlap_end:
                continue
            old_text, new_text = before[left:right], after[new_left:new_right]
            if old_text == new_text:
                new_bounds.extend(
                    (new_left + overlap_start - left, new_left + overlap_end - left)
                )
            elif (
                overlap_start == left
                and overlap_end == right
                and (new_text.strip() or old_text.isspace())
            ):
                new_bounds.extend((new_left, new_right))
            else:
                break
        else:
            if new_bounds and new_bounds[0] < new_bounds[-1]:
                result.append((new_bounds[0], new_bounds[-1]))
    return result


def align_cues(
    source: str,
    spoken: list[str],
    cues: dict[str, tuple],
) -> dict[str, tuple]:
    """Project source cues by paragraph order without rerunning pronunciation regexes."""
    from .narration_plan import plan

    original = [row["text"] for row in plan(source)]
    if len(original) != len(spoken):
        # Only unchanged, exact matches can be trusted after a structural edit.
        return cues
    source_counts = Counter(original)
    target_counts = Counter(spoken)
    result = {}
    for i, (old, new) in enumerate(zip(original, spoken)):
        if old not in cues or source_counts[old] != 1 or target_counts[new] != 1:
            continue
        following, spans, *rest = cues[old]
        if len(rest) > 1:
            printed, speech = rest[1]
            rest = [rest[0], (printed, remap_spans(old, new, speech))]
        next_text = ""
        if following and i + 1 < len(original) and original[i + 1] == following:
            next_text = spoken[i + 1]
        result[new] = (next_text, remap_spans(old, new, spans), *rest)
    return result
