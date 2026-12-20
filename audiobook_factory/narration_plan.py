"""Preview English narration cues from UTF-8 plain text without loading TTS."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import TypedDict

from .narration_rules import classify
from .narration_timing import target_gap_ms


class Segment(TypedDict):
    """One source paragraph with a suggested delivery and total following gap."""

    id: str
    text: str
    role: str
    style: str
    pause_after_ms: int


def plan(text: str) -> list[Segment]:
    """Keep paragraph content intact and attach scene gaps to preceding speech."""
    counts: Counter[str] = Counter()
    rows: list[Segment] = []
    for block in re.split(r"\r?\n(?:[ \t]*\r?\n)+", text):
        paragraph = block.strip()
        if not paragraph:
            continue
        role, style = classify(paragraph)
        if rows and rows[-1]["pause_after_ms"] == 0:
            rows[-1]["pause_after_ms"] = target_gap_ms(rows[-1]["role"], role)
        if role == "scene_break":
            continue
        digest = sha256(paragraph.encode()).hexdigest()[:24]
        counts[digest] += 1
        rows.append(Segment(id=f"{digest}-{counts[digest]}", text=paragraph,
                            role=role, style=style, pause_after_ms=0))
    return rows


def main() -> None:
    """Emit one JSON object per spoken paragraph to stdout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    for row in plan(args.source.read_text(encoding="utf-8-sig")):
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
