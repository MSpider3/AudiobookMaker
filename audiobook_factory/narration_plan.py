"""Preview narration cues from plain text, HTML or EPUB without loading TTS."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Iterable
from hashlib import sha256
from pathlib import Path
from typing import TypedDict

from .narration_languages import dash_reading
from .narration_rules import classify
from .narration_timing import region_gaps, target_gap_ms


class _MarkupFields(TypedDict, total=False):
    emphasis: list[tuple[int, int]]
    region: str


class Segment(_MarkupFields):
    """One source paragraph with a suggested delivery and total following gap."""

    id: str
    text: str
    role: str
    style: str
    pause_after_ms: int


def plan(text: str, language: str = "English", cues: dict | None = None) -> list[Segment]:
    """Keep paragraph content intact and attach scene gaps to preceding speech."""
    blocks = ((part.strip(), None, None) for part in re.split(r"\r?\n(?:[ \t]*\r?\n)+", text))
    return _plan_blocks(blocks, language, cues)


def plan_html(markup: str, language: str = "English") -> list[Segment]:
    """Preserve scene breaks and emphasis offsets in HTML preview rows."""
    from .narration_html import html_blocks

    return _plan_blocks(html_blocks(markup), language)


def plan_file(source: Path, language: str = "English") -> list[Segment]:
    """Read UTF-8 text or HTML, or linear EPUB documents in spine order."""
    suffix = source.suffix.lower()
    if suffix == ".epub":
        from ebooklib import epub
        from .extractor_engine import DocumentIngestor
        from .narration_html import html_blocks

        docs = DocumentIngestor.epub_docs(epub.read_epub(str(source)))
        return _plan_blocks((
            block for doc in docs if doc.linear and not doc.is_nav
            for block in html_blocks(doc.html)
        ), language)
    text = source.read_text(encoding="utf-8-sig")
    return (plan_html if suffix in {".html", ".htm", ".xhtml"} else plan)(text, language)


def _plan_blocks(
    blocks: Iterable[tuple[str, list[tuple[int, int]] | None, str | None]],
    language: str = "English",
    cues: dict | None = None,
) -> list[Segment]:
    counts: Counter[str] = Counter()
    rows: list[Segment] = []
    for paragraph, emphasis, region in blocks:
        if not paragraph:
            continue
        role, style = classify(paragraph, language)
        if reading := dash_reading((cues or {}).get(paragraph), language):
            role, style = "dialogue", reading[0]
        if rows and rows[-1]["pause_after_ms"] == 0:
            rows[-1]["pause_after_ms"] = target_gap_ms(rows[-1]["role"], role, rows[-1]["text"], paragraph)
        if role == "scene_break":
            continue
        digest = sha256(paragraph.encode()).hexdigest()[:24]
        counts[digest] += 1
        rows.append(Segment(id=f"{digest}-{counts[digest]}", text=paragraph,
                            role=role, style=style, pause_after_ms=0))
        if emphasis is not None:
            rows[-1]["emphasis"] = emphasis
        if region:
            rows[-1]["region"] = region
            if region in ("thought", "letter") and style == "neutral":
                rows[-1]["style"] = "soft"
    region_gaps(rows)
    return rows


def main() -> None:
    """Emit one JSON object per spoken paragraph to stdout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--language", default="English", help="language of the book")
    args = parser.parse_args()
    for row in plan_file(args.source, args.language):
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
