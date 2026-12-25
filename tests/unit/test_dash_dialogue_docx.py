"""Dash dialogue in a Word book."""
from __future__ import annotations

from pathlib import Path

import docx

from audiobook_factory.narration_book import book_rows
from audiobook_factory.text_extractor import extract


def test_docx_dash_dialogue_reaches_the_rows(tmp_path: Path) -> None:
    document = docx.Document()
    for line in ("—¡Baja de ahí! —gritó Daniel.", "El gato miró.", "—Sí."):
        document.add_paragraph(line)
    path = tmp_path / "book.docx"
    document.save(path)

    chapter = extract(str(path), log_fn=lambda _: None)[0][0]
    rows = book_rows([(1, chapter)], "Spanish")

    assert "—" not in chapter.text
    assert [(row["role"], row["style"]) for row in rows] == [
        ("dialogue", "projected"), ("narration", "neutral"), ("dialogue", "neutral")]
