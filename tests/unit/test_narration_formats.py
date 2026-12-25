"""Narration cues from the formats that are not HTML at heart: Markdown, TXT, DOCX, ODT, PDF."""
from __future__ import annotations

import pytest

from audiobook_factory import text_extractor

FIRST = "The door opened slowly on the long hall."
SECOND = "Dear Tom, I am well and happy here."
LAST = "Another morning came over the hills."


def _extract(path, **kwargs):
    chapters, _cover = text_extractor.extract(str(path), log_fn=lambda _msg: None, **kwargs)
    return chapters


def _write(tmp_path, name, *paragraphs):
    path = tmp_path / name
    path.write_text("\n\n".join(paragraphs), encoding="utf-8")
    return path


@pytest.mark.parametrize("name", ["book.txt", "book.md"])
def test_marked_up_text_carries_emphasis_and_scene_break(tmp_path, name):
    path = _write(tmp_path, name, "The door *opened* slowly on the _long\nhall_.", "* * *", LAST)

    (chapter,) = _extract(path)

    assert chapter.text == f"{FIRST}\n\n{LAST}"          # markers are never spoken
    assert chapter.narration_cues == {FIRST: (LAST, [(9, 15), (30, 39)])}


@pytest.mark.parametrize("name", ["book.txt", "book.md"])
def test_ornament_kept_in_text_gets_the_break_before_it(tmp_path, name):
    (chapter,) = _extract(_write(tmp_path, name, FIRST, "⁂", LAST))

    assert chapter.text == f"{FIRST}\n\n⁂\n\n{LAST}"
    assert chapter.narration_cues == {FIRST: ("⁂", [])}


def test_markdown_block_quote_is_a_region(tmp_path):
    (chapter,) = _extract(_write(tmp_path, "book.md", FIRST, f"> {SECOND}"))

    assert chapter.narration_cues == {SECOND: ("", [], "quote")}


@pytest.mark.parametrize("name", ["book.txt", "book.md"])
def test_plain_book_and_inner_underscores_have_no_cues(tmp_path, name):
    (chapter,) = _extract(_write(tmp_path, name, FIRST, "The file is called my_long_name today."))

    assert chapter.narration_cues == {}


def test_docx_italic_quote_divider_and_bold_heading(tmp_path):
    docx = pytest.importorskip("docx")
    document = docx.Document()
    paragraph = document.add_paragraph("The door ")
    paragraph.add_run("opened").italic = True
    paragraph.add_run(" slowly on the long hall.")
    document.add_paragraph("* * *")
    document.add_paragraph(SECOND, style="Quote")
    document.add_paragraph().add_run("A wholly bold pretend heading").bold = True
    paragraph = document.add_paragraph("He would ")
    paragraph.add_run("never", style="Strong")
    paragraph.add_run(" go back.")
    document.save(tmp_path / "book.docx")

    (chapter,) = _extract(tmp_path / "book.docx")

    assert chapter.narration_cues == {
        FIRST: (SECOND, [(9, 15)]),
        SECOND: ("", [], "quote"),
        "He would never go back.": ("", [(9, 14)]),
    }


@pytest.mark.parametrize(("side", "value", "expected"), [
    ("bottom", "single", {FIRST: (LAST, [])}),
    ("top", "nil", {}),                             # Google Docs writes all-nil borders
    ("bottom", "none", {}),
    ("left", "single", {}),
])
def test_docx_only_a_visible_top_or_bottom_border_is_a_drawn_line(tmp_path, side, value, expected):
    docx = pytest.importorskip("docx")
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    document = docx.Document()
    document.add_paragraph(FIRST)
    border = OxmlElement("w:pBdr")
    edge = OxmlElement(f"w:{side}")
    edge.set(qn("w:val"), value)
    border.append(edge)
    document.add_paragraph()._p.get_or_add_pPr().append(border)
    document.add_paragraph(LAST)
    document.save(tmp_path / "book.docx")

    (chapter,) = _extract(tmp_path / "book.docx")

    assert chapter.narration_cues == expected


def test_odt_italic_quote_and_drawn_line(tmp_path):
    pytest.importorskip("odf")
    from odf.opendocument import OpenDocumentText
    from odf.style import ParagraphProperties, Style, TextProperties
    from odf.text import P, Span

    document = OpenDocumentText()
    italic = Style(name="T1", family="text")
    italic.addElement(TextProperties(fontstyle="italic"))
    document.automaticstyles.addElement(italic)
    document.styles.addElement(Style(name="Quotations", family="paragraph"))
    document.automaticstyles.addElement(Style(name="P1", family="paragraph", parentstylename="Quotations"))
    line = Style(name="Horizontal_20_Line", family="paragraph")
    line.addElement(ParagraphProperties(borderbottom="0.5pt solid #000000"))
    document.styles.addElement(line)
    first = P(text="The door ")
    first.addElement(Span(stylename="T1", text="opened"))
    first.addText(" slowly on the long hall.")
    document.text.addElement(first)
    document.text.addElement(P(stylename="Horizontal_20_Line"))
    document.text.addElement(P(stylename="P1", text=SECOND))
    document.save(str(tmp_path / "book.odt"))

    (chapter,) = _extract(tmp_path / "book.odt")

    assert chapter.narration_cues == {FIRST: (SECOND, [(9, 15)]), SECOND: ("", [], "quote")}


def _pdf(tmp_path, body_font: str):
    fitz = pytest.importorskip("fitz")
    document = fitz.open()
    page = document.new_page()

    def _line(y, *pieces, x=72):
        for text, font in pieces:
            page.insert_text((x, y), text, fontsize=11, fontname=font)
            x += fitz.get_text_length(text, fontname=font, fontsize=11)

    _line(100, ("The door ", body_font), ("opened", "hebo"), (" slowly, and then an extraordi-", body_font))
    _line(114, ("narily long wait followed for everyone there.", body_font))
    _line(150, ("* * *", body_font), x=260)
    _line(190, ("Plain closing words of this page, long enough to count.", body_font))
    document.save(str(tmp_path / "book.pdf"))
    return tmp_path / "book.pdf"


@pytest.mark.parametrize("body_font", ["helv", "heit"])
def test_pdf_bold_word_and_ornament_but_not_an_italic_body(tmp_path, body_font):
    path = _pdf(tmp_path, body_font)
    first = "The door opened slowly, and then an extraordinarily long wait followed for everyone there."
    last = "Plain closing words of this page, long enough to count."

    for chapters in (_extract(path), _extract(path, page_ranges=[(1, 1)])):
        assert chapters[0].narration_cues == {first: (last, [(9, 15)])}
