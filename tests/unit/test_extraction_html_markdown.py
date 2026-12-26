"""
test_extraction_html_markdown.py
================================
HTML and Markdown books as input: chapter splitting on headings, title/author
metadata, charset decoding, and Markdown front matter / syntax stripping.
"""

from __future__ import annotations

import os
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from audiobook_factory import html_extractor, text_extractor  # noqa: E402
from audiobook_factory.text_extractor import ExtractionError, extract, scan  # noqa: E402

_PROSE = "The harbour was quiet and the tide was low that morning. "


def _quiet(_message: str) -> None:
    return None


def _para(marker: str, sentences: int = 12) -> str:
    return f"{marker} {_PROSE * sentences}".strip()


def _write(tmp_path, name: str, data: str | bytes) -> str:
    path = tmp_path / name
    if isinstance(data, str):
        path.write_text(data, encoding="utf-8")
    else:
        path.write_bytes(data)
    return str(path)


def _chapters(path: str):
    return extract(path, log_fn=_quiet)[0]


_THREE_CHAPTERS = (
    "<html><head><title>The Salt Road</title>"
    '<meta name="author" content="A. Writer"><style>p{color:red}</style></head><body>'
    "<script>alert('x')</script>"
    f"<h2>Landfall</h2><p>{_para('One.')}</p>"
    f"<h2>The Market</h2><p>{_para('Two.')}</p>"
    f"<h2>Departure</h2><p>{_para('Three.')}</p>"
    "</body></html>"
)


class TestExtensions:
    def test_html_extensions_detected(self):
        assert text_extractor._detect_type("book.html") == "html"
        assert text_extractor._detect_type("book.HTM") == "html"

    def test_markdown_extensions_detected(self):
        assert text_extractor._detect_type("book.md") == "markdown"
        assert text_extractor._detect_type("book.markdown") == "markdown"


class TestHtml:
    def test_three_h2_chapters_split_with_titles(self, tmp_path):
        path = _write(tmp_path, "book.html", _THREE_CHAPTERS)

        chapters = _chapters(path)

        assert [c.title for c in chapters] == ["Landfall", "The Market", "Departure"]
        assert all("alert" not in c.text and "color:red" not in c.text for c in chapters)

    def test_scan_lists_same_chapters_with_metadata(self, tmp_path):
        result = scan(_write(tmp_path, "book.htm", _THREE_CHAPTERS))

        assert result.file_type == "html"
        assert result.title == "The Salt Road"
        assert result.author == "A. Writer"
        assert [c.title for c in result.chapters] == ["Landfall", "The Market", "Departure"]

    def test_no_headings_gives_one_chapter(self, tmp_path):
        path = _write(tmp_path, "plain.html", f"<html><body><p>{_para('Only.')}</p><p>{_para('More.')}</p></body></html>")

        chapters = _chapters(path)

        assert len(chapters) == 1
        assert "Only." in chapters[0].text and "More." in chapters[0].text

    def test_h1_is_used_when_it_gives_several_chapters(self, tmp_path):
        body = f"<h1>Alpha</h1><p>{_para('A.')}</p><h2>Sub</h2><p>{_para('S.')}</p><h1>Beta</h1><p>{_para('B.')}</p>"
        path = _write(tmp_path, "b.html", f"<html><body>{body}</body></html>")

        assert [c.title for c in _chapters(path)] == ["Alpha", "Beta"]

    def test_title_falls_back_to_first_h1(self, tmp_path):
        path = _write(tmp_path, "t.html", f"<html><body><h1>Lone Title</h1><p>{_para('x')}</p></body></html>")

        assert scan(path).title == "Lone Title"

    def test_latin1_meta_charset_is_decoded(self, tmp_path):
        markup = (
            '<html><head><meta charset="iso-8859-1"><title>Café</title></head><body>'
            f"<h2>Le café</h2><p>{_para('Crème brûlée.')}</p></body></html>"
        )
        path = _write(tmp_path, "l1.html", markup.encode("latin-1"))

        chapters = _chapters(path)

        assert chapters[0].title == "Le café"
        assert "brûlée" in chapters[0].text
        assert scan(path).title == "Café"

    def test_oversized_file_fails_clearly(self, tmp_path, monkeypatch):
        monkeypatch.setattr(html_extractor, "_HTML_MAX_BYTES", 10)
        path = _write(tmp_path, "big.html", _THREE_CHAPTERS)

        with pytest.raises(ExtractionError, match="too large"):
            extract(path, log_fn=_quiet)
        assert "too large" in scan(path).warning


_MARKDOWN = f"""---
title: "The Salt Road"
author: A. Writer
---

# Landfall

{_para('One, with *emphasis*, **bold**, `code`, [a link](http://x.example/y) and ![pic](img.png) here.')}

<!-- hidden note -->

```python
SECRET_CODE = 1
```

Market Day
==========

{_para('Two.')}

Departure
---------

{_para('Three.')}
"""


class TestMarkdown:
    def test_front_matter_gives_metadata_and_is_not_read(self, tmp_path):
        path = _write(tmp_path, "book.md", _MARKDOWN)

        result = scan(path)
        text = " ".join(c.text for c in _chapters(path))

        assert result.file_type == "markdown"
        assert (result.title, result.author) == ("The Salt Road", "A. Writer")
        assert "A. Writer" not in text and "title:" not in text

    def test_atx_and_setext_headings_split_chapters(self, tmp_path):
        path = _write(tmp_path, "book.markdown", _MARKDOWN)

        chapters = _chapters(path)

        # "Departure" is underlined with ---, a level-2 heading inside "Market Day".
        assert [c.title for c in chapters] == ["Landfall", "Market Day"]
        assert "Three" in chapters[1].text
        assert "<h2>Departure</h2>" in html_extractor._markdown_to_html(_MARKDOWN)

    def test_syntax_stripped_and_code_dropped(self, tmp_path):
        text = _chapters(_write(tmp_path, "book.md", _MARKDOWN))[0].text

        assert "a link" in text and "http://" not in text
        assert "pic" not in text and "img.png" not in text
        assert "*" not in text and "`" not in text
        assert "SECRET_CODE" not in text and "hidden note" not in text
        assert "emphasis" in text and "bold" in text

    def test_no_front_matter_uses_first_h1_as_title(self, tmp_path):
        path = _write(tmp_path, "n.md", f"# My Book\n\n{_para('x')}\n")

        assert scan(path).title == "My Book"


class TestHostileInput:
    @pytest.mark.parametrize("text", [
        "<!--" * 50_000,
        "[" * 200_000,
        "![" * 100_000,
        "[a](" * 50_000,
        "[a](" + "(" * 200_000,
        "a" + "_" * 200_000 + "b",
        "# a" + " " * 200_000 + "x",
    ])
    def test_markdown_conversion_is_linear(self, text):
        import time
        start = time.perf_counter()
        html_extractor._markdown_to_html(text)
        assert time.perf_counter() - start < 1.0

    def test_link_with_parenthesised_url_and_closed_atx_heading(self):
        html = html_extractor._markdown_to_html("# Title ##\n\nSee [Foo](https://x.example/wiki/Foo_(bar)) now.")
        assert "<h1>Title</h1>" in html
        assert "See Foo now." in html and "wiki" not in html

    def test_unclosed_comment_is_kept_and_closed_one_dropped(self):
        assert html_extractor._strip_html_comments("a<!--x-->b<!--c") == "ab<!--c"


class TestDecoding:
    def test_bom_wins_over_meta_charset(self):
        data = b'\xef\xbb\xbf<meta charset="iso-8859-1">caf\xc3\xa9'
        assert html_extractor._decode_html_bytes(data) == '<meta charset="iso-8859-1">café'

    @pytest.mark.parametrize("charset", ["undefined", "base64", "no-such-codec"])
    def test_bogus_declared_charset_falls_back(self, charset):
        data = f'<meta charset="{charset}">caf'.encode("ascii") + "é".encode("utf-8")
        assert html_extractor._decode_html_bytes(data).endswith("café")
