"""
audiobook_factory/extractor_engine.py  —  EPUB / Docling extraction backend
==========================================================================
DocumentIngestor, used by audiobook_factory/text_extractor.py (the public API)
with the helpers in epub_sections, book_matter and text_normalizer.

  DocumentIngestor  — TOC baseline, drop-cap pre-processing, Docling or
                      BeautifulSoup conversion, OCR of image text
  MLClassifier      — heuristic chapter classifier (keyword, font size, bold,
                      length); uses an XGBoost model only if
                      chapter_classifier.json exists, which the repo does not ship
  TextNormalizer    — broken-line repair and noise filtering for TTS
"""
from __future__ import annotations

import gc
import html as html_lib
import inspect
import logging
import os
import posixpath
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any
import ebooklib
from bs4 import BeautifulSoup, NavigableString
from ebooklib import epub

from audiobook_factory.book_matter import (
    MLClassifier, _MATTER_EPUB_TYPES, _MIN_CHAPTER_CHARS, _MIN_UNLISTED_NARRATIVE_WORDS, _SKIP_TOC_TITLE,
    _STRICT_CHAPTER_HEADING, looks_like_matter,
)
from audiobook_factory.epub_sections import (
    ChapterItem, EpubSection, HtmlDoc, SkippedItem, TocEntry, _ANY_TAG, _BODY_TAG, _EPUB_TYPE,
    _FragmentInfo, _HAS_ALNUM, _HEADING_TAG, _ID_ATTR, _INLINE_TAGS, _OPENERS_BEFORE, _SYNTH_ANCHOR,
    _TAG_WITH_ID, _collapse, fragment_info, make_soup, normalize_href, select_sections,
)
from audiobook_factory.text_normalizer import TextNormalizer

logger = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parent.parent
_TEMP_DIR = _ROOT / "temp"
_TEMP_DIR.mkdir(parents=True, exist_ok=True)
_MAX_TABLE_SPAN: int = 1000
try:
    from docling.document_converter import DocumentConverter  # type: ignore
    DOCLING_AVAILABLE = True
except ImportError:
    DOCLING_AVAILABLE = False
    logger.info("Docling not installed — using the BeautifulSoup/PyMuPDF extraction paths.")
_NOTE_MARKER   = re.compile(r"^[\[(]?(?:\d{1,3}|[*†‡§]+|[a-z])[\])]?$")
_NOTE_ROLES: frozenset[str] = frozenset({"doc-footnote", "doc-endnote", "doc-rearnote", "doc-footnotes", "doc-endnotes"})
_NOTE_SYMBOLS: tuple[str, ...] = ("[", "(", "*", "†", "‡", "§")
_NOTE_TYPES: frozenset[str] = frozenset({"footnote", "endnote", "rearnote", "footnotes", "endnotes", "rearnotes"})
_BLOCK_TAGS: tuple[str, ...] = (
    "p", "div", "table", "ul", "ol", "dl", "blockquote", "pre", "section",
    "h1", "h2", "h3", "h4", "h5", "h6",
)
_OCR_TOKEN_FMT: str = "OCRIMGTOKEN{:05d}X"
_OCR_GPU_ENV: str = "AUDIOBOOK_OCR_GPU"
_OCR_MIN_IMAGE_SIDE: int = 48
_OCR_MIN_CONFIDENCE: float = 0.3      # below this, EasyOCR is mostly reading texture in photos and logos
OCR_UNAVAILABLE_WARNING: str = (
    "[WARN] Text inside pictures was not read: EasyOCR is not available. Install it with: pip install easyocr"
)


class DocumentIngestor:
    """
    Phase 1: TOC extraction + drop-cap pre-processing.
    Phase 2: Docling ingestion with explicit format routing + OCR.
    """

    # EasyOCR reader shared by one extraction run and released afterwards, so
    # it never sits in memory (or VRAM) next to the TTS model.
    _easyocr_reader: Any = None
    _easyocr_langs: tuple[str, ...] = ()
    _easyocr_failed: set[tuple[str, ...]] = set()

    def __init__(self):
        # Docling loads layout models when a converter is built, so that only
        # happens the first time a document is actually converted.
        self._docling_converter = None
        self.unread_pictures: list[str] = []   # pictures skipped because no OCR reader was available

    @property
    def _converter(self):
        if not DOCLING_AVAILABLE:
            return None
        if getattr(self, "_docling_converter", None) is None:
            self._docling_converter = DocumentConverter()
        return self._docling_converter

    @_converter.setter
    def _converter(self, value) -> None:
        self._docling_converter = value

    # ── Phase 1a: TOC extraction ──────────────────────────────────────────────

    def _walk_epub_toc(
        self, toc_items, base_dir: str = "", depth: int = 0,
    ) -> tuple[set[str], set[str], list[TocEntry]]:
        """Recursively walk epub TOC; returns (chapter_hrefs, skip_hrefs, entries).

        Hrefs are percent-decoded, normalised paths (see :func:`normalize_href`);
        the fragment of each entry is kept in ``TocEntry.anchor``.
        """
        chapter_hrefs: set[str] = set()
        skip_hrefs:    set[str] = set()
        entries:       list[TocEntry] = []

        if toc_items is None:
            return chapter_hrefs, skip_hrefs, entries
        if not isinstance(toc_items, (list, tuple)):
            # ebooklib returns a bare Link for an NCX whose navMap is empty.
            toc_items = [toc_items]

        def _add(title: str, raw_href: str, is_parent: bool) -> None:
            path, anchor = normalize_href(raw_href, base_dir)
            if not path:
                return
            title = _collapse(title)
            cls = "skip" if _SKIP_TOC_TITLE.match(title) else "chapter"
            (skip_hrefs if cls == "skip" else chapter_hrefs).add(path)
            entries.append(TocEntry(title, path, cls, anchor=anchor, is_parent=is_parent, depth=depth))

        for item in toc_items:
            if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], (list, tuple)):
                section, children = item
                _add(getattr(section, "title", "") or "", getattr(section, "href", "") or "", True)
                ch, sk, en = self._walk_epub_toc(children, base_dir, depth + 1)
                entries.extend(en)
                chapter_hrefs |= ch
                skip_hrefs    |= sk
                continue
            href = getattr(item, "href", None)
            if href is None and hasattr(item, "get_name"):
                href = item.get_name()     # an EpubHtml placed directly in the TOC
            _add(getattr(item, "title", "") or "", href or "", False)

        return chapter_hrefs, skip_hrefs, entries

    # ── OCR reader lifecycle ──────────────────────────────────────────────────

    @staticmethod
    def ocr_languages(language: str | None) -> list[str]:
        """Maps a book language tag ("fr", "zh-TW", "en-GB") to EasyOCR codes."""
        code = (language or "en").strip().lower().replace("_", "-")
        if code.startswith(("zh-tw", "zh-hk", "zh-mo", "zh-hant")):
            return ["ch_tra", "en"]
        primary = code.split("-")[0] or "en"
        mapped = {"zh": "ch_sim", "nb": "no", "nn": "no", "iw": "he", "in": "id"}.get(primary, primary)
        return ["en"] if mapped == "en" else [mapped, "en"]

    @classmethod
    def get_ocr_reader(cls, language: str | None = None):
        """Returns a (cached) EasyOCR reader for the book language, or None.

        The reader runs on the CPU unless the ``AUDIOBOOK_OCR_GPU`` environment
        variable is set to a true value, so it does not compete with the TTS
        model for VRAM. Call :meth:`release_ocr_reader` when extraction ends.
        """
        try:
            import easyocr  # type: ignore
        except ImportError:
            return None
        langs = tuple(cls.ocr_languages(language))
        if cls._easyocr_reader is not None and cls._easyocr_langs == langs:
            return cls._easyocr_reader
        if cls._easyocr_reader is not None:
            cls.release_ocr_reader(keep_failures=True)
        use_gpu = os.environ.get(_OCR_GPU_ENV, "").strip().lower() in ("1", "true", "yes", "on")
        for attempt in dict.fromkeys((langs, ("en",))):
            if attempt in cls._easyocr_failed:
                continue
            try:
                cls._easyocr_reader = easyocr.Reader(list(attempt), gpu=use_gpu)
                cls._easyocr_langs = langs
                return cls._easyocr_reader
            except Exception as reader_err:
                # Unsupported language, no network for the model download,
                # CUDA OOM, … — image text is optional, the chapter text is not.
                cls._easyocr_failed.add(attempt)
                logger.warning("EasyOCR unavailable for %s (%s).", list(attempt), reader_err)
        return None

    @classmethod
    def release_ocr_reader(cls, keep_failures: bool = False) -> None:
        """Drops the cached EasyOCR reader and frees the memory it held."""
        reader = cls._easyocr_reader
        cls._easyocr_reader = None
        cls._easyocr_langs = ()
        if not keep_failures:
            cls._easyocr_failed = set()
        if reader is None:
            return
        del reader
        gc.collect()
        torch = sys.modules.get("torch")
        try:
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:
            logger.debug("Could not empty the CUDA cache after OCR: %s", exc)

    @staticmethod
    def read_picture_text(reader: Any, image: Any) -> str:
        """Text of one picture, or "" when what EasyOCR saw is not worth speaking."""
        read = reader.readtext(image) or []
        text = " ".join(line for _box, line, sure in read if sure >= _OCR_MIN_CONFIDENCE).strip()
        # isalpha, not a regex: vowel marks (Hindi, Thai) must not break a word apart.
        return text if any(sum(c.isalpha() for c in word) >= 2 for word in text.split()) else ""

    # ── Phase 1b: HTML pre-processing ─────────────────────────────────────────

    @classmethod
    def _preprocess_soup(
        cls,
        html_content: str,
        epub_book=None,
        epub_item_name: str = "",
        language: str | None = None,
        notes=None,
        unread: list[str] | None = None,
    ) -> tuple[BeautifulSoup, dict[str, str]]:
        """Parses and cleans one HTML file; returns (soup, ocr_tokens).

        1. Unwraps drop-cap <span>s.
        2. Clamps table spans (Docling OOM guard).
        3. Removes scripts, styles, footnote markers and footnote bodies.
        4. OCRs embedded images (only when ``epub_book`` is given). Each image
           with text is replaced, *in place*, by a placeholder token; the
           returned dict maps token -> ``"OCR_IMG_TEXT: <text>"``. Pictures
           that could not be read for lack of a reader are added to ``unread``.
        """
        soup = make_soup(html_content)
        tokens: dict[str, str] = {}

        for junk in soup.find_all(["script", "style", "template", "noscript"]):
            junk.decompose()

        for span in soup.find_all("span"):
            classes = " ".join(span.get("class", []))
            style   = span.get("style", "")
            text    = span.get_text(strip=True)
            if len(text) == 1 and (
                "drop" in classes.lower() or
                ("font-size" in style and "em" in style)
            ):
                # Heuristic: If it has a previous sibling that isn't just whitespace,
                # it's likely an identifier rather than a paragraph drop-cap (There).
                is_middle = False
                prev = span.previous_sibling
                if prev:
                    prev_txt = prev.get_text() if hasattr(prev, "get_text") else str(prev)
                    if prev_txt.strip():
                        is_middle = True

                # If middle and followed by lowercase, ensure space.
                nxt = span.next_sibling
                if is_middle and nxt and isinstance(nxt, str):
                    if nxt.lstrip() and nxt.lstrip()[0].islower():
                        # Prepend space to the next text node
                        span.next_sibling.replace_with(" " + nxt.lstrip())

                span.unwrap()   # merge single-char drop-cap with following word

        # ── Clamp table colspan and rowspan to prevent Docling OOM (BUG-R2-C3-A4-H1) ──
        for cell in soup.find_all(["td", "th"]):
            for attr in ("colspan", "rowspan"):
                val = cell.get(attr)
                if val:
                    try:
                        num = int(val)
                        if num > _MAX_TABLE_SPAN:
                            cell[attr] = str(_MAX_TABLE_SPAN)
                    except (ValueError, TypeError):
                        pass

        # ── Footnotes: a marker read aloud is a stray number mid-sentence ──
        # With a NoteSession (footnotes="inline"/"end") resolvable notes are collected
        # first; whatever is left follows the "skip" rules below.
        if notes is not None:
            notes.collect(soup, epub_item_name)
        doomed = [
            note for note in soup.find_all(True)
            if set(str(note.get("epub:type") or "").lower().split()) & _NOTE_TYPES
            or str(note.get("role") or "").lower() in _NOTE_ROLES
        ]
        for ref in soup.find_all("a"):
            kind = str(ref.get("epub:type") or "").lower()
            label = ref.get_text(strip=True)
            in_sup = ref.parent is not None and ref.parent.name == "sup"
            if "noteref" in kind or (
                _NOTE_MARKER.match(label) and (in_sup or ref.find("sup") is not None)
            ):
                doomed.append(ref.parent if in_sup and ref.parent.get_text(strip=True) == label else ref)
        for sup in soup.find_all("sup"):
            label = sup.get_text(strip=True)
            if label[:1] in _NOTE_SYMBOLS and _NOTE_MARKER.match(label):
                doomed.append(sup)
        for tag in doomed:
            if not getattr(tag, "decomposed", False):
                tag.decompose()

        # ── In-flight EPUB Image OCR ──
        if epub_book is not None:
            base = posixpath.dirname(epub_item_name)
            for img in soup.find_all(["img", "image"]):
                src = img.get("src") or img.get("xlink:href") or img.get("href")
                if not src or src.startswith("data:"):
                    continue
                full_src = normalize_href(src, base)[0]
                img_item = epub_book.get_item_with_href(full_src) or epub_book.get_item_with_href(src)
                if not img_item:
                    continue
                try:
                    import io
                    from PIL import Image
                    import numpy as np

                    img_obj = Image.open(io.BytesIO(img_item.get_content()))
                    if min(img_obj.size) < _OCR_MIN_IMAGE_SIDE:
                        continue   # ornaments and scene-break glyphs
                    # Convert to RGB if it's not (e.g. RGBA or Grayscale) to prevent easyocr/cv2 errors
                    if img_obj.mode != "RGB":
                        img_obj = img_obj.convert("RGB")
                    reader = cls.get_ocr_reader(language)   # cached; opened only for a real picture
                    if reader is None:
                        if unread is not None:
                            unread.append(src)
                        continue
                    extracted_text = cls.read_picture_text(reader, np.array(img_obj))
                    if extracted_text:
                        # The token survives Docling untouched (plain letters and
                        # digits) and is swapped for the text afterwards, so image
                        # text stays where the image was instead of at the chapter end.
                        token = _OCR_TOKEN_FMT.format(len(tokens))
                        tokens[token] = f"OCR_IMG_TEXT: {extracted_text}"
                        holder = img.parent if img.parent is not None and img.parent.name == "svg" else img
                        holder.replace_with(NavigableString(f" {token} "))
                except Exception as e:
                    logger.warning("OCR failed on image %s: %s", src, e)

        return soup, tokens

    @staticmethod
    def _place_ocr_text(text: str, tokens: dict[str, str]) -> str:
        """Swaps OCR placeholder tokens for their text; leftovers go to the end."""
        leftovers = []
        for token, ocr_text in tokens.items():
            if token in text:
                text = text.replace(token, f"\n\n{ocr_text}\n\n")
            else:
                leftovers.append(ocr_text)
        if leftovers:
            text += "\n\n" + "\n\n".join(leftovers) + "\n\n"
        return text

    # ── Phase 2: Docling ingestion ────────────────────────────────────────────

    @staticmethod
    def _export_markdown(doc) -> str:
        """Exports a Docling document without HTML escaping or image placeholders.

        Underscores stay escaped on purpose: both normalisers turn ``\\_`` into
        a space, while a bare ``snake_case_name`` would be read as italics.
        """
        export = doc.export_to_markdown
        try:
            params = inspect.signature(export).parameters
        except (TypeError, ValueError):
            params = {}
        kwargs = {
            name: value
            for name, value in (("escape_html", False), ("image_placeholder", ""))
            if name in params
        }
        try:
            return export(**kwargs)
        except TypeError:
            return export()   # older docling-core

    @staticmethod
    def _docling_ocr_blocks(doc) -> list[str]:
        """Text blocks Docling produced by OCR (for the Phase 4 repair hook)."""
        ocr_texts = []
        for block in getattr(doc, "texts", []):
            prov = getattr(block, "prov", [])
            for p in (prov if isinstance(prov, list) else [prov]):
                if getattr(p, "charspan", None) == (0, 0):
                    # zero charspan means Docling had no native text → OCR
                    ocr_texts.append(getattr(block, "text", ""))
        return ocr_texts

    def _docling_convert(self, processed_html: str, tokens: dict[str, str]) -> tuple[str, dict, list[str]]:
        """Runs Docling on already pre-processed HTML."""
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                suffix=".html", mode="w", encoding="utf-8", delete=False, dir=str(_TEMP_DIR)
            ) as tmp:
                tmp.write(processed_html)
                tmp_path = tmp.name

            result  = self._converter.convert(tmp_path)
            doc     = result.document
            raw_md  = self._place_ocr_text(self._export_markdown(doc), tokens)

            try:
                ir_dict = doc.export_to_dict()
            except Exception:
                ir_dict = {}

            return raw_md, ir_dict, self._docling_ocr_blocks(doc)

        except Exception as e:
            logger.warning("Docling HTML conversion failed, using BeautifulSoup instead: %s", e)
            return "", {}, []
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except Exception:
                    pass

    @classmethod
    def _soup_to_text(cls, soup: BeautifulSoup, tokens: dict[str, str] | None = None) -> str:
        """Plain text of a pre-processed soup, one paragraph per block element."""
        # A data table row reads best as one line ("Tea, 3 shillings").
        for row in soup.find_all("tr"):
            cells = row.find_all(["td", "th"], recursive=False)
            if len(cells) < 2 or any(cell.find(_BLOCK_TAGS) is not None for cell in cells):
                continue
            texts = [cell.get_text(" ", strip=True) for cell in cells]
            if any(len(t) > 200 for t in texts):
                continue
            line = soup.new_tag("p")
            line.string = ", ".join(t for t in texts if t)
            row.replace_with(line)
        # get_text() puts the separator around *every* tag, so "<i>Titanic</i>"
        # mid-sentence would become its own paragraph (and its own TTS chunk).
        # Dissolve inline markup first so only block boundaries split.
        for inline in soup.find_all(_INLINE_TAGS):
            inline.unwrap()
        soup.smooth()
        text = soup.get_text(separator="\n\n", strip=True)
        return cls._place_ocr_text(text, tokens or {})

    # ── Chapter planning ──────────────────────────────────────────────────────

    @staticmethod
    def _anchor_positions(markup: str) -> dict[str, int]:
        """Offset of the first tag carrying each id/name in an HTML string."""
        positions: dict[str, int] = {}
        for tag in _TAG_WITH_ID.finditer(markup):
            body = tag.group(0)
            if "id" not in body and "name" not in body:
                continue
            for attr in _ID_ATTR.finditer(body):
                positions.setdefault(html_lib.unescape(attr.group(2)), tag.start())
        return positions

    def _split_at_anchors(self, doc: HtmlDoc, targets: list[TocEntry]) -> list[tuple[TocEntry | None, str]]:
        """Cuts one HTML file at the anchors its TOC entries point to.

        Returns (entry, fragment) pairs in document order. Text in front of
        the first anchor comes back with ``entry=None``. When no anchor can be
        located the whole file is returned under the FIRST entry.
        """
        markup = doc.html
        positions: dict[str, int] | None = None
        located: list[tuple[int, TocEntry]] = []
        for target in targets:
            if not target.anchor:
                located.append((0, target))
                continue
            if positions is None:
                positions = self._anchor_positions(markup)
            pos = positions.get(target.anchor, -1)
            if pos < 0:
                continue
            opener = _OPENERS_BEFORE.search(markup[max(0, pos - 600):pos])
            if opener:
                pos -= len(markup[max(0, pos - 600):pos]) - opener.start()
            located.append((pos, target))
        if not located:
            return [(targets[0], markup)]

        located.sort(key=lambda pair: pair[0])
        cuts: list[tuple[int, TocEntry]] = []
        for pos, target in located:
            if cuts and cuts[-1][0] == pos:
                if cuts[-1][1].is_parent and not target.is_parent:
                    cuts[-1] = (pos, target)      # "Part One" + "Chapter 1" at one spot
                continue
            cuts.append((pos, target))

        segments: list[tuple[TocEntry | None, str]] = []
        first_pos = cuts[0][0]
        if first_pos > 0:
            lead = markup[:first_pos]
            if _HAS_ALNUM.search(_ANY_TAG.sub("", lead)):
                segments.append((None, lead))
            else:
                cuts[0] = (0, cuts[0][1])
        for i, (pos, target) in enumerate(cuts):
            end = cuts[i + 1][0] if i + 1 < len(cuts) else len(markup)
            segments.append((target, markup[pos:end]))
        return segments

    @staticmethod
    def _heading_targets(doc: HtmlDoc) -> tuple[HtmlDoc, list[TocEntry]] | None:
        """For a book WITHOUT a TOC: finds the headings that divide one file.

        A file holding several chapters is cut at its most senior heading
        level that occurs at least twice. Returns the file with split anchors
        inserted plus one entry per heading, or None when there is nothing to
        split.
        """
        found = [
            (m.start(), int(m.group(1)), _collapse(html_lib.unescape(_ANY_TAG.sub(" ", m.group(2)))))
            for m in _HEADING_TAG.finditer(doc.html)
        ]
        found = [hit for hit in found if hit[2]]
        counts = Counter(level for _, level, _ in found)
        level = next((lv for lv in sorted(counts) if counts[lv] >= 2), 0)
        if not level:
            return None
        chosen = [hit for hit in found if hit[1] == level]
        markup = doc.html
        entries: list[TocEntry] = []
        for n in range(len(chosen) - 1, -1, -1):
            pos, _, title = chosen[n]
            anchor = _SYNTH_ANCHOR.format(n)
            markup = f'{markup[:pos]}<a id="{anchor}"></a>{markup[pos:]}'
            cls = "skip" if _SKIP_TOC_TITLE.match(title) else "chapter"
            entries.append(TocEntry(title, doc.name, cls, anchor=anchor))
        entries.reverse()
        split_doc = HtmlDoc(name=doc.name, html=markup, linear=doc.linear, is_nav=doc.is_nav,
                            item=doc.item, epub_types=doc.epub_types)
        return split_doc, entries

    @staticmethod
    def _unlisted_verdict(doc: HtmlDoc, info: _FragmentInfo) -> str:
        """Classifies a file no TOC entry points at: "matter", "heading" or "plain"."""
        if (info.epub_types | doc.epub_types) & _MATTER_EPUB_TYPES:
            return "matter"
        title = info.heading or info.first_line
        if title and _SKIP_TOC_TITLE.match(title):
            return "matter"
        if looks_like_matter(info.text):
            return "matter"
        if info.link_ratio > 0.6 and info.words >= 4:
            return "matter"                      # a linked contents page
        if info.heading and _STRICT_CHAPTER_HEADING.match(info.heading):
            return "heading"
        return "plain"

    def plan_html_sections(
        self,
        docs: list[HtmlDoc],
        toc_entries: list[TocEntry],
        classifier: MLClassifier | None = None,
    ) -> tuple[list[EpubSection], list[SkippedItem]]:
        """Maps a book's HTML files and TOC onto an ordered list of chapters.

        Parameters
        ----------
        docs : list[HtmlDoc]
            The book's HTML files in READING order.
        toc_entries : list[TocEntry]
            Flattened TOC (see :meth:`_walk_epub_toc`); may be empty.
        classifier : MLClassifier | None
            Classifier for files the TOC does not list.

        Returns
        -------
        tuple[list[EpubSection], list[SkippedItem]]
            Sections in reading order — chapters numbered 1..N, flagged
            front/back matter numbered after them — and the items dropped.
        """
        classifier = classifier or MLClassifier()
        skipped: list[SkippedItem] = []

        by_path: dict[str, int] = {}
        by_base: dict[str, list[int]] = {}
        for idx, doc in enumerate(docs):
            by_path.setdefault(doc.name, idx)
            by_base.setdefault(posixpath.basename(doc.name), []).append(idx)

        targets: dict[int, list[TocEntry]] = {}
        for entry in toc_entries:
            idx = by_path.get(entry.href)
            if idx is None:
                same_name = by_base.get(posixpath.basename(entry.href), [])
                idx = same_name[0] if len(same_name) == 1 else None
            if idx is None:
                skipped.append(SkippedItem(entry.href, entry.title, "TOC entry points at a file that is not in the book"))
                continue
            listed = targets.setdefault(idx, [])
            twin = next((t for t in listed if t.anchor == entry.anchor), None)
            if twin is not None:
                if twin.is_parent and not entry.is_parent:
                    # A section and its first child share a target: the child names it.
                    twin.title, twin.classification, twin.is_parent = entry.title, entry.classification, False
                continue
            if listed and entry.depth >= 2:
                continue   # sub-sections of a chapter that is already listed
            listed.append(TocEntry(entry.title, entry.href, entry.classification,
                                   anchor=entry.anchor, is_parent=entry.is_parent, depth=entry.depth))

        chapter_docs = [i for i, lst in targets.items() if any(t.classification == "chapter" for t in lst)]
        has_toc = bool(chapter_docs)
        last_chapter_doc = max(chapter_docs) if chapter_docs else -1
        readable = [d for d in docs if d.linear and not d.is_nav]
        if not has_toc and len(readable) <= 2:
            # No usable TOC and (nearly) the whole book in one file: cut that
            # file at its headings. With one file per chapter the files
            # themselves are the chapters and sub-headings stay inside them.
            docs = list(docs)
            for idx, doc in enumerate(docs):
                if idx in targets or doc.is_nav or not doc.linear:
                    continue
                split = self._heading_targets(doc)
                if split is not None:
                    docs[idx], targets[idx] = split

        sections: list[EpubSection] = []
        chars: dict[int, int] = {}          # id(section) -> text length
        images: dict[int, bool] = {}
        current: EpubSection | None = None
        tail_closed = False                 # back matter seen after the last listed chapter

        def _open(kind: str, title: str, doc: HtmlDoc, idx: int, frag: str,
                  info: _FragmentInfo, reason: str, anchor: str = "") -> EpubSection:
            section = EpubSection(
                title=title, kind=kind, href=doc.name + (f"#{anchor}" if anchor else ""),
                parts=[(doc, frag)], word_count=info.words, reason=reason, position=idx,
            )
            chars[id(section)] = len(info.text)
            images[id(section)] = info.has_images
            sections.append(section)
            return section

        for idx, doc in enumerate(docs):
            doc_targets = targets.get(idx)
            segments = self._split_at_anchors(doc, doc_targets) if doc_targets else [(None, doc.html)]
            for target, frag in segments:
                info = fragment_info(frag)
                if target is not None:
                    if target.classification == "chapter":
                        current = _open("chapter", target.title or info.heading, doc, idx, frag, info,
                                        "Listed in the table of contents", target.anchor)
                    else:
                        _open("matter", target.title, doc, idx, frag, info,
                              "Explicitly skipped (TOC)", target.anchor)
                        current = None
                        tail_closed = tail_closed or idx >= last_chapter_doc
                    continue

                # ── A file (or leading fragment) the TOC does not list ──
                if doc.is_nav or not doc.linear:
                    skipped.append(SkippedItem(doc.name, info.heading or doc.name,
                                               "Navigation or non-linear document"))
                    continue
                verdict = self._unlisted_verdict(doc, info)
                title = info.heading or info.first_line
                before_story = not any(s.kind == "chapter" for s in sections)
                matter_title = title or (
                    "Copyright" if looks_like_matter(info.text)
                    else "Front Matter" if before_story else "Back Matter"
                )
                if verdict == "matter":
                    _open("matter", matter_title, doc, idx, frag, info,
                          f"Front/back matter (words={info.words})")
                    current = None
                    tail_closed = tail_closed or (has_toc and idx > last_chapter_doc)
                    continue
                starts_new = (verdict == "heading") if has_toc else bool(info.heading)
                if current is not None and not starts_new:
                    # Continuation of a chapter that is split across files.
                    current.parts.append((doc, frag))
                    current.word_count += info.words
                    chars[id(current)] += len(info.text)
                    images[id(current)] = images[id(current)] or info.has_images
                    continue
                if current is None and has_toc and tail_closed and idx > last_chapter_doc:
                    _open("matter", matter_title, doc, idx, frag, info,
                          "Unlisted file after the back matter")
                    continue
                label, _score = classifier.classify_item(
                    item_name=doc.name, item_title=title, word_count=info.words,
                    position_idx=idx, chapter_hrefs=set(), skip_hrefs=set(),
                    doc_texts=[], avg_font=12.0,
                )
                if verdict == "heading":
                    label = "chapter"    # "Chapter 7" stays a chapter however short
                substantial = info.words >= _MIN_UNLISTED_NARRATIVE_WORDS or not has_toc or starts_new
                if label == "chapter" and substantial:
                    fallback = "" if not has_toc else ("Opening" if not any(
                        s.kind == "chapter" for s in sections) else "Untitled Section")
                    current = _open("chapter", info.heading or (info.first_line if has_toc else "") or fallback,
                                    doc, idx, frag, info, "Unlisted narrative file")
                else:
                    _open("matter", matter_title, doc, idx, frag, info,
                          f"Front/back matter (words={info.words})")
                    current = None

        # ── Tidy up: fold or drop fragments too small to be a chapter ──
        kept: list[EpubSection] = []
        pending: EpubSection | None = None
        for section in sections:
            if pending is not None:
                if section.kind == "chapter" and section.parts[0][0] is pending.parts[-1][0]:
                    # A heading-only fragment ("Part One") in front of a chapter
                    # in the same file: keep its text with that chapter.
                    section.parts = pending.parts + section.parts
                    section.word_count += pending.word_count
                    chars[id(section)] += chars[id(pending)]
                else:
                    skipped.append(SkippedItem(pending.href, pending.title, "Text too short (<50 chars)"))
                pending = None
            if section.kind == "chapter" and chars[id(section)] < _MIN_CHAPTER_CHARS:
                if images[id(section)]:
                    section.kind = "matter"
                    section.reason = "Image-only section (needs OCR to yield text)"
                else:
                    pending = section
                    continue
            if section.kind == "matter" and section.word_count == 0 and not images[id(section)]:
                skipped.append(SkippedItem(section.href, section.title, "Empty document"))
                continue
            kept.append(section)
        if pending is not None:
            skipped.append(SkippedItem(pending.href, pending.title, "Text too short (<50 chars)"))

        number = 0
        for section in kept:
            if section.kind == "chapter":
                number += 1
                section.num = number
                if not section.title:
                    section.title = f"Chapter {number}"
        for section in kept:
            if section.kind != "chapter":
                number += 1
                section.num = number
                section.title = section.title or "Untitled"
        return kept, skipped

    @staticmethod
    def epub_docs(book) -> list[HtmlDoc]:
        """The book's HTML documents in SPINE (reading) order."""
        by_id = {item.id: item for item in book.get_items() if getattr(item, "id", None)}
        ordered = []
        for entry in (book.spine or []):
            idref, linear = (tuple(entry) + ("yes",))[:2] if isinstance(entry, (tuple, list)) else (entry, "yes")
            item = by_id.get(idref) if isinstance(idref, str) else idref
            if item is None or not hasattr(item, "get_body_content"):
                continue
            if item.get_type() != ebooklib.ITEM_DOCUMENT and not isinstance(item, epub.EpubNav):
                continue
            ordered.append((item, str(linear).lower() != "no"))
        if not ordered:
            # No usable spine: manifest order is the only order there is.
            ordered = [(item, True) for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT)]

        docs: list[HtmlDoc] = []
        seen: set[int] = set()
        for item, linear in ordered:
            if id(item) in seen:
                continue
            seen.add(id(item))
            raw = item.content if isinstance(item.content, (bytes, bytearray)) else str(item.content or "").encode("utf-8")
            body_tag = _BODY_TAG.search(raw[:20000].decode("utf-8", errors="ignore"))
            body_types = frozenset(
                t for m in _EPUB_TYPE.finditer(body_tag.group(0) if body_tag else "")
                for t in m.group(1).lower().split()
            )
            docs.append(HtmlDoc(
                name=normalize_href(item.get_name() or "")[0],
                html=item.get_body_content().decode("utf-8", errors="replace"),
                linear=linear,
                is_nav=isinstance(item, epub.EpubNav) or "nav" in (getattr(item, "properties", None) or []),
                item=item,
                epub_types=body_types,
            ))
        return docs

    def plan_epub(
        self, book, classifier: MLClassifier | None = None,
    ) -> tuple[list[EpubSection], list[SkippedItem], list[TocEntry]]:
        """Plans the chapters of an opened EPUB (no conversion, no OCR).

        Parameters
        ----------
        book : ebooklib.epub.EpubBook
            Book returned by ``epub.read_epub``.
        classifier : MLClassifier | None
            Classifier for files the TOC does not list.

        Returns
        -------
        tuple[list[EpubSection], list[SkippedItem], list[TocEntry]]
            Planned sections, dropped items and the flattened TOC.
        """
        docs = self.epub_docs(book)
        base_dir = ""
        if not any(isinstance(item, epub.EpubNav) for item in book.get_items()):
            # NCX hrefs are relative to the NCX file, not to the OPF.
            ncx = next((item for item in book.get_items() if isinstance(item, epub.EpubNcx)), None)
            base_dir = posixpath.dirname(ncx.get_name() or "") if ncx is not None else ""
        _, _, toc_entries = self._walk_epub_toc(book.toc, base_dir)
        sections, skipped = self.plan_html_sections(docs, toc_entries, classifier)
        return sections, skipped, toc_entries

    # ── Conversion of planned sections ────────────────────────────────────────

    def convert_section(
        self,
        section: EpubSection,
        normalizer: TextNormalizer,
        ocr_book=None,
        language: str | None = None,
        notes=None,
    ) -> ChapterItem | None:
        """Converts one planned section to normalised text (Docling, else BeautifulSoup)."""
        raw_parts: list[str] = []
        norm_parts: list[str] = []
        merged_ir: dict = {}
        merged_ocr: list[str] = []
        methods_used: set[str] = set()
        demarkdown = getattr(normalizer, "strip_markdown_structure", None)
        session = notes.session() if notes is not None else None

        for doc, frag in section.parts:
            # Parsed (and OCR'd) exactly once, whichever converter ends up being used.
            soup, tokens = self._preprocess_soup(
                frag, ocr_book, doc.name, language, session, self.unread_pictures,
            )
            raw_md, ir_dict, ocr_texts = "", {}, []
            if DOCLING_AVAILABLE and self._converter is not None:
                raw_md, ir_dict, ocr_texts = self._docling_convert(str(soup), tokens)
            if raw_md:
                methods_used.add("docling")
                norm_parts.append(demarkdown(raw_md) if demarkdown else raw_md)
            else:
                raw_md = self._soup_to_text(soup, tokens)
                methods_used.add("beautifulsoup")
                norm_parts.append(raw_md)
            raw_parts.append(raw_md)
            merged_ocr.extend(ocr_texts)
            if not merged_ir:
                merged_ir = ir_dict   # keep the lead file's IR for 0_docling_ir.json

        method = "docling" if "docling" in methods_used else "beautifulsoup"
        if len(section.parts) > 1:
            method += f"+merged({len(section.parts)} files)"

        body_text = "\n\n".join(p for p in norm_parts if p)
        if session is not None:
            body_text = session.apply(body_text)
        normalized = normalizer.normalize(body_text, section.title, merged_ocr)
        if not normalized.strip():
            return None
        cues = {}
        if any(re.search(r"<(?:hr|em|strong|b|i|blockquote)\b|\*\s*\*\s*\*|[—–―]|&[mn]dash;|&#(?:821[123]|x201[345]);"
                         r"|(?:class|epub:type|role)=[^>]*(?:epigraph|poem|poetry|verse|stanza|letter)", frag, re.I)
               for _, frag in section.parts):
            from audiobook_factory.narration_source import extract_cues

            try:
                cues = extract_cues((frag for _, frag in section.parts), normalized)
            except (ValueError, AssertionError) as exc:
                logger.debug("Ignoring malformed narration markup: %s", exc)
        return ChapterItem(
            narration_cues=cues,
            num=section.num,
            title=section.title,
            raw_md="\n\n".join(p for p in raw_parts if p),
            normalized=normalized,
            sentences=normalizer.split_sentences(normalized),
            method=method,
            ir_json=merged_ir,
            xgb_score=1.0 if section.kind == "chapter" else 0.0,
            probably_matter=section.probably_matter,
            href=section.href,
        )

    def convert_sections(
        self,
        sections: list[EpubSection],
        normalizer: TextNormalizer,
        *,
        ocr_book=None,
        language: str | None = None,
        notes=None,
    ) -> tuple[list[ChapterItem], list[SkippedItem]]:
        """Converts planned sections; releases the OCR reader when done."""
        chapters: list[ChapterItem] = []
        skipped: list[SkippedItem] = []
        try:
            for section in sections:
                chapter = self.convert_section(section, normalizer, ocr_book, language, notes)
                if chapter is None:
                    skipped.append(SkippedItem(section.href, section.title, "No text after normalisation"))
                else:
                    chapters.append(chapter)
        finally:
            if ocr_book is not None:
                self.release_ocr_reader()
        return chapters, skipped

    # ── Public EPUB ingestion ─────────────────────────────────────────────────

    def ingest_epub(
        self,
        epub_path: str,
        classifier: MLClassifier,
        normalizer: TextNormalizer,
        enable_ocr: bool = True,
        *,
        selections: list[int] | list[str] | None = None,
        book=None,
        language: str | None = None,
        footnotes: str = "skip",
    ) -> tuple[list[ChapterItem], list[SkippedItem], list[TocEntry]]:
        """Extracts the chapters of an EPUB.

        Parameters
        ----------
        epub_path : str
            Path to the EPUB file.
        classifier : MLClassifier
            Classifier for documents the TOC does not list.
        normalizer : TextNormalizer
            Text normaliser.
        enable_ocr : bool
            OCR embedded images (EasyOCR) and put their text where the image was.
        selections : list[int] | list[str] | None
            Chapter titles or numbers to extract; unselected chapters are never
            converted. ``None`` extracts every chapter not flagged as matter.
        book : EpubBook | None
            An already opened (and safety-checked) book, to avoid reading the
            archive a second time.
        language : str | None
            OCR language override; defaults to the book's ``dc:language``.
        footnotes : str
            ``"skip"`` (default) leaves notes out; ``"inline"`` reads each after the
            sentence that cites it; ``"end"`` reads them under "Notes." at the chapter end.

        Returns
        -------
        tuple[list[ChapterItem], list[SkippedItem], list[TocEntry]]
            Extracted chapters, skipped items and the flattened TOC.
        """
        if book is None:
            from audiobook_factory.chapter_plan import _assert_zip_safe  # type: ignore
            _assert_zip_safe(epub_path)
            book = epub.read_epub(epub_path)

        sections, skipped, toc_entries = self.plan_epub(book, classifier)
        logger.info(
            "EPUB plan: %d chapters, %d front/back-matter items, %d dropped.",
            sum(1 for s in sections if s.kind == "chapter"),
            sum(1 for s in sections if s.kind != "chapter"), len(skipped),
        )

        chosen = select_sections(sections, selections)
        chosen_ids = {id(s) for s in chosen}
        skipped.extend(
            SkippedItem(s.href, s.title, s.reason if s.kind != "chapter" else "Not selected")
            for s in sections if id(s) not in chosen_ids
        )
        if language is None:
            try:
                language = (book.get_metadata("DC", "language") or [(None, {})])[0][0]
            except Exception:
                language = None
        notes = None
        if footnotes != "skip":
            from audiobook_factory.epub_notes import EpubNotes
            notes = EpubNotes(footnotes, {d.name: d.html for d in self.epub_docs(book)})
        chapters, unconverted = self.convert_sections(
            chosen, normalizer, ocr_book=book if enable_ocr else None, language=language, notes=notes,
        )
        return chapters, skipped + unconverted, toc_entries
