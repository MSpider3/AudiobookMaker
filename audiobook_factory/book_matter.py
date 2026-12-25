"""Tells story chapters from front and back matter (covers, contents, copyright pages)."""
from __future__ import annotations

import os
import re

from audiobook_factory.epub_sections import normalize_href


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Chapter keywords for heuristic scoring
_CHAPTER_KW = re.compile(
    r"^\s*(chapter|part|book|prologue|epilogue|interlude|volume|act|section)\b",
    re.I,
)

# Skip-list for TOC entry titles (front/back-matter, gallery, legal…)
_SKIP_TOC_TITLE = re.compile(
    r"^\s*(?:"
    # Unambiguous front/back matter — a prefix is enough.
    r"(?:table\s*of\s*contents|copyright|title\s*page|postscript|newsletter|"
    r"image\s*gallery|to\s*be\s*continued|back\s*cover|coloph|errata|"
    r"bibliography|glossary|character\s*gallery|pathways\s*guide|contact\s*us|"
    r"half[\s-]*title|acknowledge?ments?\b|also\s+(?:by|from|available)\b|"
    r"(?:other|more)\s+(?:books|titles|works|novels)\b|books\s+by\b|"
    r"by\s+the\s+same\s+author|(?:advance\s+)?praise\s+for\b|"
    r"(?:an?\s+)?(?:excerpt|preview|sneak\s+peek)\s+(?:of|from)\b|"
    r"list\s+of\s+(?:illustrations|figures|tables|maps|plates)|frontispiece|"
    r"reading\s+group\s+guide|discussion\s+questions|questions\s+for\s+discussion)"
    r"|"
    # Ordinary words that also begin real chapter titles ("About a Boy",
    # "Maple Street", "End of the Road", "Cover of Darkness", "Notes from
    # Underground"): skip them only when they are the entire title.
    r"(?:toc|contents|index|(?:front\s*)?cover(?:\s*(?:page|image|art))?|"
    r"about(?:\s+(?:the\s+)?(?:authors?|book|publisher|translator|illustrator|series)"
    r"|\s+this\s+(?:book|edition))?|"
    r"characters?(?:\s+(?:list|profiles?|introduction))?|locations?|maps?|"
    r"pathways?|credits?|"
    r"dedication|(?:end|foot)?\s*notes|references|works\s+cited|further\s+reading|"
    r"permissions|legal\s+notice|disclaimer|imprint|preview|sneak\s+peek|"
    r"end\s*of\s*(?:the\s+)?(?:book|volume|vol\.?|part|preview|sample|excerpt)(?:\s+\w+)?)"
    r"\s*[.:!]*\s*$"
    r")",
    re.I,
)

# Headings that open a narrable unit on their own ("Chapter 7", "Prologue").
_STRICT_CHAPTER_HEADING = re.compile(
    r"^\s*(?:(?:chapter|part|book|volume|act)\s+(?:\d+|[ivxlcdm]+|[a-z]+)\b"
    r"|prologue|epilogue|interlude|introduction|preface|foreword|afterword)",
    re.I,
)

# ``epub:type`` values that mark a document as front/back matter.
_MATTER_EPUB_TYPES: frozenset[str] = frozenset({
    "cover", "titlepage", "halftitlepage", "copyright-page", "toc", "landmarks",
    "loi", "lot", "index", "colophon", "imprint", "imprimatur", "dedication",
    "acknowledgments", "bibliography", "glossary", "contributors",
    "other-credits", "errata", "seriespage", "footnotes", "endnotes",
    "rearnotes", "page-list", "ad", "advertisement",
})

# Phrases that only ever appear on copyright / licence pages.
_MATTER_MARKERS = re.compile(
    r"all\s+rights\s+reserved|\bisbn(?:-1[03])?\b[\s:]*[\dxX-]{9,}|"
    r"(?:copyright|\(c\)|©)\s*(?:©|\(c\))?\s*(?:by\s+)?(?:19|20)\d\d|"
    r"no\s+part\s+of\s+this\s+(?:book|publication|work)\s+may|library\s+of\s+congress|"
    r"cataloging[- ]in[- ]publication|project\s+gutenberg(?:\s+e-?book|\s+license|-tm)|"
    r"this\s+(?:e-?book|edition)\s+is\s+(?:licensed|for\s+the\s+use)",
    re.I,
)

# Weaker hints: ordinary prose can contain one of these, a copyright page has several.
_MATTER_HINTS = re.compile(
    r"first\s+(?:published|edition|printing)\b|published\s+by\b|printed\s+in\s+the\b|"
    r"cover\s+(?:design|art|illustration)\s+by\b|\bimprint\s+of\b|www\.\S+|https?://\S+",
    re.I,
)
_TOC_LINE_TAIL = re.compile(r"(?:[.…\s]{2,}|\s)\d{1,4}\s*$")

# Minimum sizes used when a document has to be classified without a TOC.
_MIN_CHAPTER_CHARS: int = 50
_MIN_UNLISTED_NARRATIVE_WORDS: int = 150


def looks_like_matter(text: str) -> bool:
    """Tells whether a block of text reads like a copyright page or a contents list.

    Parameters
    ----------
    text : str
        Plain text of a page, file or leading section.

    Returns
    -------
    bool
        True for copyright/licence boilerplate and for table-of-contents
        listings; False for ordinary prose.
    """
    head = text[:1500]
    if _MATTER_MARKERS.search(head):
        return True
    if len({m.group(0).lower()[:8] for m in _MATTER_HINTS.finditer(head)}) >= 2:
        return True
    lines = [ln.strip() for ln in head.split("\n") if ln.strip()]
    if len(lines) >= 4:
        short = [ln for ln in lines if len(ln) <= 70]
        listed = [
            ln for ln in short
            if _TOC_LINE_TAIL.search(ln) or _CHAPTER_KW.match(ln) or _SKIP_TOC_TITLE.match(ln)
        ]
        if len(short) >= 0.8 * len(lines) and len(listed) >= 0.6 * len(lines):
            return True
    return False


class MLClassifier:
    """
    Heuristic classifier for EPUB/PDF document items.

    Despite the name there is no trained model: the score comes from
    hand-tuned weights in predict_is_chapter(). An XGBoost model is used
    instead only when chapter_classifier.json exists in the project root.
    """

    XGB_MODEL_PATH = os.path.join(PROJECT_ROOT, "chapter_classifier.json")

    def __init__(self):
        self._model = None
        self._try_load_model()

    def _try_load_model(self):
        """Attempt to load XGBoost model; silently continue if unavailable."""
        if not os.path.exists(self.XGB_MODEL_PATH):
            return
        try:
            import xgboost as xgb  # type: ignore
            self._model = xgb.Booster()
            self._model.load_model(self.XGB_MODEL_PATH)
            print(f"[MLClassifier] Loaded XGBoost model from {self.XGB_MODEL_PATH}")
        except Exception as e:
            print(f"[MLClassifier] Could not load XGBoost model: {e}")

    # ── Feature extraction from Docling IR ───────────────────────────────────

    def extract_features(self, doc_texts: list, avg_font: float) -> list[dict]:
        """
        Build a feature vector for each text block in the Docling IR.
        Returns one dict per block.
        """
        features = []
        for block in doc_texts:
            text = getattr(block, "text", "") or ""
            font_size = getattr(block, "font_size", None)
            is_bold   = int(bool(getattr(block, "bold", False)))
            label     = str(getattr(block, "label", "")).lower()

            # is_centered: if Docling exposes prov/bbox we can check;
            # otherwise fall back to label heuristic
            is_centered = int("title" in label)

            font_ratio = (font_size / avg_font) if (font_size and avg_font > 0) else 1.0

            features.append({
                "text":             text,
                "word_count":       len(text.split()),
                "font_size_ratio":  round(font_ratio, 3),
                "is_bold":          is_bold,
                "is_centered":      is_centered,
                "has_chapter_keyword": int(bool(_CHAPTER_KW.match(text))),
                "label":            label,
            })
        return features

    # ── XGBoost inference stub ────────────────────────────────────────────────

    def predict_is_chapter(self, feat: dict) -> float:
        """
        Returns a probability [0..1] that this block is a chapter heading.

        STUB — uses a hand-tuned heuristic score.
        When chapter_classifier.json is trained, replace the body with:

            import xgboost as xgb
            dmat = xgb.DMatrix([[
                feat["word_count"], feat["font_size_ratio"],
                feat["is_bold"], feat["is_centered"], feat["has_chapter_keyword"]
            ]])
            return float(self._model.predict(dmat)[0])
        """
        if self._model:
            try:
                import xgboost as xgb  # type: ignore
                dmat = xgb.DMatrix([[
                    feat["word_count"],
                    feat["font_size_ratio"],
                    feat["is_bold"],
                    feat["is_centered"],
                    feat["has_chapter_keyword"],
                ]])
                return float(self._model.predict(dmat)[0])
            except Exception:
                pass  # fall through to heuristic

        # Heuristic stub
        score = 0.0
        if feat["has_chapter_keyword"]:   score += 0.60
        if feat["font_size_ratio"] > 1.3: score += 0.20
        if feat["is_bold"]:               score += 0.10
        if feat["word_count"] < 15:       score += 0.10
        return min(score, 1.0)

    # ── Document-level classification ─────────────────────────────────────────

    def classify_item(
        self,
        *,
        item_name:      str,
        item_title:     str,
        word_count:     int,
        position_idx:   int,
        chapter_hrefs:  set[str],
        skip_hrefs:     set[str],
        doc_texts:      list,
        avg_font:       float,
    ) -> tuple[str, float]:
        """
        Returns (classification, xgb_score).
        classification: "chapter" | "front_matter" | "back_matter" | "toc" | "gallery" | "skipped"
        """
        # Exact, percent-decoded path equality: a substring test matched
        # "1.xhtml" against the TOC href "11.xhtml".
        name_path = normalize_href(item_name)[0]

        # Priority 1 — TOC says chapter
        if name_path and any(name_path == normalize_href(h)[0] for h in chapter_hrefs):
            return ("chapter", 1.0)

        # Priority 2 — TOC says skip
        if name_path and any(name_path == normalize_href(h)[0] for h in skip_hrefs):
            label = "toc" if "toc" in item_title.lower() or "table" in item_title.lower() \
                else "gallery" if "gallery" in item_title.lower() or "image" in item_title.lower() \
                else "back_matter"
            return (label, 0.0)

        # Priority 3 — Title matches skip pattern
        if _SKIP_TOC_TITLE.match(item_title.strip()):
            return ("front_matter" if position_idx <= 3 else "back_matter", 0.0)

        # Priority 4 — Too short to be a chapter
        if word_count < 80:
            return ("front_matter" if position_idx <= 5 else "back_matter", 0.0)

        # Priority 5 — XGBoost on first text block
        xgb_score = 0.0
        feats = self.extract_features(doc_texts, avg_font)
        if feats:
            xgb_score = self.predict_is_chapter(feats[0])

        # Long enough items default to chapter regardless of score
        return ("chapter", xgb_score)
