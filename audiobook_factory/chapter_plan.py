"""The chapter model shared by every book format, and chapter detection for books without a contents list."""
from __future__ import annotations

import html
import logging
import re
import statistics
from collections import Counter
from dataclasses import dataclass, field
from itertools import groupby
from typing import Any, Callable

from audiobook_factory.book_matter import _MATTER_MARKERS, _SKIP_TOC_TITLE, looks_like_matter
from audiobook_factory.epub_sections import select_sections
from audiobook_factory.speech_words import _roman_value

logger = logging.getLogger(__name__)


class ExtractionError(ValueError):
    """Raised when a book cannot be read at all, with a message fit for the UI.

    Examples: a DRM-protected Kindle file, a scanned PDF without a text layer
    (and no OCR), or a ``.mobi`` file when the ``mobi`` package is missing.
    """


@dataclass
class ScannedChapter:
    """Lightweight chapter info returned by scan() for the UI checklist."""
    num:        int
    title:      str
    word_count: int
    href:       str = ""   # EPUB/MOBI only
    # Front/back matter (copyright, dedication, "also by", …). Only listed by
    # ``scan(path, include_matter=True)``; show these UNTICKED. extract() skips
    # them unless they are selected explicitly by title or number.
    probably_matter: bool = False


@dataclass
class ScanResult:
    """Result of a fast pre-scan before any heavy processing."""
    file_type:  str              # "epub" | "mobi" | "pdf" | "docx" | "txt" | "odt" | "html" | "markdown"
    has_toc:    bool             # True when chapters were found/detected
    chapters:   list[ScannedChapter] = field(default_factory=list)
    title:      str = ""
    author:     str = ""
    cover_data: bytes | None = None
    # Real page count — PDF only. DOCX/ODT/TXT/EPUB have no fixed pages, so 0.
    page_count: int = 0
    # True only where extract(page_ranges=…) is honoured (PDF).
    supports_page_ranges: bool = False
    # Human-readable problem found while scanning ("" when all is well), e.g.
    # a DRM-protected MOBI or a scanned PDF without a text layer.
    warning:    str = ""


@dataclass
class ExtractedChapter:
    """A fully processed chapter ready for TTS."""
    num:        int
    title:      str
    text:       str          # normalized, TTS-ready text
    sentences:  list[str]
    probably_matter: bool = False   # an explicitly selected front/back-matter entry
    narration_cues: dict[str, tuple[str, list[tuple[int, int]]]] = field(default_factory=dict, repr=False, compare=False)
    narration_chunks: list | None = field(default=None, repr=False, compare=False)


_ZIP_MAX_UNCOMPRESSED = 512 * 1024 * 1024   # 512 MiB total uncompressed
_ZIP_MAX_MEMBERS = 2000


def _assert_zip_safe(path: str) -> None:
    """Reject archive-based documents whose declared uncompressed payload
    exceeds safe bounds BEFORE any eager whole-archive reader decompresses it.
    CPython's zipfile never inflates beyond a member's declared file_size, so capping
    the declared sizes bounds the memory an archive reader can allocate."""
    import zipfile
    with zipfile.ZipFile(path, "r") as z:
        infos = z.infolist()
        if len(infos) > _ZIP_MAX_MEMBERS:
            raise ValueError(f"Archive too large: too many archive members ({len(infos)})")
        total = 0
        for info in infos:
            total += info.file_size
            if info.file_size > _ZIP_MAX_UNCOMPRESSED:
                raise ValueError(
                    f"Archive too large: member {info.filename!r} declares "
                    f"{info.file_size} bytes uncompressed (limit {_ZIP_MAX_UNCOMPRESSED})"
                )
        if total > _ZIP_MAX_UNCOMPRESSED:
            raise ValueError(
                f"Archive too large when decompressed "
                f"({total} bytes, limit {_ZIP_MAX_UNCOMPRESSED})"
            )


_FULL_BOOK_TITLE: str = "Full Book"
_MIN_SECTION_CHARS: int = 50            # shorter "chapters" are headings without text
_MIN_LOOSE_NARRATIVE_WORDS: int = 150   # unheaded text in front of the first chapter
_TOC_BODY_WORDS: int = 12               # a heading with fewer words under it may be a TOC line
_MATTER_MAX_WORDS: int = 3000
_MATTER_MAX_SHARE: float = 0.4
_HEADING_MAX_CHARS: int = 110
_WORD_RE = re.compile(r"\S+")
_ALNUM_RE = re.compile(r"[^\W_]")
_NUMWORD: str = (
    r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|"
    r"fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|"
    r"fifty|sixty|seventy|eighty|ninety|hundred|first|second|third|fourth|fifth|"
    r"sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|last|final)"
)

# "Chapter 12", "CHAPTER XII", "Part Two", "Book III", "Act 1: The Storm"
_KW_HEADING = re.compile(
    r"^(?P<kw>chapter|chap\.|part|book|volume|vol\.|act|section|canto|letter|stave|episode|scene)\s+"
    rf"(?P<num>(?:the\s+)?(?:\d{{1,4}}|[ivxlcdm]{{1,8}}|{_NUMWORD}(?:[-\s]{_NUMWORD})?))(?![\w(])"
    r"(?P<rest>.*)$",
    re.I,
)
_NUMWORD_FULL = re.compile(rf"^{_NUMWORD}(?:[-\s]{_NUMWORD})?$", re.I)
_HEADING_SEP = re.compile(r"^\s*[:.\-–—|]+\s*")
_SMALL_WORDS: frozenset[str] = frozenset({
    "a", "an", "and", "as", "at", "but", "by", "for", "from", "in", "into", "nor",
    "of", "on", "or", "the", "to", "with", "vs", "de", "la", "le", "du", "von", "van",
})

# Narrable sections that carry no number.
_SOLO_HEADING = re.compile(
    r"^(?:prologue|epilogue|introduction|preface|foreword|afterword|interlude|"
    r"prelude|intermission|coda|finale|overture|postlude|envoi|"
    r"author[’']?s?\s+note|a\s+note\s+from\s+the\s+author|appendix(?:\s+[A-Z0-9]{1,4})?)"
    r"(?:\s*[:.\-–—]\s*\S.*)?$",
    re.I,
)
_BARE_NUMBER = re.compile(r"^(\d{1,3}|[IVXLCDM]{1,7})\.?$")
_PART_TITLE = re.compile(r"^\s*(?:part|book|volume|vol\.|act)\b", re.I)
_CONTENTS_HEADING = re.compile(r"^(?:table\s+of\s+)?contents[.:]?$", re.I)
_TOC_TAIL = re.compile(r"(?:\s*[.\u2026\u00b7_]{2,}[\s.\u2026\u00b7_]*|\s{2,}|\t+)(?:\d{1,4}|[ivxlc]{1,7})\s*$")
_GUTENBERG_MARK = re.compile(
    r"^\s*\*{3}\s*(START|END)\s+OF\s+(?:THE|THIS)\s+PROJECT\s+GUTENBERG\s+E-?BOOK", re.I,
)
_TERMINAL_PUNCT: tuple[str, ...] = (".", ",", ";", "!", "?", ":")


@dataclass
class _Block:
    """One paragraph (or heading) of a document, in reading order."""
    text:  str
    level: int = 0     # 1..9 = styled / outlined heading, 0 = body text
    page:  int = -1    # PDF page index, -1 elsewhere
    title: str = ""    # heading title when it differs from the text (PDF outline)
    words: int = -1    # cached word count (see _block_words)
    picture: bool = False   # text read from a picture: never a heading, never merged
    order: int = 0          # reading position, to put pictures back after cleanup
    html: str = ""          # narration markup, only for emphasis, scene breaks and quotations


@dataclass
class _Section:
    """A detected chapter, or flagged front/back matter."""
    title:           str
    text:            str
    probably_matter: bool = False
    num:             int = 0
    word_count:      int = 0
    start:           int = 0    # index of the first block
    blocks:          list = field(default_factory=list, repr=False, compare=False)


@dataclass
class _Candidate:
    index: int
    title: str
    kind:  str          # "styled" | "kw" | "solo" | "matter" | "toc" | "num" | "caps"
    value: int = 0      # numeric value of a bare-number heading
    whole_block: bool = True   # False when the heading is the first line of a paragraph


ITALIC, BOLD = 1, 2       # bits of one character in an emphasis mask
# A paragraph that is only an ornament separates two scenes.
_DIVIDER = re.compile(r"(?:[*#~⁂❧❦]\s*)+|(?:[-—–_=•◆◇]\s*){3,}")


def _emphasis_html(text: str, mask: str) -> str:
    """``<p>`` markup of a paragraph from one ITALIC|BOLD digit per character; "" without emphasis.

    A paragraph that is bold from end to end is a heading in disguise, so its bold is ignored.
    """
    if not mask.strip("0"):
        return ""
    bold_everywhere = all(int(flag) & BOLD for char, flag in zip(text, mask) if not char.isspace())
    wanted = ITALIC if bold_everywhere else ITALIC | BOLD
    out: list[str] = []
    marked = False
    for emphasized, run in groupby(zip(text, mask), key=lambda pair: bool(int(pair[1]) & wanted)):
        piece = html.escape("".join(char for char, _ in run), quote=False)
        marked = marked or (emphasized and not piece.isspace())
        out.append(f"<em>{piece}</em>" if emphasized else piece)
    return f"<p>{''.join(out)}</p>" if marked else ""


def _section_cues(blocks: list[_Block], text: str, normalizer) -> dict:
    """Narration cues of one chapter, from the markup its paragraphs kept."""
    # A leading dash marks dialogue in some languages and is gone from the chapter text.
    if not any(b.html or _DIVIDER.fullmatch(b.text.strip()) or b.text.lstrip().startswith(("—", "–", "―"))
               for b in blocks):
        return {}
    from audiobook_factory.narration_source import extract_cues

    fragments: list[str] = []
    for block in blocks:
        raw = block.text.strip()
        if not _DIVIDER.fullmatch(raw):
            fragments.append(block.html or f"<p>{html.escape(block.text, quote=False)}</p>")
            continue
        fragments.append("<hr/>")
        if normalizer.normalize(raw, "", []).strip():    # the ornament stays in the chapter text
            fragments.append(f"<p>{html.escape(raw, quote=False)}</p>")
    try:
        return extract_cues(fragments, text)
    except (ValueError, AssertionError) as exc:
        logger.debug("Ignoring malformed narration markup: %s", exc)
        return {}


def _word_count(text: str) -> int:
    return len(_WORD_RE.findall(text))


def _block_words(block: _Block) -> int:
    if block.words < 0:
        block.words = _word_count(block.text)
    return block.words


def _collapse_ws(text: str) -> str:
    return " ".join((text or "").split())


def _is_title_case(words: list[str]) -> bool:
    """True when every word is capitalised, a number, or a small joining word."""
    for word in words:
        bare = word.strip("\"'“”‘’()[]")
        if not bare:
            continue
        if not (bare[0].isupper() or bare[0].isdigit() or bare.lower() in _SMALL_WORDS):
            return False
    return True


def _keyword_heading(line: str) -> bool:
    """Tells a heading ("Chapter 3 The Return") from prose ("Chapter 3 was hard.")."""
    if len(line) > _HEADING_MAX_CHARS or not line[:1].isupper():
        return False
    match = _KW_HEADING.match(line)
    if not match:
        return False
    token = match.group("num").split()[-1]
    if not (token.isdigit() or _NUMWORD_FULL.match(token) or _roman_value(token.upper()) is not None):
        return False
    rest = match.group("rest")
    if not rest.strip(" .:"):
        return True
    separator = _HEADING_SEP.match(rest)
    body = rest[separator.end():] if separator else rest.strip()
    if not body:
        return True
    words = body.split()
    if separator:
        # "Chapter 1. The tide went out, and it did not come back for a long while."
        return not (body.endswith((",", ";")) or (body.endswith(".") and len(words) > 10))
    if not rest[:1].isspace():
        return False
    return len(words) <= 12 and not body.endswith((".", ",", ";")) and _is_title_case(words)


def _toc_key(line: str) -> str:
    """Comparable form of a contents line ("Chapter 1 ....... 7" -> "chapter 1")."""
    line = _TOC_TAIL.sub("", line.strip())
    return _collapse_ws(line).strip(" .:…").casefold()


def _line_candidate(block: _Block, index: int, skip_title: re.Pattern, matter_markers: re.Pattern) -> _Candidate | None:
    """Classifies one block as a heading line, without looking at its neighbours."""
    lines = [ln.strip() for ln in block.text.split("\n") if ln.strip()]
    if not lines:
        return None
    first = lines[0]
    if _keyword_heading(first):
        if len(lines) == 1:
            return _Candidate(index, first, "kw")
        if len(lines) <= 3 and all(len(ln) <= 80 for ln in lines) and not lines[-1].endswith((".", ",", ";")):
            # "CHAPTER I." / "Down the Rabbit-Hole" stacked in one paragraph.
            joiner = " " if first.endswith(_TERMINAL_PUNCT) else ": "
            return _Candidate(index, first + joiner + " ".join(lines[1:]), "kw")
        if len(first) <= 60:
            return _Candidate(index, first, "kw", whole_block=False)
        return None
    if len(lines) != 1 or len(first) > 80 or not (first[:1].isupper() or first[:1].isdigit()):
        return None                     # every other kind of heading is one short line
    if len(first) <= 60 and skip_title.match(first) and (
        not first.endswith((".", ",", ";", "!", "?")) or matter_markers.search(first)
    ):
        return _Candidate(index, first, "matter")
    if len(first) <= 80 and _SOLO_HEADING.match(first) and not first.endswith((",", ";")):
        return _Candidate(index, first, "solo")
    number = _BARE_NUMBER.match(first)
    if number:
        token = number.group(1)
        value = int(token) if token.isdigit() else _roman_value(token.upper())
        if value:
            return _Candidate(index, first.rstrip("."), "num", value=value)
        return None
    letters = [ch for ch in first if ch.isalpha()]
    if 2 <= len(first) <= 60 and len(letters) >= 2 and all(ch.isupper() for ch in letters) \
            and not first.endswith(_TERMINAL_PUNCT + ("\"", "'", "”", "’")):
        return _Candidate(index, first, "caps")
    return None


def _find_contents_block(blocks: list[_Block]) -> tuple[int, int, set[str]] | None:
    """Locates a "Contents" heading and the listing under it.

    Returns (start, stop, keys): the listing occupies ``blocks[start:stop]`` and
    ``keys`` holds the comparable form of every listed title.
    """
    for i, block in enumerate(blocks):
        text = block.text.strip()
        if "\n" in text or not _CONTENTS_HEADING.match(text):
            continue
        keys: set[str] = set()
        count = 0
        j = i + 1
        while j < len(blocks) and count < 500:
            lines = [ln.strip() for ln in blocks[j].text.split("\n") if ln.strip()]
            if not lines:
                j += 1
                continue
            if any(len(ln) > 90 for ln in lines):
                break
            if any(ln.endswith((".", "!", "?", "\"", "”")) and len(ln.split()) > 6 for ln in lines):
                break
            line_keys = [_toc_key(ln) for ln in lines]
            if any(key in keys for key in line_keys):
                break          # the first real heading repeats a listed title
            keys.update(k for k in line_keys if k)
            count += len(lines)
            j += 1
        if count >= 2:
            return i, j, keys
    return None


def _choose_heading_level(headings: list[tuple[int, str]]) -> tuple[int, int]:
    """Picks the heading level that opens a chapter.

    Returns (chapter_level, part_level); 0 means "none". ``part_level`` is set
    when "Part One" / "Part Two" headings sit above the real chapters.
    """
    counts = Counter(level for level, _ in headings)
    for level in sorted(counts):
        if counts[level] < 2:
            continue
        deeper = [lv for lv in sorted(counts) if lv > level and counts[lv] >= 2]
        if deeper and all(_PART_TITLE.match(title) for lv, title in headings if lv == level):
            return deeper[0], level
        return level, 0
    return 0, 0


def _heuristic_candidates(blocks: list[_Block], offset: int = 0) -> tuple[list[_Candidate], tuple[int, int] | None]:
    """Finds heading LINES in unstyled text. Returns (candidates, contents_range)."""
    contents = _find_contents_block(blocks)
    start = contents[1] if contents else 0
    raw = [
        cand for i in range(start, len(blocks))
        if not blocks[i].picture and (cand := _line_candidate(blocks[i], i, _SKIP_TOC_TITLE, _MATTER_MARKERS)) is not None
    ]
    by_kind: dict[str, list[_Candidate]] = {}
    for cand in raw:
        by_kind.setdefault(cand.kind, []).append(cand)
    matter, solo, keyword = by_kind.get("matter", []), by_kind.get("solo", []), by_kind.get("kw", [])

    def _words_between(chosen: list[_Candidate]) -> list[int]:
        sizes = []
        for k, cand in enumerate(chosen):
            end = chosen[k + 1].index if k + 1 < len(chosen) else len(blocks)
            sizes.append(sum(_block_words(blocks[i]) for i in range(cand.index, end)))
        return sizes

    listed: list[_Candidate] = []
    if contents:
        keys = contents[2]
        for i in range(start, len(blocks)):
            text = blocks[i].text.strip()
            if "\n" not in text and len(text) <= _HEADING_MAX_CHARS and _toc_key(text) in keys:
                listed.append(_Candidate(i, text, "toc"))

    chosen: list[_Candidate] = []
    if len(listed) >= 2:
        chosen = listed + keyword + solo
    elif len(keyword) >= 2 or (keyword and solo):
        chosen = keyword + solo
    else:
        # Bare numbers ("1", "II.") only count as chapters when they run 1, 2, 3 …
        numbered: list[_Candidate] = []
        for cand in by_kind.get("num", []):
            if cand.value == len(numbered) + 1:
                numbered.append(cand)
        sizes = _words_between(numbered)
        if len(numbered) >= 3 and statistics.median(sizes) >= 600:
            chosen = numbered + solo      # anything denser is page numbering
        else:
            caps = by_kind.get("caps", [])
            sizes = _words_between(caps)
            if len(caps) >= 2 and statistics.median(sizes) >= 300:
                chosen = caps + solo
            elif len(solo) >= 2 or (solo and matter):
                chosen = solo
    seen: set[int] = set()
    merged = []
    for cand in sorted(chosen + matter, key=lambda c: c.index):
        if cand.index not in seen:
            seen.add(cand.index)
            merged.append(cand)
    for cand in merged:
        cand.index += offset
    contents_range = (contents[0] + offset, contents[1] + offset) if contents else None
    return merged, contents_range


def _drop_toc_runs(cands: list[_Candidate], blocks: list[_Block]) -> tuple[list[_Candidate], list[tuple[int, int]]]:
    """Removes heading candidates that are really lines of a contents listing.

    A listing shows up as a run of headings with (almost) nothing between
    them. Returns the surviving candidates and the block ranges of the runs.
    """
    if len(cands) < 3:
        return cands, []

    def _body_words(k: int) -> int:
        cand = cands[k]
        end = cands[k + 1].index if k + 1 < len(cands) else len(blocks)
        total = 0
        for i in range(cand.index + 1, end):
            total += _block_words(blocks[i])
            if total >= _TOC_BODY_WORDS:
                return total            # enough to know this is not a contents line
        if not cand.whole_block:
            total += max(0, _block_words(blocks[cand.index]) - _word_count(cand.title))
        return total

    keys = [_toc_key(c.title) for c in cands]
    keep: list[_Candidate] = []
    runs: list[tuple[int, int]] = []
    k = 0
    while k < len(cands):
        j = k
        while j < len(cands) - 1 and _body_words(j) < _TOC_BODY_WORDS:
            j += 1
        run = list(range(k, j))                 # candidates with nothing under them
        later = set(keys[j + 1:])
        recurring = sum(1 for r in run if keys[r] in set(keys[j:]))
        if len(run) >= 3 or (len(run) >= 2 and recurring == len(run)):
            last = j - 1
            if keys[j] in later and cands[j].whole_block:
                last = j                         # final listing line, with loose text after it
            runs.append((cands[k].index, cands[last].index + 1))
            if last < j:
                keep.append(cands[j])
        else:
            keep.extend(cands[k:j + 1])
        k = j + 1
    return keep, runs


def _join_blocks(blocks: list[_Block]) -> str:
    return "\n\n".join(b.text for b in blocks if b.text.strip())


def _plan_sections(blocks: list[_Block]) -> tuple[list[_Section], bool]:
    """Splits a document into chapters and flagged front/back matter.

    Parameters
    ----------
    blocks : list[_Block]
        Paragraphs in reading order. ``level`` marks styled headings (DOCX and
        ODT heading styles, PDF outline entries, large PDF type).

    Returns
    -------
    tuple[list[_Section], bool]
        Sections in reading order (chapters numbered 1..N, flagged matter
        after them) and whether any chapter structure was detected. With no
        structure the result is a single "Full Book" chapter.
    """
    blocks = [b for b in blocks if b.text.strip() or b.title]
    if not blocks:
        return [], False
    total_words = max(1, sum(_block_words(b) for b in blocks))

    def _full_book() -> list[_Section]:
        return [_Section(_FULL_BOOK_TITLE, _join_blocks(blocks), num=1, word_count=total_words, blocks=blocks)]

    # Project Gutenberg wrappers: everything outside the START/END marks is licence text.
    core_start, core_end = 0, len(blocks)
    for i, block in enumerate(blocks):
        mark = _GUTENBERG_MARK.match(block.text)
        if mark and mark.group(1).upper() == "START" and i < len(blocks) // 2 + 1:
            core_start = i + 1
        elif mark and mark.group(1).upper() == "END" and i >= core_start:
            core_end = i
            break
    forced: list[tuple[int, int, str]] = []      # (start, stop, title) of forced matter ranges
    if core_start:
        forced.append((0, core_start, "Project Gutenberg Header"))
    if core_end < len(blocks):
        forced.append((core_end, len(blocks), "Project Gutenberg License"))
    core = blocks[core_start:core_end]

    # ── 1. Heading candidates ──
    headings = [(b.level, b.title or _collapse_ws(b.text)) for b in core if b.level > 0]
    cut, part_level = _choose_heading_level(headings)
    contents_range: tuple[int, int] | None = None
    if cut:
        # A shallower heading in front of the first chapter is the book title
        # (title page), not a chapter; later ones ("Part Two") do open a section.
        first_chapter = next(i for i, b in enumerate(core) if b.level == cut)
        cands = [
            _Candidate(core_start + i, (b.title or _collapse_ws(b.text))[:200], "styled")
            for i, b in enumerate(core)
            if (0 < b.level <= cut and i >= first_chapter) or (part_level and b.level == part_level)
        ]
        # Unstyled "About the Author" / "Copyright" lines still end a chapter.
        styled_at = {c.index for c in cands}
        extra, _ = _heuristic_candidates(core, core_start)
        cands += [c for c in extra if c.kind == "matter" and c.index not in styled_at]
        cands.sort(key=lambda c: c.index)
    else:
        cands, contents_range = _heuristic_candidates(core, core_start)
    if contents_range:
        forced.append((contents_range[0], contents_range[1], _collapse_ws(blocks[contents_range[0]].text)))
    # A copyright STATEMENT ("Copyright © 2026 …") under a matter heading is
    # that section's text, not another heading.
    tidy: list[_Candidate] = []
    for cand in cands:
        if cand.kind == "matter" and tidy and _SKIP_TOC_TITLE.match(tidy[-1].title) \
                and _MATTER_MARKERS.search(cand.title):
            continue
        tidy.append(cand)
    cands, toc_runs = _drop_toc_runs(tidy, blocks)
    forced.extend((a, b, "Contents") for a, b in toc_runs)

    if not cands and not forced:
        return _full_book(), False

    # ── 2. Cut the document at the candidates and forced ranges ──
    boundaries: dict[int, tuple[str, bool | None]] = {}     # start -> (title, is_matter)
    for a, b, title in forced:
        boundaries[a] = (title, True)
        if b < len(blocks) and b not in boundaries:
            boundaries[b] = ("", None)                      # loose text after a forced range
    for cand in cands:
        if any(a <= cand.index < b for a, b, _ in forced):
            continue
        boundaries[cand.index] = (cand.title, bool(_SKIP_TOC_TITLE.match(cand.title)))
    if 0 not in boundaries:
        boundaries[0] = ("", None)                          # loose text in front of everything
    starts = sorted(boundaries)

    sections: list[_Section] = []
    for k, start in enumerate(starts):
        stop = starts[k + 1] if k + 1 < len(starts) else len(blocks)
        title, is_matter = boundaries[start]
        text = _join_blocks(blocks[start:stop])
        if not _ALNUM_RE.search(text):
            continue
        words = sum(_block_words(b) for b in blocks[start:stop])
        if is_matter is None:
            # Unheaded text: narrate it only when it is substantial prose.
            first_line = text.split("\n", 1)[0].strip()
            is_matter = words < _MIN_LOOSE_NARRATIVE_WORDS or looks_like_matter(text)
            title = "Front Matter" if is_matter and start == 0 else (
                first_line if len(first_line) <= 80 and not first_line.endswith(_TERMINAL_PUNCT) else ""
            )
            if not title:
                title = "Untitled Section" if is_matter else ("Opening" if start == 0 else "Untitled Section")
        elif is_matter and words > _MATTER_MAX_WORDS and words > _MATTER_MAX_SHARE * total_words \
                and not title.startswith("Project Gutenberg"):
            is_matter = False        # a "Dedication" heading in front of a heading-less novel
        sections.append(_Section(title, text, bool(is_matter), word_count=words, start=start,
                                 blocks=blocks[start:stop]))

    # ── 3. A heading with no text under it joins the chapter that follows ──
    merged: list[_Section] = []
    carry: _Section | None = None
    for section in sections:
        if carry is not None:
            if not section.probably_matter:
                section.text = carry.text + "\n\n" + section.text
                section.word_count += carry.word_count
                section.start = carry.start
                section.blocks = carry.blocks + section.blocks
            carry = None
        if not section.probably_matter and len(section.text.strip()) < _MIN_SECTION_CHARS:
            carry = section
            continue
        merged.append(section)

    chapters = [s for s in merged if not s.probably_matter]
    if not chapters:
        return _full_book(), False
    detected = bool(cands) or len(chapters) > 1
    if len(chapters) == 1 and chapters[0].title in ("Opening", "Untitled Section", ""):
        chapters[0].title = _FULL_BOOK_TITLE
    number = 0
    for section in chapters:
        number += 1
        section.num = number
    for section in merged:
        if section.probably_matter:
            number += 1
            section.num = number
    return merged, detected


def _scanned_from_sections(sections: list[Any], include_matter: bool) -> list[ScannedChapter]:
    return [
        ScannedChapter(
            num=s.num, title=s.title, word_count=s.word_count,
            href=getattr(s, "href", ""), probably_matter=s.probably_matter,
        )
        for s in sections if include_matter or not s.probably_matter
    ]


def _chapters_from_sections(
    sections: list[_Section],
    selections: list[int] | list[str] | None,
    normalizer,
    log: Callable[[str], None],
    *,
    fix_kerning: bool = False,
) -> list[ExtractedChapter]:
    """Normalises and sentence-splits only the SELECTED sections."""
    from audiobook_factory.text_processing import smart_sentence_splitter

    results: list[ExtractedChapter] = []
    for section in select_sections(sections, selections):
        title = "" if section.title == _FULL_BOOK_TITLE else section.title
        if fix_kerning:
            text = normalizer.normalize(section.text, title=title, ocr_block_texts=[], fix_kerning=True)
        else:
            text = normalizer.normalize(section.text, title=title, ocr_block_texts=[])
        if not text.strip():
            continue
        results.append(ExtractedChapter(
            num=section.num, title=section.title, text=text,
            sentences=smart_sentence_splitter(text),
            probably_matter=section.probably_matter,
            narration_cues=_section_cues(section.blocks, text, normalizer),
        ))
        log(f"  ✓ Extracted chapter {section.num}: {section.title}")
    return results


def _chapters_from_items(items, log) -> list[ExtractedChapter]:
    results: list[ExtractedChapter] = []
    for ch in items:
        log(f"  ✓ Extracted chapter {ch.num}: {ch.title}")
        results.append(ExtractedChapter(
            num=ch.num,
            title=ch.title,
            text=ch.normalized,
            narration_cues=getattr(ch, "narration_cues", {}),
            sentences=ch.sentences,
            probably_matter=getattr(ch, "probably_matter", False),
        ))
    return results
