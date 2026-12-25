"""
audiobook_factory/speech_text.py

Text normalisation for speech: rewrites written forms a neural TTS model
tends to misread ("Chapter IV", "$5.50", "1914-1918", "3rd", "No. 5",
"10:30 p.m.", "[12]", "www.example.com") into forms it can simply read.

Runs *after* extraction cleanup (``TextNormalizer`` in ``extractor_engine``
has already straightened smart quotes, turned em-dashes into ", " and
en-dashes into "-", and stripped markdown / HTML entities) and *before*
sentence splitting.

Rule zero: never make the text worse. A rule fires only when the written
form is unambiguous; anything it is not sure about is left exactly as written.

Guarantees
----------
* Paragraph structure is untouched: the text is processed line by line, a line
  never gains or loses a newline and a non-blank line never becomes blank.
* Idempotent: every line is rewritten to a fixed point, so
  ``normalize_for_speech(normalize_for_speech(x)) == normalize_for_speech(x)``.
* Never raises: each rule is isolated; a failing rule is logged at debug level
  and skipped.
* Text with no digits, symbols, abbreviations or all-caps runs is returned
  unchanged, byte for byte.

Policy (the judgement calls)
----------------------------
Plain integers
    Left as digits ("12 apples", "page 247", "his 1888 journal"). Modern TTS
    reads them correctly and context-free spelling can only add errors.
    A number is spelled out only when it is part of a written form that is
    rewritten anyway (currency, percent, ordinal, time, fraction, unit,
    "No. 5", negative sign) or is itself awkward: thousands separators
    ("1,234,567"), decimals ("3.14" -> "three point one four") and long round
    numbers without separators ("250000"). American style, no "and".
Years
    A bare four-digit number stays as digits ("1905 soldiers" cannot be told
    from a year). It is read as a year only in an explicit year context: a
    range ("1914-1918" -> "nineteen fourteen to nineteen eighteen", fully
    worded so nothing is left for the model to guess and nothing is left for
    a second pass to re-match), a decade ("the 1990s", "'90s", "mid-1800s"),
    an era ("AD 79", "300 BC"), a date ("Jan. 5, 1920", "May 1920") or after
    a year preposition ("in 1905", "since 2000", "the summer of 1914") when
    what follows is not a counted noun ("in 1905 cases" is left alone).
Mr. / Mrs. / Ms. / Dr.
    Left alone. They are among the most frequent tokens in any TTS training
    set and are read correctly; "Dr." is also ambiguous (Doctor / Drive).
    Rank and title abbreviations that models do stumble on ("Prof.", "Capt.",
    "Lt.", "Sgt.", "Gen.", "Rev.", "Gov.", "Sen.", "St.", "Mt.", "Ft.", ...)
    are expanded, and only directly before a capitalised name.
    Trailing abbreviations ("Jr.", "Inc.", "St." as Street) are left alone
    when it is unclear whether their period also ends the sentence.
ALL CAPS
    Left as written, except a run of three or more all-caps words (a shouted
    sentence or a heading), which becomes sentence case - or title case when
    the run is a whole heading line. Known acronyms, vowel-less tokens
    ("NYPD"), roman numerals and the pronoun "I" inside such a run keep their
    capitals. Isolated all-caps tokens ("NASA", "OK", "MIX"), two-word shouts
    and comma-separated acronym lists ("EPUB, MOBI, PDF") are never touched.
Roman numerals
    Converted only after a label word ("Chapter IV" -> "Chapter four"),
    after a regnal name or royal title ("Louis XIV" -> "Louis the
    fourteenth"), or as a standalone heading line. The pronoun "I", initials
    and single letters ("Plan B", "Vitamin C", "Malcolm X") are never touched.
Other languages
    Only the language-neutral cleanups run (footnote markers, URLs, symbol
    noise, repeated punctuation, superscripts, decorative unicode). Numbers
    are never rewritten outside English: the models read native numerals
    correctly, and number grammar is language specific. ``num2words`` is
    deliberately not used.
"""
from __future__ import annotations

import logging
import re
from typing import Callable

from audiobook_factory.speech_abbreviations import (
    _KNOWN_ACRONYMS, _ROMAN_HEADING_MAX_LEN, _ROMAN_ONLY_RE, _US_FOLLOWERS, _fix_abbreviations,
    _fix_number_abbreviations, _fix_roman_numerals, _has_abbreviation, _standalone_roman,
)
from audiobook_factory.speech_numbers import (
    _AMPERSAND_RE, _COPYRIGHT_RE, _DOUBLE_DASH_RE, _ELLIPSIS_DOUBLE_RE, _EQUALS_RE, _SECTION_SIGN_RE,
    _SQUARED_RE, _UNICODE_FRACTION_GATE_RE, _UNICODE_FRACTION_RE, _fix_cue_ranges, _fix_currency,
    _fix_dates, _fix_fractions, _fix_identifiers, _fix_math, _fix_number_labels, _fix_ordinals,
    _fix_percent, _fix_plain_numbers, _fix_signs, _fix_times, _fix_units, _fix_years, _unicode_fraction_sub,
)
from audiobook_factory.speech_words import (
    _ASCII_DIGIT_RE, _LETTER, _SUPERSCRIPTS, _TIDY_SPACES_RE, _contains_any, _roman_value,
)

logger = logging.getLogger(__name__)

__all__ = ["normalize_for_speech", "supported_languages"]
_FULL_RULESET_LANGUAGES: tuple[str, ...] = ("English",)

# Languages with a written-form rule set. Everything else gets neutral cleanups.
_ENGLISH_ALIASES: frozenset[str] = frozenset(
    {"english", "en", "eng", "en-us", "en-gb", "en_us", "en_gb"}
)
_MAX_PASSES: int = 6
_CAPS_VOWELS: frozenset[str] = frozenset("AEIOUY")

# Vowel-less all-caps tokens that are words or abbreviations, not acronyms.
_CAPS_VOWELLESS_WORDS: frozenset[str] = frozenset({
    "MR", "MRS", "MS", "DR", "ST", "MT", "FT", "JR", "SR", "VS", "LTD", "HMM",
    "HM", "MM", "MMM", "SHH", "SH", "SSH", "PSST", "PST", "GRR", "BRR", "PFFT",
    "TSK", "ZZZ", "HMPH", "NTH", "CH", "TH", "ND", "RD",
})
_TITLE_SMALL_WORDS: frozenset[str] = frozenset({
    "a", "an", "the", "and", "but", "or", "nor", "for", "of", "in", "on",
    "at", "to", "by", "with", "from", "as", "into", "vs",
})
_INVISIBLE_RE = re.compile(r"[\u200b-\u200d\u2060\ufeff\u00ad]")
_URL_RE = re.compile(
    r"(?<![\w@.])(?:(?:https?|ftp)://(?:www\.)?|www\.)"
    r"(?P<host>[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)(?::\d+)?"
    r"(?P<path>[/?#][^\s<>\"'”’)\]]*)?",
    re.IGNORECASE,
)
_SIMPLE_PATH_RE = re.compile(r"(?:/[A-Za-z][A-Za-z-]{0,20}){1,2}/?")
_EMAIL_RE = re.compile(
    r"(?<![\w.+-])(?P<local>[A-Za-z0-9][A-Za-z0-9._+-]*)@"
    r"(?P<host>(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,})(?![\w-])"
)
_BARE_DOMAIN_RE = re.compile(
    r"(?<![\w@./-])(?P<host>(?:[A-Za-z0-9-]{2,}\.)+"
    r"(?:com|org|net|edu|gov|io|co\.uk|org\.uk|ac\.uk))"
    r"(?P<path>/[^\s<>\"'”’)\]]*)?(?![\w-]|\.[A-Za-z])"
)
_BARE_DOMAIN_KEYS: tuple[str, ...] = (
    ".com", ".org", ".net", ".edu", ".gov", ".io", ".uk",
)
_FOOTNOTE_RE = re.compile(
    r"(?<=\S)\[\d{1,3}(?:\s?[,\-–]\s?\d{1,3})*\]"      # word[1], word[1, 2]
    r"|(?P<spaced>(?<=\S) \[\d{1,3}\])"                 # word [12]
    r"|(?<=\S)\s?\[(?:note|fn\.?|n\.)\s?\d{1,3}\]"      # word[note 3]
    r"|(?<=[^\s\[(])\[[a-z]\]"                          # word[a]
    r"|(?<=\S)\s?\[(?:citation needed|\*+|†|‡)\]"
)

# "as shown in [3]": after these words a spaced marker is a citation that
# the sentence needs, not a footnote - it is left alone.
_CITATION_LEADS: frozenset[str] = frozenset({
    "in", "see", "by", "from", "of", "and", "to", "ref", "ref.", "refs",
    "refs.", "reference", "references", "cf.", "also", "or", "with", "per",
    "e.g.", "i.e.", "e.g.,", "i.e.,", "and,", "see,", "en", "de", "und", "et",
    "ver", "voir", "siehe", "vedi", "ver,", "em", "y", "e",
})
_SUPERSCRIPT_NOTE_RE = re.compile(
    r"(?:(?<=" + _LETTER + _LETTER + r")|(?<=[.,;:!?\"'”’)\]]))[" + _SUPERSCRIPTS + r"]+"
)
_SUPERSCRIPT_GATE_RE = re.compile("[" + _SUPERSCRIPTS + "]")

# Bullets, daggers, pilcrow, trademark signs, arrows, box drawing, geometric
# shapes, dingbats, emoji, variation selectors - and the ASCII pipe.
_DECOR_CLASS: str = (
    "|\u2022\u2023\u2043\u204c\u204d\u2219\u25e6\u00b6\u2020\u2021\u2122\u00ae"
    "\u2190-\u21ff\u2300-\u23ff\u2500-\u259f\u25a0-\u25ff\u2600-\u26ff"
    "\u2700-\u27bf\u27f0-\u27ff\u2900-\u297f\u2b00-\u2bff"
    "\U0001f000-\U0001faff\ufe00-\ufe0f\u20e3"
)
_DECOR_RE = re.compile(r"[ \t]*(?:[" + _DECOR_CLASS + r"][ \t]*)+")
_DECOR_GATE_RE = re.compile("[" + _DECOR_CLASS + "·]")
_MIDDLE_DOT_RE = re.compile(r"(?:(?<=\s)|^)·(?=\s|$)")
_CLOSING_PUNCT: str = ".,;:!?)]}\"'”’"

# Substring gate for the repeated-punctuation rules.
_PUNCT_KEYS: tuple[str, ...] = (
    "!!", "??", "!?", "?!", "..", ". .", "….", ",,", "===", "----",
    "！！", "？？", "！？", "？！",
)
_RULE_RUN_RE = re.compile(r"[ \t]*(?:={3,}|-{4,})[ \t]*")
_REPEAT_BANG_RE = re.compile(r"[!?]{2,}|[！？]{2,}")
_ELLIPSIS_SPACED_RE = re.compile(r"(?:(?<=\w) )?\.(?:[ \t]\.){2,}")
_ELLIPSIS_LONG_RE = re.compile(r"\.{4,}")
_ELLIPSIS_MIXED_RE = re.compile(r"…\.+")
_REPEAT_COMMA_RE = re.compile(r",{2,}")
_EMOTICON_RE = re.compile(r"\^[_\-.o]?\^")
_ASTERISK_RE = re.compile(r"\*+")
_BLANK_RE = re.compile(r"(?<![^\W_])_{3,}(?![^\W_])")
_UNDERSCORE_TOKEN_RE = re.compile(r"\S*_\S*")
_UNDERSCORE_JOIN_RE = re.compile(r"(?<=[^\W_])_+(?=[^\W_])")
_TILDE_RE = re.compile(r"~+(?![\d~])")
_CARET_RE = re.compile(r"(?<![^\W_])\^+|\^+(?![^\W_])")
_TIDY_SPACE_PUNCT_RE = re.compile(r" +([,.])(?=\s|$|[\"'”’)\]])")
_TIDY_DUP_COMMA_RE = re.compile(r",(?:\s*,)+")
_TIDY_EMPTY_BRACKETS_RE = re.compile(r"\(\s*\)|\[\s*\]")
_ALNUM_RE = re.compile(r"[^\W_]")


def _bang_sub(match: re.Match) -> str:
    """"!!!" -> "!", "?!?!" -> "?!" (first two distinct marks, in order)."""
    run = match.group(0)
    first = run[0]
    for ch in run[1:]:
        if ch != first:
            return first + ch
    return first


def _fix_repeated_punctuation(text: str, english: bool) -> str:
    text = _REPEAT_BANG_RE.sub(_bang_sub, text)
    text = _ELLIPSIS_SPACED_RE.sub("...", text)
    text = _ELLIPSIS_LONG_RE.sub("...", text)
    text = _ELLIPSIS_MIXED_RE.sub("…", text)
    text = _RULE_RUN_RE.sub(" ", text)
    return _REPEAT_COMMA_RE.sub(",", text)


def _url_sub(match: re.Match, english: bool) -> str:
    host = match.group("host")
    path = match.group("path") or ""
    trailing = ""
    while path and path[-1] in ".,;:!?":
        trailing = path[-1] + trailing
        path = path[:-1]
    if not english:
        return host + trailing
    spoken = host.replace(".", " dot ")
    if path and _SIMPLE_PATH_RE.fullmatch(path):
        spoken += "".join(" slash " + seg for seg in path.strip("/").split("/"))
    return spoken + trailing


def _fix_urls(text: str, english: bool) -> str:
    return _URL_RE.sub(lambda m: _url_sub(m, english), text)


def _footnote_sub(match: re.Match) -> str:
    if match.group("spaced"):
        before = match.string[max(0, match.start() - 12):match.start()]
        words = before.split()
        if words and words[-1].lower() in _CITATION_LEADS:
            return match.group(0)
    return ""


def _fix_footnotes(text: str, english: bool) -> str:
    return _FOOTNOTE_RE.sub(_footnote_sub, text)


def _fix_superscript_notes(text: str, english: bool) -> str:
    return _SUPERSCRIPT_NOTE_RE.sub("", text)


def _decor_sub(match: re.Match, english: bool) -> str:
    text = match.string
    start, end = match.span()
    if start == 0 or end == len(text):
        return ""
    run = match.group(0)
    before, after = text[start - 1], text[end]
    spaced_before, spaced_after = run[0] in " \t", run[-1] in " \t"
    if after in _CLOSING_PUNCT:
        return ""
    if spaced_before and spaced_after:
        if english and before.isalnum() and after.isalnum():
            return ", "
        return " "
    if spaced_before or spaced_after:
        return " "
    if before.isascii() and before.isalnum() and after.isascii() and after.isalnum():
        return " "
    return ""


def _fix_decorations(text: str, english: bool) -> str:
    text = _DECOR_RE.sub(lambda m: _decor_sub(m, english), text)
    return _MIDDLE_DOT_RE.sub("", text)


def _asterisk_sub(match: re.Match, english: bool) -> str:
    text = match.string
    start, end = match.span()
    before = text[start - 1] if start else ""
    after = text[end] if end < len(text) else ""
    if before.isalpha() and after.isalpha():
        return match.group(0)                        # censored: f*ck, f**k
    if before.isdigit() and after.isdigit():
        return match.group(0)                        # 5*3
    if (
        end - start == 1 and before == " " and after == " "
        and start >= 2 and text[start - 2].isdigit()
        and end + 1 < len(text) and text[end + 1].isdigit()
    ):
        return "times" if english else match.group(0)
    return ""


def _underscore_sub(match: re.Match) -> str:
    token = match.group(0)
    if "@" in token or "://" in token:
        return token
    return _UNDERSCORE_JOIN_RE.sub(" ", token).replace("_", "")


def _fix_stray_symbols(text: str, english: bool) -> str:
    if "^" in text:
        text = _EMOTICON_RE.sub("", text)
        text = _CARET_RE.sub("", text)
    if "*" in text:
        text = _ASTERISK_RE.sub(lambda m: _asterisk_sub(m, english), text)
    if "_" in text:
        text = _BLANK_RE.sub("...", text)            # a blank: "Sword of ______"
        text = _UNDERSCORE_TOKEN_RE.sub(_underscore_sub, text)
    if "~" in text:
        text = _TILDE_RE.sub("", text)
    return text


def _tidy(text: str) -> str:
    """Repairs spacing left behind by removals (only run on changed lines)."""
    text = _TIDY_EMPTY_BRACKETS_RE.sub("", text)
    text = _TIDY_SPACES_RE.sub(" ", text)
    text = _TIDY_SPACE_PUNCT_RE.sub(r"\1", text)
    text = _TIDY_DUP_COMMA_RE.sub(",", text)
    return text.strip()


def _email_sub(match: re.Match) -> str:
    local = (
        match.group("local").replace(".", " dot ").replace("_", " underscore ")
        .replace("-", " dash ").replace("+", " plus ")
    )
    return local + " at " + match.group("host").replace(".", " dot ")


def _bare_domain_sub(match: re.Match) -> str:
    return _url_sub(match, True)


def _fix_addresses(text: str) -> str:
    if "@" in text:
        text = _EMAIL_RE.sub(_email_sub, text)
    if _contains_any(text, _BARE_DOMAIN_KEYS):
        text = _BARE_DOMAIN_RE.sub(_bare_domain_sub, text)
    return text


# Applied in this order to every English line that contains an ASCII digit.
_DIGIT_RULES: tuple[tuple[str, Callable[[str], str]], ...] = (
    ("number abbreviations", _fix_number_abbreviations),
    ("signs", _fix_signs),
    ("dates", _fix_dates),
    ("times", _fix_times),
    ("currency", _fix_currency),
    ("percent", _fix_percent),
    ("years", _fix_years),
    ("cue ranges", _fix_cue_ranges),
    ("ordinals", _fix_ordinals),
    ("fractions", _fix_fractions),
    ("units", _fix_units),
    ("number labels", _fix_number_labels),
    ("identifiers", _fix_identifiers),
    ("plain numbers", _fix_plain_numbers),
    ("math", _fix_math),
)


def _fix_symbols(text: str) -> str:
    """English readings for symbols that need no digit beside them."""
    if "&" in text:
        text = _AMPERSAND_RE.sub(" and ", text)
    if "=" in text:
        text = _EQUALS_RE.sub(" equals ", text)
    if "--" in text:
        text = _DOUBLE_DASH_RE.sub(", ", text)
    if "§" in text:
        text = _SECTION_SIGN_RE.sub(
            lambda m: "sections " if len(m.group(1)) == 2 else "section ", text
        )
    if "©" in text:
        text = _COPYRIGHT_RE.sub(
            lambda m: m.group("word") if m.group("word") else "copyright ", text
        )
    return text


def _fix_unicode_english(text: str) -> str:
    """English readings for non-ASCII forms that precede the number rules."""
    if _UNICODE_FRACTION_GATE_RE.search(text):
        text = _UNICODE_FRACTION_RE.sub(_unicode_fraction_sub, text)
    if "……" in text or "… …" in text:
        text = _ELLIPSIS_DOUBLE_RE.sub("…", text)
    return text


def _fix_powers(text: str) -> str:
    """"x²" -> "x squared"; runs after the unit rules ("5 m²" is square meters)."""
    return _SQUARED_RE.sub(
        lambda m: m.group("base") + (" squared" if m.group("pow") == "²" else " cubed"),
        text,
    )


_CAPS_GATE_RE = re.compile(r"[A-Z][A-Z][^a-z]*[A-Z][A-Z]")
_WORD_RE = re.compile(_LETTER + r"+(?:['’]" + _LETTER + r"+)*")

# What may separate the words of one all-caps run. Anything else (a slash,
# a backtick, an equals sign) means code or a table, not a shouted sentence.
_CAPS_GAP_RE = re.compile(r"[\s\d,.;:!?'\"“”‘’()\-–—…&#]*")
_SENTENCE_GAP_RE = re.compile(r"[.!?…:][\"'”’)\]]*\s+[\"'“‘(\[]*$|[\"“(\[]$")
_CAPS_HEADING_MAX_WORDS: int = 14
_CAPS_ROMAN_RE = re.compile(r"[IVX]{2,}")
_CAPS_NAME_PREFIX_RE = re.compile(r"[OD]['’][A-Z]{2,}")
_CAPS_SENTENCE_BREAK_RE = re.compile(r"[.!?…][\"'”’)\]]*\s")

# Between two words of one phrase: no comma, semicolon or sentence stop.
_CAPS_PHRASE_GAP_RE = re.compile(r"[\s\d:'\"“”‘’()\-–—#&]*")


def _caps_keep(token: str, previous: str, following: str) -> bool:
    """True when an all-caps token keeps its capitals inside a converted run."""
    if token in _KNOWN_ACRONYMS:
        return True
    if len(token) == 1:
        return token != "A"
    if (
        (len(token) >= 4 or _CAPS_ROMAN_RE.fullmatch(token))
        and _roman_value(token) is not None
    ):
        return True                                   # "XIV", "MDCCCXXXIII"
    if token == "US":
        return previous == "THE" or following in _US_FOLLOWERS
    # No vowel at all: an acronym ("HP", "NYPD") unless it is a known word.
    if len(token) <= 5 and not (set(token) & _CAPS_VOWELS):
        return token not in _CAPS_VOWELLESS_WORDS
    return False


def _caps_segments(
    text: str, run: list[re.Match], kept: list[bool]
) -> list[tuple[int, int, bool]] | None:
    """Splits an all-caps run into sentences and decides whether to convert it.

    Returns ``(start, end, convert)`` index ranges into ``run``, or None when
    the run is left alone. A sentence counts as shouted prose when two of its
    neighbouring words form a phrase, with no comma between them ("GET OUT");
    a comma-separated list of acronyms ("EPUB, MOBI, PDF") never does. The
    run converts when its shouted sentences hold three words and one of them
    has two ordinary words (not an acronym, numeral or initial).
    """
    plain = [not keep and len(tok.group(0)) >= 2 for tok, keep in zip(run, kept)]
    bounds: list[int] = [0]
    for k in range(1, len(run)):
        gap_start = run[k - 1].end()
        if not _CAPS_SENTENCE_BREAK_RE.search(text, gap_start, run[k].start()):
            continue
        previous = run[k - 1].group(0)
        if text[gap_start] == "." and (
            len(previous) == 1 or previous in _CAPS_VOWELLESS_WORDS
        ):
            continue                                  # "MR. SMITH", "JOHN F. KENNEDY"
        bounds.append(k)
    bounds.append(len(run))
    segments: list[tuple[int, int, bool]] = []
    words = 0
    ordinary = 0
    for start, end in zip(bounds, bounds[1:]):
        phrase = any(
            (plain[k - 1] or plain[k])
            and _CAPS_PHRASE_GAP_RE.fullmatch(text, run[k - 1].end(), run[k].start())
            for k in range(start + 1, end)
        )
        if phrase:
            words += end - start
            ordinary = max(ordinary, sum(plain[start:end]))
        # A lone word ("STOP!") follows its neighbours; a list is left alone.
        segments.append((start, end, phrase or end - start == 1))
    if words < 3 or ordinary < 2:
        return None
    return segments


def _fix_all_caps(text: str) -> str:
    tokens = list(_WORD_RE.finditer(text))
    count = len(tokens)
    if count < 3:
        return text
    upper = [t.group(0).isupper() for t in tokens]
    pieces: list[str] = []
    cursor = 0
    index = 0
    while index < count:
        if not upper[index]:
            index += 1
            continue
        end = index + 1
        while (
            end < count and upper[end]
            and _CAPS_GAP_RE.fullmatch(text, tokens[end - 1].end(), tokens[end].start())
        ):
            end += 1
        run = tokens[index:end]
        whole_line = index == 0 and end == count
        index = end
        if len(run) < 3:
            continue
        words = [t.group(0) for t in run]
        kept = [
            _caps_keep(
                w,
                words[k - 1] if k else "",
                words[k + 1] if k + 1 < len(words) else "",
            )
            for k, w in enumerate(words)
        ]
        segments = _caps_segments(text, run, kept)
        if segments is None:
            continue
        tail = text[run[-1].end():].strip()
        heading = (
            whole_line and len(run) <= _CAPS_HEADING_MAX_WORDS
            and not tail.endswith((".", "!", "?", ",", ";", '"', "”"))
            and not text[:run[0].start()].strip().startswith(('"', "“"))
        )
        for seg_start, seg_end, convert in segments:
            if not convert:
                continue
            for k in range(seg_start, seg_end):
                tok, word = run[k], words[k]
                if k:
                    gap = text[run[k - 1].end():tok.start()]
                    starts = _SENTENCE_GAP_RE.search(gap) is not None
                else:
                    gap = text[max(0, tok.start() - 8):tok.start()]
                    starts = not gap.strip() or _SENTENCE_GAP_RE.search(gap) is not None
                dotted = text[tok.end():tok.end() + 1] == "." and len(word) == 1
                if kept[k] or (dotted and gap.endswith(".")):
                    new = word
                elif word[:2] in ("I'", "I’"):
                    new = "I" + word[1:].lower()
                elif word == "A" and dotted:
                    new = word
                elif _CAPS_NAME_PREFIX_RE.fullmatch(word):
                    new = word[:3] + word[3:].lower()        # O'BRIEN -> O'Brien
                else:
                    new = word.lower()
                    small = new in _TITLE_SMALL_WORDS and 0 < k < len(run) - 1
                    if starts or (heading and not small):
                        new = new[0].upper() + new[1:]
                pieces.append(text[cursor:tok.start()])
                pieces.append(new)
                cursor = tok.end()
    if not pieces:
        return text
    pieces.append(text[cursor:])
    return "".join(pieces)


def _run(name: str, rule: Callable[..., str], text: str, *args: object) -> str:
    """Applies one rule; a failing rule is logged and skipped."""
    try:
        return rule(text, *args)
    except Exception:  # noqa: BLE001 - a rule must never break narration
        logger.debug("speech_text rule %r failed; skipped", name, exc_info=True)
        return text


def _apply_rules(text: str, english: bool) -> str:
    """One pass of every applicable rule over a single line.

    Each rule sits behind a cheap gate (a substring test or a character-class
    search), so a line of ordinary prose costs a handful of scans.
    """
    ascii_only = text.isascii()

    # Language-neutral removals that must precede the English readings.
    if not ascii_only and _INVISIBLE_RE.search(text):
        text = _INVISIBLE_RE.sub("", text)
    if "://" in text or "www." in text or "WWW." in text:
        text = _run("urls", _fix_urls, text, english)
    if "[" in text:
        text = _run("footnotes", _fix_footnotes, text, english)

    if english:
        if "." in text:
            if "@" in text or _contains_any(text, _BARE_DOMAIN_KEYS):
                text = _run("addresses", _fix_addresses, text)
        if _has_abbreviation(text):
            text = _run("abbreviations", _fix_abbreviations, text)
        text = _run("roman numerals", _fix_roman_numerals, text)
        if not ascii_only:
            text = _run("unicode forms", _fix_unicode_english, text)
        if _ASCII_DIGIT_RE.search(text):
            for name, rule in _DIGIT_RULES:
                text = _run(name, rule, text)
        if "&" in text or "=" in text or "--" in text or not ascii_only:
            text = _run("symbols", _fix_symbols, text)
        if not ascii_only and ("²" in text or "³" in text):
            text = _run("powers", _fix_powers, text)

    # Language-neutral noise removal.
    if not ascii_only:
        if _SUPERSCRIPT_GATE_RE.search(text):
            text = _run("superscripts", _fix_superscript_notes, text, english)
        if _DECOR_GATE_RE.search(text):
            text = _run("decorations", _fix_decorations, text, english)
    elif "|" in text:
        text = _run("decorations", _fix_decorations, text, english)
    if _contains_any(text, _PUNCT_KEYS):
        text = _run("repeated punctuation", _fix_repeated_punctuation, text, english)
    if "*" in text or "_" in text or "~" in text or "^" in text:
        text = _run("stray symbols", _fix_stray_symbols, text, english)

    if english and _CAPS_GATE_RE.search(text):
        text = _run("all caps", _fix_all_caps, text)
    return text


def _process_line(line: str, english: bool) -> str:
    """Rewrites one line to a fixed point; whitespace at its edges is kept."""
    core = line.strip()
    if not core or _ALNUM_RE.search(core) is None:
        return line                 # blank, or pure decoration the splitter drops
    original = core
    for _ in range(_MAX_PASSES):
        new = _apply_rules(core, english)
        if new != core:
            new = _tidy(new)
        if new == core:
            break
        core = new
    if core == original:
        return line
    if not core or _ALNUM_RE.search(core) is None:
        return line                 # never blank out a line: paragraphs must hold
    lead = line[:len(line) - len(line.lstrip())]
    trail = line[len(line.rstrip()):]
    return lead + core + trail


def _convert_roman_headings(lines: list[str]) -> None:
    """Rewrites, in place, heading lines that are only a roman numeral.

    Runs after the line rules so that a heading freed of a footnote marker
    ("XII.¹") is seen, and looks at every such line of the text at once: an
    ambiguous numeral ("I", "X") only counts when its neighbour is there too.
    """
    candidates: list[tuple[int, str]] = []
    values: set[int] = set()
    for index, line in enumerate(lines):
        if 0 < len(line) <= _ROMAN_HEADING_MAX_LEN:
            core = line.strip()
            match = _ROMAN_ONLY_RE.fullmatch(core)
            if match is not None:
                value = _roman_value(match.group(1))
                if value is not None:
                    candidates.append((index, core))
                    values.add(value)
    roman_lines = frozenset(values)
    for index, core in candidates:
        heading = _standalone_roman(core, roman_lines)
        if heading is not None:
            line = lines[index]
            lead = line[:len(line) - len(line.lstrip())]
            lines[index] = lead + heading + line[len(line.rstrip()):]


def _is_english(language: object) -> bool:
    return isinstance(language, str) and language.strip().lower() in _ENGLISH_ALIASES


def supported_languages() -> tuple[str, ...]:
    """Languages that have a full written-form rule set.

    Returns
    -------
    tuple[str, ...]
        Language names as the app stores them. Any other language (including
        "Auto") is still accepted by :func:`normalize_for_speech` and receives
        the language-neutral cleanups only.
    """
    return _FULL_RULESET_LANGUAGES


def normalize_for_speech(text: str, language: str = "English") -> str:
    """Rewrites written forms a TTS model misreads into speakable text.

    Parameters
    ----------
    text : str
        Cleaned chapter text (paragraphs separated by blank lines).
    language : str
        Book language as the app stores it ("English", "Chinese", "Auto", ...).
        English gets the full rule set; every other value gets only the
        language-neutral cleanups (footnote markers, URLs, symbol noise,
        repeated punctuation, superscripts).

    Returns
    -------
    str
        The normalised text. Line and paragraph structure is identical to the
        input; the function is idempotent and never raises.
    """
    if not isinstance(text, str):
        return "" if text is None else str(text)
    if not text:
        return text
    try:
        english = _is_english(language)
        lines = text.split("\n")
        for index, line in enumerate(lines):
            if not line:
                continue
            try:
                lines[index] = _process_line(line, english)
            except Exception:  # noqa: BLE001 - leave the line as written
                logger.debug("speech_text failed on a line; left unchanged", exc_info=True)
        if english:
            _convert_roman_headings(lines)
        return "\n".join(lines)
    except Exception:  # noqa: BLE001 - never break the pipeline over text polish
        logger.debug("speech_text failed; text left unchanged", exc_info=True)
        return text
