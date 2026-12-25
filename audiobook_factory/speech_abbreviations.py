"""Speech rewriting rules for abbreviations ("Dr.", "St.") and Roman numerals ("Chapter IV", "Henry VIII")."""
from __future__ import annotations

import re

from audiobook_factory.speech_words import _cardinal, _ordinal, _roman_value


# Label words after which a roman numeral is a plain number (cardinal).
_ROMAN_LABELS: frozenset[str] = frozenset({
    "chapter", "chapters", "chap", "ch", "part", "parts", "book", "books",
    "volume", "volumes", "vol", "vols", "act", "acts", "scene", "scenes",
    "section", "sections", "sec", "appendix", "appendices", "canto", "cantos",
    "episode", "episodes", "lesson", "lecture", "stanza", "article", "title",
    "phase", "stage", "type", "class", "grade", "mark", "tier", "category",
    "schedule", "psalm", "sonnet", "figure", "fig", "table", "plate", "unit",
    "module", "round", "tome", "interlude", "apollo", "saturn", "vatican",
    "wrestlemania", "olympiad",
})

# Labels that may legitimately end with a period ("Vol. IV").
_ROMAN_LABELS_DOTTED: frozenset[str] = frozenset(
    {"chap", "ch", "vol", "vols", "sec", "fig"}
)

# Labels after which a single capital I / V / X is trusted to be a numeral.
_ROMAN_STRONG: frozenset[str] = frozenset({
    "chapter", "chapters", "chap", "part", "parts", "book", "books",
    "volume", "volumes", "vol", "act", "acts", "scene", "scenes", "section",
    "sections", "canto", "cantos", "episode", "episodes", "lesson", "lecture",
    "stanza", "article", "title", "psalm", "sonnet", "saturn", "appendix",
    "appendices",
})

# Two-word labels; the numeral after them is always a number.
_ROMAN_LABELS_2: frozenset[str] = frozenset({"world war", "super bowl"})
_REGNAL_TITLES: frozenset[str] = frozenset({
    "King", "Queen", "Pope", "Emperor", "Empress", "Tsar", "Czar", "Tsarina",
    "Kaiser", "Sultan", "Pharaoh", "Prince", "Princess", "Duke", "Duchess",
    "Earl", "Count", "Countess", "Baron", "Archduke", "Shah", "Caliph",
    "Emir", "Khan", "Patriarch", "Antipope", "Lord", "Elector", "Margrave",
})
_REGNAL_NAMES: frozenset[str] = frozenset({
    "Henry", "Louis", "Charles", "George", "Edward", "Elizabeth", "William",
    "James", "Richard", "John Paul", "John", "Paul", "Pius", "Benedict",
    "Leo", "Gregory", "Innocent", "Clement", "Urban", "Alexander",
    "Nicholas", "Peter", "Catherine", "Mary", "Philip", "Philippe",
    "Frederick", "Friedrich", "Ferdinand", "Francis", "Franz Joseph",
    "Franz", "Napoleon", "Victor Emmanuel", "Wilhelm", "Ivan", "Constantine",
    "Ramses", "Ramesses", "Rameses", "Thutmose", "Amenhotep", "Ptolemy",
    "Seti", "Darius", "Xerxes", "Artaxerxes", "Cyrus", "Alfonso", "Carlos",
    "Juan Carlos", "Felipe", "Henri", "Leopold", "Albert", "Baldwin", "Otto",
    "Conrad", "Rudolf", "Maximilian", "Gustav", "Gustavus", "Christian",
    "Haakon", "Olaf", "Olav", "Harald", "Harold", "Carl", "Oscar", "Stephen",
    "Edmund", "Ethelred", "Robert", "David", "Kamehameha", "Selim",
    "Suleiman", "Mehmed", "Murad", "Justinian", "Theodosius", "Basil",
    "Michael", "Manuel", "Boris", "Vladimir", "Sigismund", "Casimir",
    "Augustus", "Umberto", "Pedro", "Isabella", "Anne", "Margaret",
    "Margrethe", "Rainier", "Hussein", "Abdullah", "Faisal", "Hassan",
    "Mohammed", "Rama", "Alexios", "Mithridates", "Antiochus", "Seleucus",
    "Demetrius", "Shapur", "Sixtus", "Julius", "Adrian", "Hadrian", "Martin",
    "Celestine", "Boniface", "Honorius", "Eugene", "Callixtus", "Victor",
    "Sylvester", "Anastasius", "Felix", "Lothair", "Pepin", "Clovis",
    "Dagobert", "Theodoric", "Canute", "Cnut", "Sweyn", "Duncan", "Kenneth",
    "Menelik", "Akbar", "Victoria", "Joseph", "Humbert", "Christina",
    "Eric", "Erik", "Magnus", "Valdemar", "Sancho", "Ramiro", "Afonso",
})

# Abbreviations expanded only directly before a capitalised name.
_TITLE_ABBREVIATIONS: dict[str, str] = {
    "Prof": "Professor", "Gen": "General", "Capt": "Captain",
    "Lt": "Lieutenant", "Sgt": "Sergeant", "Rev": "Reverend",
    "Hon": "Honorable", "Gov": "Governor", "Sen": "Senator",
    "Rep": "Representative", "Col": "Colonel", "Cmdr": "Commander",
    "Maj": "Major", "Cpl": "Corporal", "Pvt": "Private", "Adm": "Admiral",
    "Supt": "Superintendent", "Det": "Detective", "Insp": "Inspector",
    "Pres": "President", "Mt": "Mount", "Ft": "Fort", "Msgr": "Monsignor",
    "Brig": "Brigadier", "Fr": "Father",
}

# Abbreviations that follow a name; their period may also end the sentence.
_TAIL_ABBREVIATIONS: dict[str, str] = {
    "Jr": "Junior", "Sr": "Senior", "Inc": "Incorporated", "Ltd": "Limited",
    "Corp": "Corporation", "Co": "Company", "Bros": "Brothers",
    "Esq": "Esquire", "Ave": "Avenue", "Blvd": "Boulevard", "Rd": "Road",
}
_REFERENCE_ABBREVIATIONS: dict[str, str] = {
    "Fig": "Figure", "Vol": "Volume", "Ch": "Chapter", "Chap": "Chapter",
    "Sec": "Section",
}

# Capitalised words that can precede "St." without making it a street.
_NOT_STREET_WORDS: frozenset[str] = frozenset({
    "The", "In", "At", "On", "To", "From", "Of", "A", "An", "And", "But",
    "For", "Near", "By", "With", "Is", "Was", "Dear", "Old", "Poor", "Good",
    "Blessed", "Like", "As", "When", "Then", "If", "Not", "Or", "So", "That",
    "This", "Did", "Had", "Has", "Where", "Our", "His", "Her", "My", "Now",
    "Yet", "Before", "After", "Since", "Until", "While", "Because", "Though",
    "Although", "Into", "Toward", "Towards", "Through", "Visit", "See",
})

# All-caps tokens that keep their capitals inside a converted all-caps run.
# Ambiguous ones ("US", "IT", "AM", "AD", "WHO", "LA") are deliberately absent.
_KNOWN_ACRONYMS: frozenset[str] = frozenset({
    "USA", "UK", "EU", "UN", "FBI", "CIA", "NSA", "NASA", "NATO", "UFO",
    "DNA", "RNA", "TV", "CEO", "CFO", "CTO", "VIP", "ID", "OK", "AI", "PC",
    "CD", "DVD", "GPS", "ATM", "HIV", "AIDS", "IQ", "DC", "NYC", "UAE",
    "USSR", "BBC", "CNN", "IBM", "MIT", "UCLA", "NYPD", "LAPD", "SWAT",
    "POW", "AWOL", "RSVP", "ASAP", "DIY", "FAQ", "HR", "PR", "PM", "BC",
    "BCE", "KGB", "IRA", "IRS", "SOS", "RAF", "SS", "UV", "PDF", "URL",
    "USB", "CPU", "GPU", "RAM", "API", "HQ", "ER", "ICU", "MRI", "DJ", "MC",
    "MP", "VP", "PHD", "YMCA", "NFL", "NBA", "FIFA", "UNESCO", "OPEC",
    "WWII", "WWI", "GDP", "ETA", "RIP", "LED", "LCD", "SUV", "RV", "AC",
    "ESP", "PTSD", "ADHD", "OCD", "LGBT", "NGO", "EMP", "ROTC", "GI",
})
_US_FOLLOWERS: frozenset[str] = frozenset({
    "ARMY", "NAVY", "AIR", "MARINE", "MARINES", "GOVERNMENT", "MILITARY",
    "EMBASSY", "DOLLAR", "DOLLARS", "CITIZEN", "CITIZENS", "SENATE",
    "CONGRESS", "PRESIDENT", "TROOPS", "FORCES", "SOLDIERS", "BORDER",
    "COAST", "STATE", "DEPARTMENT", "SUPREME", "CONSTITUTION", "MARSHAL",
    "MARSHALS", "ATTORNEY", "CAPITOL", "TREASURY", "MINT", "POSTAL", "MAIL",
})
_ABBR_RE = re.compile(
    r"(?<![\w.&])(?:"
    r"(?P<title>" + "|".join(_TITLE_ABBREVIATIONS) + r")\.(?=\s+[A-Z])"
    r"|(?P<st>St)\."
    r"|(?P<tail>" + "|".join(_TAIL_ABBREVIATIONS) + r")\."
    r"|(?P<etc>[Ee]tc)(?:\.|(?=[,;)]))"
    r"|(?P<eg>[Ee]\.\s?g|[Ii]\.\s?e)\.(?P<egcomma>,)?"
    r"|(?P<vs>[Vv]s)\.?(?![\w.])"
    r"|(?P<v>v)\.(?=\s+[A-Z])"
    r"|(?P<approx>[Aa]pprox)\."
    r"|(?P<aka>a\.k\.a)\.?(?![\w.])"
    r"|(?P<cf>cf)\.(?=\s)"
    r"|(?P<viz>viz)\.(?=\s)"
    r"|(?P<etal>et al)\."
    r"|(?P<ref>" + "|".join(_REFERENCE_ABBREVIATIONS) + r")\.(?=\s?(?:\d|[IVXLC]+\b))"
    r"|(?P<with>w/o|w/)(?=\s?[A-Za-z])"
    r")"
)

# Abbreviations that only mean something before a number ("p. 47", "c. 1900").
_ABBR_DIGIT_RE = re.compile(
    r"(?P<pp>p(?<![\w.&]p)p?)\.(?=\s?\d)"
    r"|(?P<circa>c(?<![\w.&]c)a?)\.(?=\s?[12]?\d{3}\b)"
)

# Token gate: the alternation above only runs on lines holding one of these
# whitespace-delimited tokens (punctuation around them is blanked first).
_ABBR_TOKENS: frozenset[str] = frozenset(
    [key + "." for key in _TITLE_ABBREVIATIONS]
    + [key + "." for key in _TAIL_ABBREVIATIONS]
    + [key + "." for key in _REFERENCE_ABBREVIATIONS]
    + [
        "St.", "etc.", "Etc.", "etc", "Etc", "e.g.", "E.g.", "i.e.", "I.e.", "e.g", "i.e",
        "vs", "vs.", "Vs", "Vs.", "v.", "approx.", "Approx.", "a.k.a.",
        "a.k.a", "cf.", "viz.", "al.",
    ]
)
_ABBR_PUNCT_TABLE: dict[int, str] = {ord(c): " " for c in "()[]\"',;:!?-“”‘’"}
_AFTER_END_RE = re.compile(r"[\"'’”)\]]*\s*$")
_AFTER_AMBIGUOUS_RE = re.compile(r"[\"'’”)\]]*\s+[\"'‘“(\[]*[A-Z]")
_NAME_BEFORE_RE = re.compile(r"(?:[A-Z][\w'’-]*,?|&|and)\s$")
_CAP_WORD_BEFORE_RE = re.compile(r"([A-Z][\w'’-]*)\s$")
_ORDINAL_BEFORE_RE = re.compile(
    r"(?:\d(?:st|nd|rd|th)|\b(?:[a-z]+-)?(?:first|second|third|fourth|fifth"
    r"|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|[a-z]+teenth"
    r"|[a-z]+tieth|hundredth))\s$"
)
_SAINT_AFTER_RE = re.compile(r"\s+[A-Z][a-z]")


def _tail_period(after: str) -> str | None:
    """Decides what becomes of an expanded abbreviation's period.

    Returns "." when the abbreviation closes the line, "" when the sentence
    plainly continues, and None when a capitalised word follows (the period
    may or may not end the sentence).
    """
    if _AFTER_END_RE.match(after):
        return "."
    if _AFTER_AMBIGUOUS_RE.match(after):
        return None
    return ""


def _abbr_sub(match: re.Match) -> str:
    kind = match.lastgroup
    whole = match.group(0)
    text = match.string
    after = text[match.end():match.end() + 16]

    if kind == "title":
        return _TITLE_ABBREVIATIONS[match.group("title")]
    if kind == "st":
        before = text[max(0, match.start() - 32):match.start()]
        cap = _CAP_WORD_BEFORE_RE.search(before)
        street = bool(_ORDINAL_BEFORE_RE.search(before)) or (
            cap is not None and cap.group(1) not in _NOT_STREET_WORDS
        )
        saint = _SAINT_AFTER_RE.match(after) is not None
        if saint and not street:
            return "Saint"
        if street and not saint:
            period = _tail_period(after)
            return whole if period is None else "Street" + period
        return whole
    if kind == "tail":
        before = text[max(0, match.start() - 32):match.start()]
        if not _NAME_BEFORE_RE.search(before):
            return whole
        period = _tail_period(after)
        if period is None:
            return whole
        return _TAIL_ABBREVIATIONS[match.group("tail")] + period
    if kind == "etc":
        period = _tail_period(after)
        word = "Et cetera" if match.group("etc")[0] == "E" else "et cetera"
        return word + ("." if period is None else period)
    if kind in ("eg", "egcomma"):
        abbr = match.group("eg")
        words = "for example" if abbr[0] in "eE" else "that is"
        if abbr[0].isupper():
            words = words.capitalize()
        return words + ("" if after[:1] in ",;:)" and not match.group("egcomma") else ",")
    if kind == "vs":
        return "Versus" if match.group("vs")[0] == "V" else "versus"
    if kind == "v":
        before = text[max(0, match.start() - 32):match.start()]
        return "versus" if _CAP_WORD_BEFORE_RE.search(before) else whole
    if kind == "approx":
        period = _tail_period(after)
        word = "Approximately" if match.group("approx")[0] == "A" else "approximately"
        return word + ("." if period == "." else "")
    if kind == "aka":
        return "also known as"
    if kind == "cf":
        return "compare"
    if kind == "viz":
        return "namely"
    if kind == "etal":
        period = _tail_period(after)
        return "and others" + ("." if period is None else period)
    if kind == "ref":
        return _REFERENCE_ABBREVIATIONS[match.group("ref")]
    if kind == "with":
        word = "without" if match.group("with") == "w/o" else "with"
        return word if after[:1] == " " else word + " "
    return whole


def _abbr_digit_sub(match: re.Match) -> str:
    if match.lastgroup == "circa":
        return "circa"
    return "pages" if match.group("pp") == "pp" else "page"


def _has_abbreviation(text: str) -> bool:
    """Cheap test for whether ``_ABBR_RE`` could match anywhere in ``text``."""
    if ("." in text or "etc" in text) and not _ABBR_TOKENS.isdisjoint(
        text.translate(_ABBR_PUNCT_TABLE).split()
    ):
        return True
    return "vs" in text or "Vs" in text or "w/" in text or "e. g" in text or "i. e" in text


def _fix_abbreviations(text: str) -> str:
    return _ABBR_RE.sub(_abbr_sub, text)


def _fix_number_abbreviations(text: str) -> str:
    if "p." in text or "c." in text or "ca." in text:
        text = _ABBR_DIGIT_RE.sub(_abbr_digit_sub, text)
    return text


# A numeral token that follows whitespace; the word before it decides its fate.
_ROMAN_TOKEN_RE = re.compile(r"[IVXLC](?<=\s[IVXLC])[IVXLC]*(?![\w]|-\w)")
_ROMAN_ONLY_RE = re.compile(r"([IVXLC]+)([.:]?)")
_ROMAN_HEADING_MAX_LEN: int = 16
_ROMAN_I_FOLLOW_RE = re.compile(
    r"\s*$|[.,:;!?)\]\"”]|\s+[-–—:]|\s+(?:of|and|to|through|or|&)\b"
)
_REGNAL_I_FOLLOW_RE = re.compile(
    r"\s*$|[.,:;!?)\]\"”]|['’]s\b"
    r"|\s+(?:of|and|was|were|is|who|in|to|as|at|by|on|or|died|reigned|ruled"
    r"|became|succeeded|from|with|for)\b"
)
_SINGLE_NUMERAL_BLOCK_RE = re.compile(r"\.?\s+[A-Z]")

# "the part I played": a determiner before the label means "I" is the pronoun.
_LABEL_DETERMINERS: frozenset[str] = frozenset({
    "the", "a", "an", "this", "that", "my", "his", "her", "your", "our",
    "their", "every", "each", "which", "what", "whatever", "no", "only",
    "first", "last", "best", "same", "one",
})
_ROMAN_LIST_CONNECTIVES: frozenset[str] = frozenset(
    {"and", "to", "through", "&", "or"}
)
_ROMAN_LETTERS: frozenset[str] = frozenset("IVXLC")
_OPENING_PUNCT: str = "\"'“‘([{"
_ROMAN_LIST_BEFORE_RE = re.compile(
    r"\b(?P<label>(?i:chapters|parts|books|volumes|acts|scenes|sections"
    r"|appendices|cantos|episodes))\s+"
    r"(?:[IVXLC]+\s*(?:,\s*and\b|,|\band\b|\bto\b|\bthrough\b|&|\bor\b)\s*)+$"
)
_ROMAN_STANDALONE_UNSAFE: frozenset[str] = frozenset({"XX", "XXX"})


def _roman_after_label(
    token: str, label: str, words: list[str], after: str
) -> str | None:
    """Cardinal words for a numeral that follows a label word, or None."""
    if not (label.islower() or label.isupper() or label.istitle()):
        return None
    value = _roman_value(token)
    if value is None:
        return None
    key = label.lower()
    if len(token) == 1:
        if key in _ROMAN_LABELS_2:
            if token == "I" and label.islower():
                return None                           # "the world war I mean"
        elif token not in "IVX" or label.islower() or key not in _ROMAN_STRONG:
            return None
        elif token == "I":
            if not _ROMAN_I_FOLLOW_RE.match(after):
                return None
            if len(words) >= 2 and words[-2].lower() in _LABEL_DETERMINERS:
                return None
        elif key in ("appendix", "appendices"):
            return None
    spoken = _cardinal(value)
    return spoken.upper() if label.isupper() else spoken


def _is_name_word(word: str) -> bool:
    """True for a capitalised ASCII word such as "Henry" or "Paul"."""
    return len(word) > 1 and word.isascii() and word.isalpha() and word.istitle()


def _roman_regnal(token: str, context: list[str], after: str) -> str | None:
    """"the fourteenth" for a numeral that follows a regnal name, or None."""
    if not set(token) <= {"I", "V", "X"}:
        return None
    value = _roman_value(token)
    if value is None:
        return None
    words: list[str] = []
    for word in reversed(context[-4:]):
        if not _is_name_word(word):
            break
        words.insert(0, word)
    if not words:
        return None
    last = words[-1]
    if last in _REGNAL_TITLES:
        return None
    titled = any(w in _REGNAL_TITLES for w in words[:-1])
    named = last in _REGNAL_NAMES or " ".join(words[-2:]) in _REGNAL_NAMES
    if not (titled or named):
        return None
    if len(token) == 1:
        if token == "I":
            if not titled or not _REGNAL_I_FOLLOW_RE.match(after):
                return None
        elif not titled and _SINGLE_NUMERAL_BLOCK_RE.match(after):
            return None
    return "the " + _ordinal(value)


def _roman_list_item(token: str, before: str) -> str | None:
    """Cardinal for a later numeral of "Chapters IV, V and VI", or None."""
    found = _ROMAN_LIST_BEFORE_RE.search(before)
    if found is None or (len(token) == 1 and token not in "IVX"):
        return None
    value = _roman_value(token)
    if value is None:
        return None
    spoken = _cardinal(value)
    return spoken.upper() if found.group("label").isupper() else spoken


def _roman_token_sub(match: re.Match) -> str:
    token = match.group(0)
    text = match.string
    start = match.start()
    if len(token) == 1:
        # Fast path for the pronoun "I": a single-letter numeral needs a
        # capitalised word (label or regnal name) or a list connective before it.
        cut = text.rfind(" ", 0, start - 1) + 1
        previous = text[cut:start - 1].lstrip(_OPENING_PUNCT)
        if previous and not previous[0].isupper():
            if previous not in _ROMAN_LIST_CONNECTIVES:
                return token
    before = text[max(0, start - 64):start]
    words = [word.lstrip(_OPENING_PUNCT) for word in before.split()]
    if not words or not words[-1]:
        return token
    after = text[match.end():match.end() + 24]
    last = words[-1]
    dot = last.endswith(".")
    word1 = last[:-1] if dot else last
    if word1.isascii() and word1.isalpha():
        key = word1.lower()
        label: str | None = None
        if (
            not dot and len(words) >= 2
            and (words[-2].lower() + " " + key) in _ROMAN_LABELS_2
        ):
            label = words[-2] + " " + word1
        elif key in _ROMAN_LABELS and (not dot or key in _ROMAN_LABELS_DOTTED):
            label = word1
        if label is not None:
            return _roman_after_label(token, label, words, after) or token
        if not dot and word1[0].isupper():
            regnal = _roman_regnal(token, words, after)
            if regnal is not None:
                return regnal
    if last in _ROMAN_LIST_CONNECTIVES or last.endswith(","):
        # Only "<numeral>, <numeral>" / "<numeral> and <numeral>" can be a list.
        earlier = last[:-1] if last.endswith(",") else (words[-2] if len(words) > 1 else "")
        if earlier.rstrip(",") and set(earlier.rstrip(",")) <= _ROMAN_LETTERS:
            return _roman_list_item(token, before) or token
    return token


def _fix_roman_numerals(text: str) -> str:
    return _ROMAN_TOKEN_RE.sub(_roman_token_sub, text)


def _standalone_roman(core: str, roman_lines: frozenset[int]) -> str | None:
    """Words for a heading line that is only a roman numeral, or None."""
    match = _ROMAN_ONLY_RE.fullmatch(core)
    if match is None:
        return None
    token = match.group(1)
    value = _roman_value(token)
    if value is None:
        return None
    safe = (
        len(token) >= 2 and set(token) <= {"I", "V", "X"}
        and token not in _ROMAN_STANDALONE_UNSAFE
    )
    # Ambiguous numerals ("I", "X", "C", "XXX") need a neighbour in the
    # sequence elsewhere in the text to count as section headings.
    if not safe and (value - 1) not in roman_lines and (value + 1) not in roman_lines:
        return None
    return _cardinal(value).capitalize() + match.group(2)
