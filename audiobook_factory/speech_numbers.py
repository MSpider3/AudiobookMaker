"""Speech rewriting rules for dates, times, money, percentages, years, ordinals, fractions, units and plain numbers."""
from __future__ import annotations

import re

from audiobook_factory.speech_abbreviations import _AFTER_END_RE
from audiobook_factory.speech_words import (
    _BAD_BEFORE, _D1, _FOUR_DIGIT_RE, _NA, _NB, _NUM, _NUM_START, _ONES, _SUPERSCRIPTS, _THREE_DIGIT_RE,
    _TIDY_SPACES_RE, _YEAR, _cardinal, _contains_any, _digits, _ordinal, _say_number, _under_thousand,
    _year,
)


_DECADE_WORDS: dict[str, str] = {
    "2": "twenties", "3": "thirties", "4": "forties", "5": "fifties",
    "6": "sixties", "7": "seventies", "8": "eighties", "9": "nineties",
}
_MONTHS_FULL: frozenset[str] = frozenset({
    "January", "February", "March", "April", "May", "June", "July", "August",
    "September", "October", "November", "December",
})
_MONTH_ABBR: dict[str, str] = {
    "Jan": "January", "Feb": "February", "Mar": "March", "Apr": "April",
    "Jun": "June", "Jul": "July", "Aug": "August", "Sep": "September",
    "Sept": "September", "Oct": "October", "Nov": "November",
    "Dec": "December",
}
_MONTH_FULL_ALT: str = (
    "January|February|March|April|May|June|July|August|September|October"
    "|November|December"
)
_MONTH_ALT: str = (
    _MONTH_FULL_ALT + "|Sept|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec"
)

# symbol -> (singular, plural, sub-unit singular, sub-unit plural)
_CURRENCIES: dict[str, tuple[str, str, str | None, str | None]] = {
    "$": ("dollar", "dollars", "cent", "cents"),
    "£": ("pound", "pounds", "penny", "pence"),
    "€": ("euro", "euros", "cent", "cents"),
    "¥": ("yen", "yen", None, None),
    "₹": ("rupee", "rupees", "paisa", "paise"),
}
_CURRENCY_PREFIXES: dict[str, str] = {
    "US": "U.S.", "USD": "U.S.", "A": "Australian", "AU": "Australian",
    "C": "Canadian", "CA": "Canadian", "NZ": "New Zealand", "HK": "Hong Kong",
}
_CURRENCY_CODES: dict[str, tuple[str, str]] = {
    "USD": ("U.S. dollar", "U.S. dollars"), "EUR": ("euro", "euros"),
    "GBP": ("pound", "pounds"), "JPY": ("yen", "yen"),
    "INR": ("rupee", "rupees"),
}
_MAGNITUDE_LETTERS: dict[str, str] = {
    "k": "thousand", "K": "thousand", "m": "million", "M": "million",
    "MM": "million", "b": "billion", "B": "billion", "bn": "billion",
    "Bn": "billion",
}

# Fraction denominators that are always read as a fraction ("3/4"), and
# those that need a supporting cue ("2/5 of", mixed "1 3/10").
_FRACTION_ALWAYS: frozenset[int] = frozenset({2, 3, 4, 8, 16})
_FRACTION_CUED: frozenset[int] = frozenset({5, 6, 10, 32, 100})
_FRACTION_NAMES: dict[int, tuple[str, str]] = {
    2: ("half", "halves"), 3: ("third", "thirds"), 4: ("quarter", "quarters"),
    5: ("fifth", "fifths"), 6: ("sixth", "sixths"), 8: ("eighth", "eighths"),
    10: ("tenth", "tenths"), 16: ("sixteenth", "sixteenths"),
    32: ("thirty-second", "thirty-seconds"),
    100: ("hundredth", "hundredths"),
}
_UNICODE_FRACTIONS: dict[str, tuple[int, int]] = {
    "½": (1, 2), "⅓": (1, 3), "⅔": (2, 3), "¼": (1, 4), "¾": (3, 4),
    "⅛": (1, 8), "⅜": (3, 8), "⅝": (5, 8), "⅞": (7, 8), "⅕": (1, 5),
    "⅖": (2, 5), "⅗": (3, 5), "⅘": (4, 5), "⅙": (1, 6), "⅚": (5, 6),
}

# Unit abbreviations that are unambiguous after a number. Single letters
# ("m", "g", "s", "l") and "in" are deliberately absent.
_UNITS: dict[str, tuple[str, str]] = {
    "km": ("kilometer", "kilometers"), "cm": ("centimeter", "centimeters"),
    "mm": ("millimeter", "millimeters"), "kg": ("kilogram", "kilograms"),
    "mg": ("milligram", "milligrams"), "ml": ("milliliter", "milliliters"),
    "mL": ("milliliter", "milliliters"),
    "km/h": ("kilometer per hour", "kilometers per hour"),
    "kph": ("kilometer per hour", "kilometers per hour"),
    "mph": ("mile per hour", "miles per hour"), "ft": ("foot", "feet"),
    "lb": ("pound", "pounds"), "lbs": ("pound", "pounds"),
    "oz": ("ounce", "ounces"), "yd": ("yard", "yards"),
    "yds": ("yard", "yards"), "Hz": ("hertz", "hertz"),
    "kHz": ("kilohertz", "kilohertz"), "MHz": ("megahertz", "megahertz"),
    "GHz": ("gigahertz", "gigahertz"), "KB": ("kilobyte", "kilobytes"),
    "MB": ("megabyte", "megabytes"), "GB": ("gigabyte", "gigabytes"),
    "TB": ("terabyte", "terabytes"), "kW": ("kilowatt", "kilowatts"),
    "MW": ("megawatt", "megawatts"),
    "kWh": ("kilowatt hour", "kilowatt hours"), "hr": ("hour", "hours"),
    "hrs": ("hour", "hours"), "min": ("minute", "minutes"),
    "mins": ("minute", "minutes"), "sec": ("second", "seconds"),
    "secs": ("second", "seconds"), "yr": ("year", "years"),
    "yrs": ("year", "years"),
}
_MONTH_KEYS: tuple[str, ...] = (
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct",
    "Nov", "Dec",
)
_DATE_MDY_RE = re.compile(
    r"(?<![\w.])(?P<mon>" + _MONTH_ALT + r")(?P<dot>\.)?\s+(?P<day>\d{1,2})"
    r"(?P<suf>st|nd|rd|th)?(?:(?P<sep>,?\s+)(?P<year>[12]\d{3}))?"
    r"(?![\w%°]|[.,:/-]\d|\s?[ap]\.?m\b)"
)
_DATE_DMY_RE = re.compile(
    r"(?P<day>" + _D1 + r"\d?)(?P<suf>st|nd|rd|th)?(?P<of>\s+of)?\s+"
    r"(?P<mon>" + _MONTH_ALT + r")(?![A-Za-z])(?P<dot>\.)?"
    r"(?:(?P<sep>,?\s+)(?P<year>[12]\d{3})(?![\w%°]|[.,:/-]\d))?"
)
_DATE_MY_RE = re.compile(
    r"(?<![\w.])(?P<mon>" + _MONTH_ALT + r")(?P<dot>\.)?(?P<sep>,?\s+)"
    r"(?P<year>" + _YEAR + r")(?![\w%°'’]|[.,:/-]\d)"
)
_THE_BEFORE_RE = re.compile(r"\b[Tt]he\s$")
_MERIDIEM: str = r"[ap]\.m\.?|[AP]\.M\.?|[ap]m|[AP]M"
_MERIDIEM_GATE_RE = re.compile(r"\d\s?[apAP]\.?[mM]")
_TIME_MERIDIEM_RE = re.compile(
    r"(?P<h>" + _D1 + r"\d?)[:.](?P<m>\d{2})(?P<sp>\s?)"
    r"(?P<mer>" + _MERIDIEM + r")(?![A-Za-z])"
)
_TIME_RE = re.compile(
    r"(?P<h>" + _D1 + r"\d?):(?P<m>\d{2})(?![\w:%°]|[.,/-]\d)"
)
_HOUR_MERIDIEM_RE = re.compile(
    r"(?P<h>" + _D1 + r"\d?)(?P<sp>\s?)(?P<mer>" + _MERIDIEM + r")(?![A-Za-z])"
)
_MAGNITUDE_WORDS: str = r"hundred|thousand|million|billion|trillion"
_CURRENCY_GATE_RE = re.compile(r"[$£€¥₹]")
_CURRENCY_RE = re.compile(
    r"(?<![\w$£€¥₹.,/:-])(?P<pre>USD|US|AU|A|CA|C|NZ|HK)?(?P<sym>[$£€¥₹])\s?"
    r"(?P<num>" + _NUM + r")"
    r"(?:\s?[-–]\s?(?P=sym)?(?P<num2>" + _NUM + r"))?"
    r"(?:\s(?P<magw>" + _MAGNITUDE_WORDS + r")|(?P<magl>MM|[bB]n|[kKmMbB]))?"
    r"(?![\w]|[.,:/-]\d)"
)
_CURRENCY_CODE_RE = re.compile(
    r"(?P<num>" + _NUM_START + r")(?:\s(?P<magw>" + _MAGNITUDE_WORDS + r"))?"
    r"\s?(?P<code>USD|EUR|GBP|JPY|INR)(?![\w])"
)
_CURRENCY_CODE_PRE_RE = re.compile(
    r"(?<![\w$])(?P<code>USD|EUR|GBP|JPY|INR)\s?(?P<num>" + _NUM + r")"
    r"(?:\s(?P<magw>" + _MAGNITUDE_WORDS + r")\b)?" + _NA
)
_CENT_SIGN_RE = re.compile(r"(?P<num>" + _D1 + r"\d*)\s?¢")
_ARTICLE_BEFORE_RE = re.compile(r"\b(?:[Aa]n?|[Aa]nother)\s$")
_LOWER_WORD_AFTER_RE = re.compile(r"\s[a-z]")

# Nouns an amount of money commonly modifies ("a $5 bill", "two $20 notes").
_MONEY_NOUN_AFTER_RE = re.compile(
    r"\s(?:bill|note|coin|check|cheque|fine|fee|tip|bet|ticket|prize|reward"
    r"|bounty|bonus|gift|loan|deposit|budget|contract|deal|lawsuit|settlement"
    r"|investment|jackpot|mortgage|grant|donation|payment|raise|ransom|debt"
    r"|question|price|salary|profit|loss)s?\b"
)
_PERCENT_RE = re.compile(
    r"(?P<a>" + _NUM_START + r")(?:\s?%?\s?(?:[-–]|to)\s?(?P<b>" + _NUM + r"))?"
    r"\s?%(?![\w%])"
)

# A sign glued to a number. An ASCII hyphen opening a line may be a list
# bullet, so it must follow whitespace or an opening bracket/quote.
_TRAILING_PLUS_RE = re.compile(r"(?<=\d)\+(?![\w+=(])")
_SIGN_RE = re.compile(
    r"-(?<=[\s(\[\"“]-)(?<!\d\s-)(?=\d)"
    r"|-(?<![^\s(\[\"“]-)(?=\d[\d.,]*\s?[°%℃℉])"
    r"|−(?<![\w.,:/)\]%]−)(?=\d)"
    r"|\+(?<![\w+.,)\]]\+)(?=\d)"
)
_MINUS_NUMBER_RE = re.compile(
    r"(?P<n>\d(?<=\bminus \d)(?<!\d minus \d)"
    r"(?:\d{0,2}(?:,\d{3})+(?:\.\d+)?|\d*(?:\.\d+)?))" + _NA
)
_ERA_PRE_RE = re.compile(
    r"(?<![\w.])(?P<era>A\.D\.|AD)(?P<sp>\s?)(?P<year>\d{1,4})" + _NA
)
_ERA_POST_RE = re.compile(
    r"(?P<year>" + _NUM_START + r")(?P<sp>\s?)"
    r"(?P<era>B\.C\.E\.|BCE|B\.C\.|BC|A\.D\.|AD|C\.E\.|CE)(?![\w])"
)
_ERA_KEYS: tuple[str, ...] = ("BC", "B.C", "AD", "A.D", "CE", "C.E")
_CURRENCY_CODE_KEYS: tuple[str, ...] = tuple(_CURRENCY_CODES)
_DECADE_RE = re.compile(
    r"(?P<y>[12](?<![\w$£€¥₹.,/:][12])(?<!\d-[12])\d\d0)['’]?s(?![\w])"
)
_DECADE_APOS_RE = re.compile(
    r"['’](?<![" + _BAD_BEFORE + r"]['’])(?P<dec>[2-9])0['’]?s(?![\w])"
)
_DECADE_BARE_RE = re.compile(r"(?P<dec>[2-9])(?<=[\s-][2-9])0s(?![\w])")
_DECADE_CUE_BEFORE_RE = re.compile(
    r"\b(?:[Tt]he|[Hh]is|[Hh]er|[Tt]heir|[Mm]y|[Yy]our|[Oo]ur|[Ee]arly|[Ll]ate"
    r"|[Mm]id|or|and|to)[\s-]$"
)
_YEAR_START: str = (
    r"[12](?<![" + _BAD_BEFORE + r"][12])(?:(?<=1)\d{3}|(?<=2)0\d{2})"
)
_YEAR_RANGE_RE = re.compile(
    r"(?P<y1>" + _YEAR_START + r")\s?[-–]\s?(?P<y2>" + _YEAR + r"|\d{2})"
    r"(?![\w%°]|[.,:/-]\d|\s?(?:BCE?|B\.C|AD|A\.D|CE)\b)"
)
_PAGES_BEFORE_RE = re.compile(r"(?:pp\.|[Pp]ages|[Ll]ines|[Nn]os\.)\s$")

# A year (optionally "X and Y" / "X to Y"); the callback requires a year cue
# such as "in", "since" or "the summer of" before it.
_YEAR_CONTEXT_RE = re.compile(
    r"(?P<year>[12](?<![\w.,:/$£€¥₹][12])(?:(?<=1)\d{3}|(?<=2)0\d{2}))"
    r"(?:(?P<mid>\s+(?:and|or|to|through|until|till)\s+)(?P<year2>" + _YEAR + r"))?"
    r"(?![\w%°'’]|[.,:/-]\d)"
)
_YEAR_CUE_BEFORE_RE = re.compile(
    r"(?<![\w-])(?:"
    r"(?P<span>[Ff]rom|[Bb]etween)\s+"
    r"|(?:[Ii]n|[Ss]ince|[Uu]ntil|[Tt]ill|[Dd]uring|[Cc]irca|[Bb]efore|[Aa]fter)"
    r"(?:\s+(?:the\s+)?(?:year|early|late|mid|spring|summer|autumn|fall|winter)"
    r"(?:\s+of)?)?(?:\s+|-)"
    r"|(?:[Tt]he\s+)?[Yy]ear\s+(?:of\s+)?"
    r"|(?:[Ee]arly|[Ll]ate|[Mm]id)(?:\s+|-)"
    r"|(?:[Ss]pring|[Ss]ummer|[Aa]utumn|[Ff]all|[Ww]inter|[Cc]lass|"
    + _MONTH_FULL_ALT + r")\s+of\s+"
    r")$"
)

# Last word a year cue can end with (quick reject before the regex above).
_YEAR_CUE_LAST_WORDS: frozenset[str] = frozenset({
    "in", "since", "until", "till", "during", "circa", "before", "after",
    "year", "early", "late", "mid", "of", "from", "between",
})
_YEAR_FOLLOW_RE = re.compile(
    r"\s*$|[.,;:!?)\]\"”…]|\s+[-–—(\[\"“]|\s+[A-Z][a-z]"
    r"|\s+(?:and|or|but|when|while|the|a|an|he|she|it|they|we|I|you|his|her"
    r"|their|was|were|is|had|has|at|on|as|with|by|for|to|that|this|there"
    r"|after|before|until|because|so|then|in|if|than|through|under|during"
    r"|did|would|could|will|saw|came|brought|marked)\b"
)
_CUE_RANGE_RE = re.compile(
    r"(?P<a>" + _D1 + r"\d{0,3})\s?[-–]\s?(?P<b>\d{1,4})" + _NA
)
_RANGE_CUE_BEFORE_RE = re.compile(
    r"\b(?:[Pp]ages|[Cc]hapters|[Vv]erses|[Ll]ines|[Aa]ges|[Aa]ged|[Ss]ections"
    r"|[Vv]olumes|[Rr]ooms|[Nn]umbers)\s+$"
)
_ORDINAL_GATE_RE = re.compile(r"\d(?:st|nd|rd|th|ST|ND|RD|TH)")
_ORDINAL_RE = re.compile(
    r"(?P<n>\d(?<![\w.,/:$£€¥₹]\d)(?<!\d-\d)(?:\d{0,2}(?:,\d{3})+|\d*))"
    r"(?P<suf>st|nd|rd|th|ST|ND|RD|TH)(?![\w])"
)
_FRACTION_END: str = r"(?![\w/⁄]|[.,:]\d|-\d|\stime\b)"
_FRACTION_MIXED_RE = re.compile(
    r"(?P<w>" + _D1 + r"\d{0,2})[\s-](?P<n>\d{1,2})[/⁄](?P<d>\d{1,3})" + _FRACTION_END
)
_FRACTION_RE = re.compile(
    r"(?P<n>" + _D1 + r"\d?)[/⁄](?P<d>\d{1,3})" + _FRACTION_END
)
_FRACTION_CUE_AFTER_RE = re.compile(
    r"\s+of\b|[\s-](?:inch|inches|cup|cups|mile|miles|teaspoons?|tablespoons?"
    r"|pounds?|ounces?|hours?|acres?|pints?|gallons?)\b"
)

# Before "3/4" these words make it a date or a counter, not a fraction.
_DATE_PREPOSITION_BEFORE_RE = re.compile(
    r"\b(?:[Oo]n|[Dd]ated|[Ss]ince|[Uu]ntil|[Bb]y|[Ff]rom|[Oo]f|[Pp]ages?"
    r"|[Pp]art|[Ss]tep|[Rr]ound|[Ee]pisode|[Cc]hapter|[Ss]core|[Rr]ated)\s$"
)
_UNICODE_FRACTION_CLASS: str = "[" + "".join(_UNICODE_FRACTIONS) + "]"
_UNICODE_FRACTION_GATE_RE = re.compile(_UNICODE_FRACTION_CLASS)
_UNICODE_FRACTION_RE = re.compile(
    r"(?:" + _NB + r"(?P<w>\d{1,3})\s?)?(?P<f>" + _UNICODE_FRACTION_CLASS + r")"
)
_FEET_INCHES_RE = re.compile(
    r"(?P<ft>\d(?<![\w.,:/'\"’”-]\d)\d?)['’′]\s?(?P<in>\d{1,2})(?:[\"”″]|'')(?![\w])"
)
_UNIT_ALT: str = "|".join(
    re.escape(u) for u in sorted(_UNITS, key=len, reverse=True)
)
_UNIT_RE = re.compile(
    r"(?P<a>" + _NUM_START + r")(?:\s?[-–]\s?(?P<b>" + _NUM + r"))?"
    r"(?P<sep>[ -])?(?P<unit>" + _UNIT_ALT + r")"
    r"(?P<pow>[²³])?(?P<dot>\.(?=\s+[a-z]))?(?![\w/²³°])"
)
_METER_POWER_RE = re.compile(
    r"(?P<n>" + _NUM_START + r")\s?m(?P<pow>[²³])(?![\w])"
)
_DEGREE_RE = re.compile(
    r"(?P<a>" + _NUM_START + r")(?:\s?[-–]\s?(?P<b>" + _NUM + r"))?"
    r"\s?(?:°\s?(?P<scale>[CF])?(?![A-Za-z])|(?P<sign>[℃℉]))"
)
_NUMBER_ABBR_RE = re.compile(
    r"(?<![\w.])(?P<w>Nos?|NOS?)\.\s?(?P<n>\d+)"
    r"(?P<rest>(?:(?:\s?,\s?|\s?[-–]\s?|\s+and\s+|\s+&\s+|\s+to\s+|\s+or\s+)\d+)*)"
    r"(?![\w%°]|[.:/]\d"
    r"|\s(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?|people|men"
    r"|women|times)\b)"
)
_NUMBER_REST_RE = re.compile(r"\d+|[-–]|&")
_HASH_NUMBER_RE = re.compile(r"(?<![\w#&])#(?P<n>\d{1,4})(?![\w#%°]|[.,:/-]\d)")
_PHONE_GATE_RE = re.compile(r"\d\d\d[.-]\d{4}")
_PHONE_RE = re.compile(
    _NB + r"(?:(?P<cc>\+?1)[ .-])?\(?(?P<a>\d{3})\)?[ .-]"
    r"(?P<b>\d{3})[.-](?P<c>\d{4})(?![\w]|[.,:/-]\d)"
)
_PHONE_SHORT_RE = re.compile(
    r"(?P<a>" + _D1 + r"\d{2})-(?P<b>\d{4})(?![\w]|[.,:/-]\d)"
)
_PHONE_CUE_BEFORE_RE = re.compile(
    r"\b(?:[Cc]all(?:ed|ing|s)?|[Dd]ial(?:ed|ing|s)?|[Pp]hone|[Tt]elephone"
    r"|[Tt]el\.?|[Ff]ax|[Cc]ell|[Mm]obile|[Nn]umber)\b[^\d]{0,20}$"
)
_IDENTIFIER_RE = re.compile(
    r"(?P<n>" + _D1 + r"\d{2,})(?![\w%°]|[.,:/-]\d)"
)
_IDENTIFIER_CUE_BEFORE_RE = re.compile(
    r"\b(?:(?P<short>PIN|pin|[Cc]ode|[Pp]asscode|[Cc]ombination|[Ee]xtension"
    r"|[Ee]xt\.?)|[Aa]ccount|[Aa]cct\.?|ID|[Ss]erial|[Zz]ip|ZIP|[Tt]racking"
    r"|[Bb]adge|[Ii]nvoice|[Rr]eference|[Cc]onfirmation|[Rr]outing"
    r"|[Pp]assport|[Ll]icen[sc]e)"
    r"(?:\s+(?:number|no\.|code))?\s*:?\s*#?$"
)

# Last word a cue for a digit-by-digit identifier can end with (quick reject).
_IDENTIFIER_LAST_WORDS: frozenset[str] = frozenset({
    "pin", "code", "passcode", "combination", "extension", "ext", "ext.",
    "account", "acct", "acct.", "id", "serial", "zip", "tracking", "badge",
    "invoice", "reference", "confirmation", "routing", "passport", "license",
    "licence", "number", "no.",
})
_SEPARATED_TAIL: str = r"\d{0,2}(?:,\d{3})+(?:\.\d+)?"
_SEPARATED_RE = re.compile(
    r"(?P<n>" + _D1 + _SEPARATED_TAIL + r")"
    r"(?:\s?[-–]\s?(?P<n2>\d" + _SEPARATED_TAIL + r"))?" + _NA
)
_DECIMAL_RE = re.compile(r"(?P<n>" + _D1 + r"\d*\.\d+)" + _NA)
_ROUND_RE = re.compile(
    r"(?P<n>[1-9](?<![" + _BAD_BEFORE + r"][1-9])\d{0,2}(?:000)+)" + _NA
)
_PLUS_RE = re.compile(r"(?<=\d)\s?\+\s?(?=\d)")
_TIMES_RE = re.compile(r"(?<=\d)\s?[×✕✖]\s?(?=\d)")
_DIVIDE_RE = re.compile(r"(?<=\d)\s?÷\s?(?=\d)")
_EQUALS_RE = re.compile(r"(?<=[\w)])\s=\s(?=[\w(])|(?<=\d)=(?=\d)")
_MINUS_RE = re.compile(r"(?<=\d)\s-\s(?=\d)")
_TRUE_MINUS_RE = re.compile(r"(?<=\d)\s?−\s?(?=\d)")
_PLUS_MINUS_RE = re.compile(r"±\s?(?=\d)")
_APPROX_RE = re.compile(r"≈\s?(?=\d)")
_TILDE_ABOUT_RE = re.compile(r"(?<![\w~])~\s?(?=\d)")
_TILDE_RANGE_RE = re.compile(r"(?<=\d)\s?~\s?(?=\d)")
_SECTION_SIGN_RE = re.compile(r"(§§?)\s?(?=\d)")
_AMPERSAND_RE = re.compile(r"(?<=\S)\s+&\s+(?=\S)")
_COPYRIGHT_RE = re.compile(r"(?P<word>(?i:copyright)\s?)?©\s?")
_DOUBLE_DASH_RE = re.compile(r"(?<=[^\W_])\s?-{2,3}\s?(?=[^\W_])")
_ELLIPSIS_DOUBLE_RE = re.compile(r"…(?:\s?…)+")
_SQUARED_RE = re.compile(
    r"(?<![^\W_])(?P<base>mc|[b-hj-zB-HJ-Z]|\d+)(?P<pow>[²³])(?![" + _SUPERSCRIPTS + r"])"
)


def _plural(token: str, singular: str, plural: str) -> str:
    return singular if token == "1" else plural


def _year_words(token: str) -> str | None:
    """Year reading for a digit token (commas / decimals fall back to cardinal)."""
    if token.isdigit() and token.isascii():
        return _year(int(token))
    return _say_number(token)


def _date_mdy_sub(match: re.Match) -> str:
    mon, dot, year = match.group("mon"), match.group("dot"), match.group("year")
    full = mon in _MONTHS_FULL
    day = int(match.group("day"))
    if not 1 <= day <= 31 or (full and dot):
        return match.group(0)
    if full and not match.group("suf") and not year:
        return match.group(0)                         # "January 5": leave
    if not full and not dot and not year:
        return match.group(0)                         # "Jan 5": could be a name
    out = (mon if full else _MONTH_ABBR[mon]) + " " + _ordinal(day)
    if year:
        out += match.group("sep") + _year(int(year))
    return out


def _date_dmy_sub(match: re.Match) -> str:
    mon, dot, year = match.group("mon"), match.group("dot"), match.group("year")
    suf, of = match.group("suf"), match.group("of")
    full = mon in _MONTHS_FULL
    day = int(match.group("day"))
    if not 1 <= day <= 31:
        return match.group(0)
    if not suf and not of and not year:
        return match.group(0)                         # "5 May": leave
    if not full and not dot and not year:
        return match.group(0)
    out = _ordinal(day) + " of " + (mon if full else _MONTH_ABBR[mon])
    if not of:
        before = match.string[max(0, match.start() - 5):match.start()]
        if not _THE_BEFORE_RE.search(before):
            out = "the " + out
    if year:
        out += match.group("sep") + _year(int(year))
    elif dot and (full or _AFTER_END_RE.match(match.string, match.end())):
        out += "."                                    # the period closed the sentence
    return out


def _date_my_sub(match: re.Match) -> str:
    mon, dot = match.group("mon"), match.group("dot")
    full = mon in _MONTHS_FULL
    if full == bool(dot):                              # "May." or "Jan 1920"
        return match.group(0)
    if not _YEAR_FOLLOW_RE.match(match.string, match.end()):
        return match.group(0)
    return (
        (mon if full else _MONTH_ABBR[mon]) + match.group("sep")
        + _year(int(match.group("year")))
    )


def _fix_dates(text: str) -> str:
    if not _contains_any(text, _MONTH_KEYS):
        return text
    text = _DATE_MDY_RE.sub(_date_mdy_sub, text)
    text = _DATE_DMY_RE.sub(_date_dmy_sub, text)
    return _DATE_MY_RE.sub(_date_my_sub, text)


def _meridiem(marker: str, next_char: str) -> str:
    """Normalises "am"/"pm" to "a.m."/"p.m."; other spellings are kept."""
    if marker in ("am", "pm"):
        dotted = marker[0] + ".m."
        return dotted[:-1] if next_char == "." else dotted
    return marker


def _minutes_words(minutes: int) -> str:
    if minutes < 10:
        return "oh " + _ONES[minutes]
    return _under_thousand(minutes)


def _time_meridiem_sub(match: re.Match) -> str:
    hour, minute = int(match.group("h")), int(match.group("m"))
    if not 1 <= hour <= 12 or minute > 59:
        return match.group(0)
    next_char = match.string[match.end():match.end() + 1]
    words = _cardinal(hour)
    if minute:
        words += " " + _minutes_words(minute)
    return words + " " + _meridiem(match.group("mer"), next_char)


def _time_sub(match: re.Match) -> str:
    hour, minute = int(match.group("h")), int(match.group("m"))
    if not 1 <= hour <= 23 or minute > 59:
        return match.group(0)
    if minute == 0:
        return _cardinal(hour) + (" o'clock" if hour <= 12 else " hundred")
    return _cardinal(hour) + " " + _minutes_words(minute)


def _hour_meridiem_sub(match: re.Match) -> str:
    hour = int(match.group("h"))
    if not 1 <= hour <= 12:
        return match.group(0)
    next_char = match.string[match.end():match.end() + 1]
    return _cardinal(hour) + " " + _meridiem(match.group("mer"), next_char)


def _fix_times(text: str) -> str:
    meridiem = _MERIDIEM_GATE_RE.search(text) is not None
    if meridiem:
        text = _TIME_MERIDIEM_RE.sub(_time_meridiem_sub, text)
    if ":" in text:
        text = _TIME_RE.sub(_time_sub, text)
    if meridiem:
        text = _HOUR_MERIDIEM_RE.sub(_hour_meridiem_sub, text)
    return text


def _is_attributive(match: re.Match) -> bool:
    """True for "a <amount> <noun>" ("a $5 bill", "a 10 kg bag"): unit stays singular."""
    text = match.string
    before = text[max(0, match.start() - 9):match.start()]
    return (
        _ARTICLE_BEFORE_RE.search(before) is not None
        and _LOWER_WORD_AFTER_RE.match(text, match.end()) is not None
    )


def _currency_sub(match: re.Match) -> str:
    whole = match.group(0)
    singular, plural, sub_singular, sub_plural = _CURRENCIES[match.group("sym")]
    prefix = match.group("pre")
    if prefix:
        adjective = _CURRENCY_PREFIXES[prefix]
        singular, plural = adjective + " " + singular, adjective + " " + plural
    num, num2 = match.group("num"), match.group("num2")
    magnitude = match.group("magw") or _MAGNITUDE_LETTERS.get(match.group("magl") or "")
    words = _say_number(num)
    if words is None:
        return whole
    text = match.string
    attributive = _is_attributive(match) or (
        _MONEY_NOUN_AFTER_RE.match(text, match.end()) is not None
    )
    if num2:
        words2 = _say_number(num2)
        if words2 is None:
            return whole
        amount = words + " to " + words2 + (" " + magnitude if magnitude else "")
        return amount + " " + (singular if attributive else plural)
    if magnitude:
        return words + " " + magnitude + " " + (singular if attributive else plural)
    integer, _, frac = num.replace(",", "").partition(".")
    if len(frac) == 2 and sub_singular and sub_plural:
        major, minor = int(integer), int(frac)
        parts: list[str] = []
        if major or not minor:
            parts.append(_cardinal(major) + " " + (singular if major == 1 else plural))
        if minor:
            parts.append(_cardinal(minor) + " " + (sub_singular if minor == 1 else sub_plural))
        return " and ".join(parts)
    return words + " " + (singular if num == "1" or attributive else plural)


def _currency_code_sub(match: re.Match) -> str:
    words = _say_number(match.group("num"))
    if words is None:
        return match.group(0)
    singular, plural = _CURRENCY_CODES[match.group("code")]
    magnitude = match.group("magw")
    if magnitude:
        return words + " " + magnitude + " " + plural
    return words + " " + _plural(match.group("num"), singular, plural)


def _cent_sub(match: re.Match) -> str:
    num = match.group("num")
    words = _say_number(num)
    if words is None:
        return match.group(0)
    return words + " " + _plural(num, "cent", "cents")


def _fix_currency(text: str) -> str:
    if _CURRENCY_GATE_RE.search(text):
        text = _CURRENCY_RE.sub(_currency_sub, text)
    if _contains_any(text, _CURRENCY_CODE_KEYS):
        text = _CURRENCY_CODE_RE.sub(_currency_code_sub, text)
        text = _CURRENCY_CODE_PRE_RE.sub(_currency_code_sub, text)
    if "¢" in text:
        text = _CENT_SIGN_RE.sub(_cent_sub, text)
    return text


def _range_words(low: str, high: str | None) -> str | None:
    """Words for "low" or "low to high"; None when a part cannot be worded."""
    words = _say_number(low)
    if words is None or not high:
        return words
    high_words = _say_number(high)
    if high_words is None:
        return None
    return words + " to " + high_words


def _percent_sub(match: re.Match) -> str:
    words = _range_words(match.group("a"), match.group("b"))
    if words is None:
        return match.group(0)
    return words + " percent"


def _fix_percent(text: str) -> str:
    if "%" in text:
        text = _PERCENT_RE.sub(_percent_sub, text)
    return text


def _fix_signs(text: str) -> str:
    """"-5" -> "minus 5", "+5" -> "plus 5"; later rules word the number."""
    if "+" in text:
        text = _TRAILING_PLUS_RE.sub(" plus", text)
    if "-" in text or "−" in text or "+" in text:
        text = _SIGN_RE.sub(lambda m: "plus " if m.group(0) == "+" else "minus ", text)
    return text


def _era_pre_sub(match: re.Match) -> str:
    words = _year_words(match.group("year"))
    if words is None:
        return match.group(0)
    return match.group("era") + " " + words


def _era_post_sub(match: re.Match) -> str:
    words = _year_words(match.group("year"))
    if words is None:
        return match.group(0)
    return words + " " + match.group("era")


def _decade_sub(match: re.Match) -> str:
    token = match.group("y")
    century, decade = int(token[:2]), token[2]
    if not 11 <= century <= 20:
        return match.group(0)
    if decade == "0":
        if century == 20:
            return "two thousands"
        return _under_thousand(century) + " hundreds"
    if decade == "1":
        return _under_thousand(century) + " tens"
    return _under_thousand(century) + " " + _DECADE_WORDS[decade]


def _decade_bare_sub(match: re.Match) -> str:
    before = match.string[max(0, match.start() - 8):match.start()]
    if not _DECADE_CUE_BEFORE_RE.search(before):
        return match.group(0)
    return _DECADE_WORDS[match.group("dec")]


def _year_range_sub(match: re.Match) -> str:
    first, second = int(match.group("y1")), match.group("y2")
    last = int(second)
    if len(second) == 2:
        if last <= first % 100:
            return match.group(0)
        last += first - first % 100
    elif last <= first:
        return match.group(0)
    before = match.string[max(0, match.start() - 8):match.start()]
    if _PAGES_BEFORE_RE.search(before):
        return match.group(0)
    return _year(first) + " to " + _year(last)


def _year_context_sub(match: re.Match) -> str:
    text = match.string
    if not _YEAR_FOLLOW_RE.match(text, match.end()):
        return match.group(0)
    before = text[max(0, match.start() - 40):match.start()]
    head = before.rstrip(" -")
    if head[head.rfind(" ") + 1:].lower() not in _YEAR_CUE_LAST_WORDS:
        return match.group(0)
    cue = _YEAR_CUE_BEFORE_RE.search(before)
    if cue is None:
        return match.group(0)
    first, second = int(match.group("year")), match.group("year2")
    if cue.group("span") and (not second or int(second) <= first):
        return match.group(0)                         # "from 1500" what?
    out = _year(first)
    if second:
        out += match.group("mid") + _year(int(second))
    return out


def _fix_years(text: str) -> str:
    if _contains_any(text, _ERA_KEYS):
        text = _ERA_PRE_RE.sub(_era_pre_sub, text)
        text = _ERA_POST_RE.sub(_era_post_sub, text)
    if "0s" in text or "0'" in text or "0’" in text:
        text = _DECADE_RE.sub(_decade_sub, text)
        text = _DECADE_APOS_RE.sub(lambda m: _DECADE_WORDS[m.group("dec")], text)
        text = _DECADE_BARE_RE.sub(_decade_bare_sub, text)
    if _FOUR_DIGIT_RE.search(text):
        if "-" in text or "–" in text:
            text = _YEAR_RANGE_RE.sub(_year_range_sub, text)
        text = _YEAR_CONTEXT_RE.sub(_year_context_sub, text)
    return text


def _cue_range_sub(match: re.Match) -> str:
    if int(match.group("b")) <= int(match.group("a")):
        return match.group(0)
    before = match.string[max(0, match.start() - 12):match.start()]
    if not _RANGE_CUE_BEFORE_RE.search(before):
        return match.group(0)
    return match.group("a") + " to " + match.group("b")


def _fix_cue_ranges(text: str) -> str:
    if "-" in text or "–" in text:
        text = _CUE_RANGE_RE.sub(_cue_range_sub, text)
    return text


def _ordinal_sub(match: re.Match) -> str:
    token, suffix = match.group("n").replace(",", ""), match.group("suf")
    if len(token) > 9 or (len(token) > 1 and token[0] == "0"):
        return match.group(0)
    value = int(token)
    if 11 <= value % 100 <= 13:
        expected = "th"
    else:
        expected = {1: "st", 2: "nd", 3: "rd"}.get(value % 10, "th")
    if suffix.lower() != expected:
        return match.group(0)
    words = _ordinal(value)
    return words.upper() if suffix.isupper() else words


def _fix_ordinals(text: str) -> str:
    if _ORDINAL_GATE_RE.search(text):
        text = _ORDINAL_RE.sub(_ordinal_sub, text)
    return text


def _fraction_words(numerator: int, denominator: int, mixed: bool) -> str:
    singular, plural = _FRACTION_NAMES[denominator]
    if numerator == 1:
        if mixed:
            return ("an " if singular[0] in "aeiou" else "a ") + singular
        return "one " + singular
    return _cardinal(numerator) + " " + plural


def _fraction_mixed_sub(match: re.Match) -> str:
    numerator, denominator = int(match.group("n")), int(match.group("d"))
    whole = match.group("w")
    if denominator not in _FRACTION_NAMES or not 1 <= numerator < denominator:
        return match.group(0)
    if len(whole) > 1 and whole[0] == "0":
        return match.group(0)
    return _cardinal(int(whole)) + " and " + _fraction_words(numerator, denominator, True)


def _fraction_sub(match: re.Match) -> str:
    numerator, denominator = int(match.group("n")), int(match.group("d"))
    if not 1 <= numerator < denominator:
        return match.group(0)
    text = match.string
    if denominator in _FRACTION_CUED:
        if not _FRACTION_CUE_AFTER_RE.match(text, match.end()):
            return match.group(0)
    elif denominator not in _FRACTION_ALWAYS:
        return match.group(0)
    before = text[max(0, match.start() - 8):match.start()]
    if _DATE_PREPOSITION_BEFORE_RE.search(before):
        return match.group(0)
    return _fraction_words(numerator, denominator, False)


def _unicode_fraction_sub(match: re.Match) -> str:
    numerator, denominator = _UNICODE_FRACTIONS[match.group("f")]
    whole = match.group("w")
    if whole is None:
        start = match.start()
        if start and match.string[start - 1].isalnum():
            return match.group(0)
        return _fraction_words(numerator, denominator, False)
    return _cardinal(int(whole)) + " and " + _fraction_words(numerator, denominator, True)


def _fix_fractions(text: str) -> str:
    if "/" in text or "⁄" in text:
        text = _FRACTION_MIXED_RE.sub(_fraction_mixed_sub, text)
        text = _FRACTION_RE.sub(_fraction_sub, text)
    return text


def _feet_inches_sub(match: re.Match) -> str:
    feet, inches = match.group("ft"), match.group("in")
    if int(inches) > 11 or feet[0] == "0":
        return match.group(0)
    return (
        _cardinal(int(feet)) + " " + _plural(feet, "foot", "feet") + " "
        + _cardinal(int(inches)) + " " + _plural(str(int(inches)), "inch", "inches")
    )


def _unit_sub(match: re.Match) -> str:
    words = _range_words(match.group("a"), match.group("b"))
    if words is None:
        return match.group(0)
    singular, plural = _UNITS[match.group("unit")]
    power = {"²": "square ", "³": "cubic "}.get(match.group("pow") or "", "")
    if match.group("sep") == "-":
        return words + "-" + power + singular       # "a 5-km run"
    is_one = match.group("a") == "1" and not match.group("b")
    if is_one or (not match.group("b") and _is_attributive(match)):
        return words + " " + power + singular       # "a 10 kg bag"
    return words + " " + power + plural


def _meter_power_sub(match: re.Match) -> str:
    words = _say_number(match.group("n"))
    if words is None:
        return match.group(0)
    power = "square" if match.group("pow") == "²" else "cubic"
    return words + " " + power + " " + _plural(match.group("n"), "meter", "meters")


def _degree_sub(match: re.Match) -> str:
    words = _range_words(match.group("a"), match.group("b"))
    if words is None:
        return match.group(0)
    is_one = match.group("a") == "1" and not match.group("b")
    scale = match.group("scale") or {"℃": "C", "℉": "F"}.get(match.group("sign") or "", "")
    out = words + " " + ("degree" if is_one else "degrees")
    if scale:
        out += " Celsius" if scale == "C" else " Fahrenheit"
    return out


def _fix_units(text: str) -> str:
    if "'" in text or "’" in text or "′" in text:
        text = _FEET_INCHES_RE.sub(_feet_inches_sub, text)
    text = _UNIT_RE.sub(_unit_sub, text)
    if "²" in text or "³" in text:
        text = _METER_POWER_RE.sub(_meter_power_sub, text)
    if "°" in text or "℃" in text or "℉" in text:
        text = _DEGREE_RE.sub(_degree_sub, text)
    return text


def _small_cardinal(token: str) -> str:
    """Words for a short number; longer ones stay as digits."""
    if len(token) > 4 or (len(token) > 1 and token[0] == "0"):
        return token
    return _cardinal(int(token))


def _number_abbr_sub(match: re.Match) -> str:
    word, rest = match.group("w"), match.group("rest")
    plural = word.lower().endswith("s")
    if rest and not plural:
        return match.group(0)
    out = "Number"
    if plural:
        out += "s"

    def _rest_sub(m: re.Match) -> str:
        token = m.group(0)
        if token == "&":
            return "and"
        if token in "-–":
            return " to "
        return _small_cardinal(token)

    tail = _TIDY_SPACES_RE.sub(" ", _NUMBER_REST_RE.sub(_rest_sub, rest))
    out += " " + _small_cardinal(match.group("n")) + tail
    return out.upper() if word.isupper() else out


def _fix_number_labels(text: str) -> str:
    if "o." in text or "os." in text or "O." in text or "OS." in text:
        text = _NUMBER_ABBR_RE.sub(_number_abbr_sub, text)
    if "#" in text:
        text = _HASH_NUMBER_RE.sub(
            lambda m: "number " + _small_cardinal(m.group("n")), text
        )
    return text


def _phone_sub(match: re.Match) -> str:
    groups = [match.group("a"), match.group("b"), match.group("c")]
    if match.group("cc"):
        groups.insert(0, "1")
    return ", ".join(_digits(g) for g in groups)


def _phone_short_sub(match: re.Match) -> str:
    before = match.string[max(0, match.start() - 32):match.start()]
    if not _PHONE_CUE_BEFORE_RE.search(before):
        return match.group(0)
    return _digits(match.group("a")) + ", " + _digits(match.group("b"))


def _identifier_sub(match: re.Match) -> str:
    token = match.group("n")
    before = match.string[max(0, match.start() - 40):match.start()]
    head = before.rstrip(" :#")
    if head[head.rfind(" ") + 1:].lower() not in _IDENTIFIER_LAST_WORDS:
        return match.group(0)
    cue = _IDENTIFIER_CUE_BEFORE_RE.search(before)
    if cue is None or len(token) < (3 if cue.group("short") else 5):
        return match.group(0)
    return _digits(token)


def _fix_identifiers(text: str) -> str:
    if not _THREE_DIGIT_RE.search(text):
        return text
    if _PHONE_GATE_RE.search(text):
        text = _PHONE_RE.sub(_phone_sub, text)
        text = _PHONE_SHORT_RE.sub(_phone_short_sub, text)
    return _IDENTIFIER_RE.sub(_identifier_sub, text)


def _separated_sub(match: re.Match) -> str:
    return _range_words(match.group("n"), match.group("n2")) or match.group(0)


def _plain_number_sub(match: re.Match) -> str:
    return _say_number(match.group("n")) or match.group(0)


def _round_sub(match: re.Match) -> str:
    token = match.group("n")
    if len(token) < 5:
        return match.group(0)
    return _say_number(token) or match.group(0)


def _fix_plain_numbers(text: str) -> str:
    if "," in text:
        text = _SEPARATED_RE.sub(_separated_sub, text)
    if "." in text:
        text = _DECIMAL_RE.sub(_plain_number_sub, text)
    if "000" in text:
        text = _ROUND_RE.sub(_round_sub, text)
    if "minus " in text:
        text = _MINUS_NUMBER_RE.sub(_plain_number_sub, text)
    return text


def _fix_math(text: str) -> str:
    if "+" in text:
        text = _PLUS_RE.sub(" plus ", text)
    if not text.isascii():
        text = _TIMES_RE.sub(" times ", text)
        text = _DIVIDE_RE.sub(" divided by ", text)
        text = _TRUE_MINUS_RE.sub(" minus ", text)
        text = _PLUS_MINUS_RE.sub("plus or minus ", text)
        text = _APPROX_RE.sub("approximately ", text)
    if "=" in text:
        text = _MINUS_RE.sub(" minus ", text)
        text = _EQUALS_RE.sub(" equals ", text)
    if "~" in text:
        text = _TILDE_RANGE_RE.sub(" to ", text)
        text = _TILDE_ABOUT_RE.sub("about ", text)
    return text
