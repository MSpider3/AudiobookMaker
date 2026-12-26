"""Spells numbers and years as English words. Used by every speech rewriting rule."""
from __future__ import annotations

import re


# Upper bound on fixed-point iterations per line (two are normally enough).
_MAX_CARDINAL_DIGITS: int = 21

# Longest integer the built-in speller will word (up to quintillions).
_ONES: tuple[str, ...] = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
    "sixteen", "seventeen", "eighteen", "nineteen",
)
_TENS: tuple[str, ...] = (
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy",
    "eighty", "ninety",
)
_SCALES: tuple[str, ...] = (
    "", "thousand", "million", "billion", "trillion", "quadrillion",
    "quintillion",
)
_ORDINAL_IRREGULAR: dict[str, str] = {
    "one": "first", "two": "second", "three": "third", "five": "fifth",
    "eight": "eighth", "nine": "ninth", "twelve": "twelfth",
}
_DIGIT_WORDS: dict[str, str] = {str(i): _ONES[i] for i in range(10)}
_ROMAN_VALUES: dict[str, int] = {
    "I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000,
}


def _under_thousand(n: int) -> str:
    """Words for 0..999."""
    parts: list[str] = []
    if n >= 100:
        parts.append(_ONES[n // 100] + " hundred")
        n %= 100
    if n >= 20:
        tens = _TENS[n // 10]
        parts.append(tens + ("-" + _ONES[n % 10] if n % 10 else ""))
    elif n or not parts:
        parts.append(_ONES[n])
    return " ".join(parts)


def _cardinal(n: int) -> str:
    """Words for a non-negative integer ("one thousand two hundred")."""
    if n < 1000:
        return _under_thousand(n)
    groups: list[str] = []
    scale = 0
    while n:
        n, rem = divmod(n, 1000)
        if rem:
            words = _under_thousand(rem)
            groups.append(words + " " + _SCALES[scale] if scale else words)
        scale += 1
    return " ".join(reversed(groups))


def _ordinal(n: int) -> str:
    """Words for an ordinal ("twenty-first", "one hundredth")."""
    words = _cardinal(n)
    cut = max(words.rfind(" "), words.rfind("-")) + 1
    last = words[cut:]
    if last in _ORDINAL_IRREGULAR:
        last = _ORDINAL_IRREGULAR[last]
    elif last.endswith("y"):
        last = last[:-1] + "ieth"
    else:
        last += "th"
    return words[:cut] + last


def _digits(text: str) -> str:
    """Reads the ASCII digits of ``text`` one by one."""
    return " ".join(_DIGIT_WORDS[c] for c in text if c in _DIGIT_WORDS)


def _year(n: int) -> str:
    """Words for a year ("nineteen oh five", "two thousand five")."""
    if n < 100 or n > 9999:
        return _cardinal(n)
    high, low = divmod(n, 100)
    if n < 1000:
        if low == 0:
            return _ONES[high] + " hundred"
        if low < 10:
            return _ONES[high] + " oh " + _ONES[low]
        return _ONES[high] + " " + _under_thousand(low)
    if low == 0:
        if high % 10 == 0:
            return _cardinal(n)
        return _under_thousand(high) + " hundred"
    if high % 10 == 0 and low < 10:
        return _cardinal(n)
    if low < 10:
        return _under_thousand(high) + " oh " + _ONES[low]
    return _under_thousand(high) + " " + _under_thousand(low)


def _say_number(token: str) -> str | None:
    """Words for a numeric token ("1,234.50"); None when it cannot be worded."""
    if not token.isascii():
        return None
    token = token.replace(",", "")
    whole, _, frac = token.partition(".")
    if not whole.isdigit() or len(whole) > _MAX_CARDINAL_DIGITS:
        return None
    if len(whole) > 1 and whole[0] == "0":
        return None
    words = _cardinal(int(whole))
    if frac:
        if not frac.isdigit():
            return None
        words += " point " + _digits(frac)
    return words


def _roman_value(token: str) -> int | None:
    """Value of a well-formed roman numeral, else None."""
    if not token or _ROMAN_VALID_RE.fullmatch(token) is None:
        return None
    total = 0
    highest = 0
    for ch in reversed(token):
        value = _ROMAN_VALUES[ch]
        total += -value if value < highest else value
        highest = max(highest, value)
    return total


# Speed note: Python's ``re`` scans quickly only when a pattern *starts* by
# consuming a literal or a character class. Number patterns therefore begin
# with the digit itself and assert the left boundary right after it
# (``\d(?<![bad]\d)``) instead of opening with a look-behind, and rules that
# need a cue word look it up from the match callback.
_NUM: str = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_BAD_BEFORE: str = r"\w.,:/$£€¥₹-"       # what may not touch a number's left
_NB: str = r"(?<![" + _BAD_BEFORE + r"])"
_D1: str = r"\d(?<![" + _BAD_BEFORE + r"]\d)"          # first digit of a number
_NUM_START: str = _D1 + r"(?:\d{0,2}(?:,\d{3})+(?:\.\d+)?|\d*(?:\.\d+)?)"
_NA: str = r"(?![\w%°]|[.,:/-]\d)"       # nothing numeric-ish after a number
_YEAR: str = r"(?:1\d{3}|20\d{2})"
_LETTER: str = r"[^\W\d_]"
_ROMAN_VALID_RE = re.compile(
    r"(?=[IVXLCDM])M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})"
)
_ASCII_DIGIT_RE = re.compile(r"[0-9]")
_THREE_DIGIT_RE = re.compile(r"[0-9][0-9][0-9]")
_FOUR_DIGIT_RE = re.compile(r"[0-9][0-9][0-9][0-9]")


def _contains_any(text: str, keys: tuple[str, ...]) -> bool:
    """True when any of ``keys`` is a substring of ``text`` (a cheap rule gate)."""
    for key in keys:
        if key in text:
            return True
    return False


_SUPERSCRIPTS: str = "⁰¹²³⁴⁵⁶⁷⁸⁹"
_TIDY_SPACES_RE = re.compile(r"[ \t]{2,}")
