"""Dialogue and explicit delivery cues for Spanish, French, German, Italian and Portuguese.

A style comes only from a speaking verb or manner word in the tag beside a quotation.
Anything unclear stays neutral. English lives in ``narration_rules``.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import NamedTuple

from .narration_rules import cue_code


class _Table(NamedTuple):
    """One language's words as regex pieces; verbs are written in the past and present forms of novels."""

    soft: str
    tense: str
    angry: str
    projected: str
    plain: str
    manner: dict[str, str]
    clitics: str  # words that may stand between a dash or quote and its verb
    negation: str
    not_people: str  # "the wind whispered" is not speech
    joins: str  # words that may follow a manner phrase
    subordinate: str  # opens a clause about something other than how the line was said


_IT_PLAIN = (r"disse|dissero|dice|diceva|chiese|chiede|domandò|rispose|risponde|aggiunse|esclamò|replicò|spiegò"
             r"|continuò|ripeté|osservò")
# "piano" is also a plan, a floor and a piano: "quietly" only right after the verb or who spoke.
_IT_PIANO = rf"(?:{_IT_PLAIN}|lui|lei|(?-i:[A-Z])\w+),? piano"
_TABLES: dict[str, _Table] = {
    "es": _Table(
        soft=r"susurr(?:ó|a|aba|é|aron)|murmur(?:ó|a|aba|é|aron)|musit(?:ó|a|aba)|bisbise(?:ó|a)",
        tense=r"suplic(?:ó|a|aba|aron)|rogó|ruega|rogaba|imploró|implora|balbuceó|balbucea|balbució|tartamude(?:ó|a)",
        angry=r"gruñ(?:ó|e|ía)|espet(?:ó|a)|bram(?:ó|a|aba)|rugió|ruge",
        projected=r"grit(?:ó|a|aba|é|aron)|chill(?:ó|a|aba)|vocifer(?:ó|a|aba)",
        plain=r"dijo|dije|dijeron|preguntaron|respondieron|dice|decía|preguntó|pregunta|respondió|responde|contestó|contesta|añadió|añade"
              r"|exclamó|exclama|explicó|continuó|repitió|insistió|comentó|replicó|anunció|admitió",
        manner={
            "angry": r"con (?:rabia|furia|ira)|furios[oa]|furiosamente|enfadad[oa]|enojad[oa]|airadamente|rabios[oa]",
            "soft": r"en voz (?:baja|queda)|en un susurro|suavemente|quedamente|por lo bajo",
            "tense": r"nervios[oa]|nerviosamente|angustiad[oa]|con angustia|ansiosamente",
            "projected": r"a gritos|a voz en (?:cuello|grito)",
        },
        clitics=r"le|les|me|te|se|nos|lo|la",
        negation=r"no|nunca|sin|jamás|ni|apenas",
        not_people=r"viento|agua|mar|hojas|río|brisa|perro|motor|trueno",
        joins=r"y|mientras|al|a|sin",
        subordinate=r"mientras|cuando|que|como|cómo|porque|quien|aunque|donde",
    ),
    "fr": _Table(
        soft=r"chuchot(?:a|e|ait|èrent)|murmur(?:a|e|ait|èrent)|souffla",
        tense=r"suppli(?:a|e|ait)|implor(?:a|e|ait)|balbuti(?:a|e|ait)|bégaya|bégaie|bégayait",
        angry=r"gronda|gronde|grondait|grogn(?:a|e|ait)|siffl(?:a|e|ait)|rugit|fulmin(?:a|e|ait)|aboy(?:a|ait)|aboie",
        projected=r"cri(?:a|e|ait|èrent)|hurl(?:a|e|ait|èrent)|s['’]écri(?:a|e|ait)|vocifér(?:a|ait)|vocifère",
        plain=r"dit|dirent|disait|demand(?:a|e|ait)|répondit|répond|ajouta|ajoute|reprit|répliqua|expliqua|continua|fit"
              r"|lança|s['’]exclama|déclara|poursuivit|insista|répéta",
        manner={
            "angry": r"avec (?:colère|rage|fureur)|furieusement|rageusement|d['’]un ton (?:furieux|rageur)",
            "soft": r"à voix basse|tout bas|doucement|dans un (?:souffle|murmure)|à mi-voix",
            "tense": r"nerveusement|anxieusement|avec angoisse",
            "projected": r"à tue-tête|à pleins poumons",
        },
        clitics=r"lui|me|te|se|nous|vous|leur|m['’]|t['’]",
        negation=r"ne|pas|jamais|sans|rien|aucune?",
        not_people=r"vent|eau|mer|feuilles|rivière|brise|chien|moteur|tonnerre",
        joins=r"et|en",
        subordinate=r"qui|que|qu(?=['’])|quand|comme|comment|tandis|lorsque|pendant|parce|où",
    ),
    "de": _Table(
        soft=r"flüster(?:te|t|ten|n)|murmel(?:te|t|ten)|hauch(?:te|t)|wisper(?:te|t)|raunte|raunt",
        tense=r"fleht(?:e|en)?|stammel(?:te|t)|stotter(?:te|t)",
        # "fuhr" and "herrschte" are a snap only with a later "an"; "fuhr er fort" is just "went on".
        angry=r"knurr(?:te|t|ten)|zisch(?:te|t)|fauch(?:te|t)|grollte|blaffte|schnauzte"
              r"|(?:fuhr|herrschte)(?=(?:(?!\bfort\b)[^.!?,])*\ban\b\s*(?:$|[.!?,:]))",
        # "rief an" is a phone call, not a shout.
        projected=r"schrie(?:n)?|schreit|(?:rief|ruft|riefen)(?![^,.!?]*\b(?:an|sich)\b)|brüll(?:te|t|ten)|kreisch(?:te|t)",
        plain=r"sag(?:te|t|ten)|frag(?:te|t|ten)|antwortete|antwortet|meinte|erklärte|erwiderte|entgegnete"
              r"|bemerkte|wiederholte|fuhr|fügte|fragten|antworteten",
        manner={
            "angry": r"wütend|zornig|verärgert",
            "soft": r"leise|im Flüsterton|mit gedämpfter Stimme|sanft",
            "tense": r"nervös|ängstlich",
            "projected": r"laut",
        },
        clitics=r"",
        negation=r"nicht|nie|niemals|ohne|kein\w*",
        not_people=r"Wind|Wasser|Meer|Blätter|Fluss|Hund|Motor|Donner",
        joins=r"und|während|zu",
        subordinate=r"als|während|wie|weil|wenn|dass|obwohl|(?<=, )(?:der|die|das|den|dem|welche\w*)",
    ),
    "it": _Table(
        soft=r"sussurr(?:ò|a|ava|arono)|mormor(?:ò|a|ava|arono)|bisbigli(?:ò|a|ava)",
        tense=r"supplic(?:ò|a|ava)|implor(?:ò|a|ava)|balbett(?:ò|a|ava)",
        angry=r"ringhi(?:ò|a|ava)|sibil(?:ò|a|ava)|sbottò|grugnì",
        # "grida" and "urla" are also plural nouns, so only the past forms.
        projected=r"gridò|gridava|urlò|urlava|strillò|strillava|sbraitò",
        plain=_IT_PLAIN,
        manner={
            "angry": r"con rabbia|furios[ao]|rabbiosamente|arrabbiat[ao]",
            "soft": rf"sottovoce|a bassa voce|in un sussurro|dolcemente|{_IT_PIANO}",
            "tense": r"nervosamente|con ansia|ansios[ao]",
            "projected": r"a squarciagola",
        },
        clitics=r"gli|le|mi|ti|si|ci|vi|lo|la",
        negation=r"non|mai|senza|né",
        not_people=r"vento|acqua|mare|foglie|fiume|brezza|cane|motore|tuono",
        joins=r"e|mentre",
        subordinate=r"mentre|quando|che|come|perché|dove",
    ),
    "pt": _Table(
        soft=r"sussurr(?:ou|a|ava|aram)|murmur(?:ou|a|ava|aram)|cochich(?:ou|a|ava)",
        tense=r"implor(?:ou|a|ava)|suplic(?:ou|a|ava)|gaguej(?:ou|a|ava)|balbuci(?:ou|a|ava)",
        angry=r"rosn(?:ou|a|ava)|sibil(?:ou|a|ava)|ralhou|vociferou",
        projected=r"grit(?:ou|a|ava|aram)|berr(?:ou|a|ava)|bradou|brada",
        plain=r"disse|disseram|perguntaram|responderam|diz|dizia|perguntou|pergunta|respondeu|responde|acrescentou|exclamou|explicou|continuou"
              r"|repetiu|insistiu|retrucou|replicou|falou",
        manner={
            "angry": r"com raiva|furios[ao]|furiosamente|irritad[ao]",
            "soft": r"baixinho|em voz baixa|num sussurro|suavemente",
            "tense": r"nervos[ao]|nervosamente|ansiosamente|com ansiedade",
            "projected": r"aos (?:gritos|berros)|a plenos pulmões",
        },
        clitics=r"lhe|lhes|me|te|se|nos",
        negation=r"não|nunca|sem|nem|jamais",
        not_people=r"vento|água|mar|folhas|rio|brisa|cão|cachorro|motor|trovão",
        joins=r"e|enquanto|para",
        subordinate=r"enquanto|quando|que|como|porque|onde|quem",
    ),
}
_DASHES = "—–―"
_DASH_LANGUAGES = frozenset({"es", "fr", "it", "pt"})
_DOUBLE = r'"[^"\n]+"|“[^“”\n]+”'
_SINGLE = r"‘[^\n]+?’(?!\w)|(?<!\w)'[^\n]+?'(?!\w)"
_GUILLEMETS = r"«[^«»\n]+»"
# Sentence ends inside a tag; titles such as "Sr." or "Mme." do not count.
_END = re.compile(r"(?<!\bSr)(?<!\bSra)(?<!\bDr)(?<!\bHr)(?<!\bM)(?<!\bSig)\.|[!?;…]")
# What follows ", and" or ", but" is what happened next, not how the line was said.
_NEXT = re.compile(r",\s*(?:y|et|und|e|pero|mais|aber|ma|mas)\b")
_MAX_TAG_WORDS = 12


class _Rules(NamedTuple):
    quote: re.Pattern[str]
    verb: re.Pattern[str]
    attached: re.Pattern[str]  # a tag that opens with its verb
    styles: dict[str, re.Pattern[str]]
    manner: dict[str, re.Pattern[str]]
    negation: re.Pattern[str]
    not_people: re.Pattern[str]
    subordinate: re.Pattern[str]


def _word(words: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![\w-])(?:{words})(?!\w)", re.IGNORECASE)


@lru_cache(maxsize=None)
def _rules(code: str) -> _Rules:
    table = _TABLES[code]
    quotes = [_DOUBLE, _SINGLE, _GUILLEMETS]
    if code == "de":
        # „x“ first, so its closing mark is never read as the opening of “x”.
        quotes = [r'„[^„“”"\n]+[“”"]', r"‚[^‚‘’\n]+‘", r"»[^«»\n]+«", *quotes]
    elif code == "pt":
        quotes = [r'„[^„“”"\n]+[“”"]', *quotes]
    spoken = [table.soft, table.tense, table.angry, table.projected, table.plain]
    every = "|".join(spoken)
    clitics = rf"(?:(?:{table.clitics})(?:\s+|(?<=['’])))*" if table.clitics else ""
    return _Rules(
        quote=re.compile("|".join(quotes)),
        verb=_word(every),
        attached=re.compile(rf"{clitics}(?:{every})(?!\w)", re.IGNORECASE),
        styles={style: _word(words) for style, words in zip(("soft", "tense", "angry", "projected"), spoken)},
        # A manner word ends its phrase: "laut dem Bericht" means "according to".
        manner={style: re.compile(rf"(?<!\w)(?:{words})(?=\s*(?:$|[,:{_DASHES}-]|(?:{table.joins}|{every})\b))",
                                  re.IGNORECASE)
                for style, words in table.manner.items()},
        negation=_word(table.negation),
        not_people=_word(table.not_people),
        subordinate=re.compile(rf"(?<![\w-])(?:{table.subordinate})(?!\w)", re.IGNORECASE),
    )


def _tag_styles(rules: _Rules, tag: str, *, before: bool) -> set[str]:
    """Styles named in one tag. A tag beside or after speech must open with its speaking verb."""
    tag = tag.strip(f" ,:-{_DASHES}")
    clause = _NEXT.split(_END.split(tag, maxsplit=1)[0], maxsplit=1)[0]
    if before:
        # "While she screamed, he said:" loses only its first part.
        head = ",".join(rules.subordinate.split(part, maxsplit=1)[0] for part in clause.split(","))
    elif rules.attached.match(clause):
        head = ", ".join(rules.subordinate.split(clause, maxsplit=1)[0].split(",")[:2]).rstrip(" ,")
    else:
        return set()
    if (len(head.split()) > _MAX_TAG_WORDS or not rules.verb.search(head)
            or rules.negation.search(head) or rules.not_people.search(head)):
        return set()
    found = {style for style, words in rules.styles.items() if words.search(head)}
    return found | {style for style, words in rules.manner.items() if words.search(head)}


def _quoted(paragraph: str, rules: _Rules) -> tuple[list[tuple[int, int]], list[str], list[str]] | None:
    """Spans, the tag before and the tags after quotations, or None when this is not dialogue."""
    quotes = list(rules.quote.finditer(paragraph))
    if not quotes:
        return None
    before = paragraph[: quotes[0].start()].strip()
    before = re.split(rf"(?:{_END.pattern})\s+", before)[-1]
    if before and not (before.endswith((",", ":")) and rules.verb.search(before)):
        return None
    after = [paragraph[left.end(): right.start()] for left, right in zip(quotes, quotes[1:])]
    after.append(paragraph[quotes[-1].end():])
    # Spanish and Italian put the tag inside the quotation between dashes, French after a comma.
    for quote in quotes:
        after += re.split(rf"[{_DASHES}]", quote[0][1:-1])[1::2]
    return [quote.span() for quote in quotes], [before], after


def _dashed(paragraph: str) -> tuple[list[tuple[int, int]], list[str], list[str]]:
    """Speech spans and tags of a paragraph that opens with a dialogue dash."""
    spans, tags, start = [], [], 1
    for index, mark in enumerate([*re.finditer(rf"[{_DASHES}]", paragraph[1:]), None]):
        end = len(paragraph) if mark is None else mark.start() + 1
        if index % 2:
            tags.append(paragraph[start:end])
        else:
            spans.append((start, end))
        start = end + 1
    return spans, [], tags


# French puts the tag after a comma with no second dash: "Viens, dit-il." or "Viens, chuchota Marie."
_PRONOUN = re.compile(r"(?:-t)?-(?:ils?|elles?)\b")
_SUBJECT = re.compile(r"\s+(?:(?-i:[A-ZÀ-Ý])|(?:le|la|les|son|sa|ses|un|une)\b|l['’])", re.IGNORECASE)


def _inversions(speech: str, rules: _Rules) -> list[str]:
    """French verb-then-subject tags inside a dash line or guillemets, without the pronoun."""
    found = []
    for clause in re.findall(r"(?<=[,!?…])\s*([^,.!?…]+)", speech):
        verb = rules.attached.match(clause.lstrip())
        rest = clause.lstrip()[verb.end():] if verb else ""
        if verb and (_PRONOUN.match(rest) or _SUBJECT.match(rest)):
            found.append(_PRONOUN.sub("", clause, count=1))
    return found


def analyse(paragraph: str, code: str) -> tuple[str, str, list[tuple[int, int]]]:
    """Role, style and speech spans of one composed (NFC) paragraph in a language of ``_TABLES``."""
    rules = _rules(code)
    paragraph = paragraph.replace("\n", " ")
    if code in _DASH_LANGUAGES and paragraph.startswith(tuple(_DASHES)):
        parsed = _dashed(paragraph)
    else:
        parsed = _quoted(paragraph, rules)
    if parsed is None:
        return "narration", "neutral", []
    spans, before, after = parsed
    styles: set[str] = set()
    for tag in before:
        styles |= _tag_styles(rules, tag, before=True)
    if code == "fr":
        for start, end in spans:
            after += _inversions(paragraph[start:end], rules)
    for tag in after:
        styles |= _tag_styles(rules, tag, before=False)
    if styles == {"angry", "projected"}:  # shouted in anger
        styles = {"angry"}
    return "dialogue", styles.pop() if len(styles) == 1 else "neutral", spans


def speech_ranges(printed: str, text: str) -> list[tuple[int, int]]:
    """Where the spoken parts of a dash paragraph sit in *text*, the same paragraph without its dashes."""
    from .text_normalizer import TextNormalizer

    found, offset = [], 0
    for start, end in _dashed(printed)[0]:
        part = printed[start:end].translate(TextNormalizer._SMART_Q).strip()
        at = text.find(part, offset) if part else -1
        if at >= 0:
            offset = at + len(part)
            found.append((at, offset))
    return found


def dash_reading(cue: tuple | list | None, language: str | None) -> tuple[str, list[tuple[int, int]]] | None:
    """``(style, speech ranges)`` when the cue of a paragraph shows it is dash dialogue in *language*."""
    code = cue_code(language)
    if code not in _DASH_LANGUAGES or not cue or len(cue) < 4:
        return None
    printed, ranges = cue[3]
    printed = compose(printed)
    # "— « Viens ! » dit-il." is read by its quotation marks, as before.
    if _rules(code).quote.match(printed.replace("\n", " ").lstrip(f" {_DASHES}¡¿")):
        return None
    # A list ("— pan", "— leche.") is not speech: a line starts with a capital and ends like a sentence.
    first = next((char for char in printed if char.isalpha()), "")
    if first.islower() or not printed.rstrip().endswith(tuple(f".!?…»\"”:{_DASHES}")):
        if not any(_rules(code).verb.search(tag) for tag in _dashed(printed)[2]):
            return None
    return analyse(printed, code)[1], [tuple(span) for span in ranges]


def compose(text: str) -> str:
    """Accents as single characters, so decomposed books match the same words."""
    return unicodedata.normalize("NFC", text)
