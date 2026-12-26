"""Languages of Qwen3-TTS, the calibration sentences for designed voices, and how much audio a text may take."""
from __future__ import annotations

import math


# Languages every published checkpoint lists in talker_config.codec_language_id.
_LANGUAGES: tuple[str, ...] = (
    "Chinese", "English", "Japanese", "Korean", "German",
    "French", "Russian", "Portuguese", "Spanish", "Italian",
)
_AUTO_LANGUAGE: str = "Auto"
_LANGUAGE_ALIASES: dict[str, str] = {
    "": "auto", "auto": "auto", "automatic": "auto", "detect": "auto",
    "zh": "chinese", "zho": "chinese", "chi": "chinese", "cmn": "chinese",
    "mandarin": "chinese", "中文": "chinese", "汉语": "chinese", "漢語": "chinese",
    "en": "english", "eng": "english",
    "ja": "japanese", "jp": "japanese", "jpn": "japanese", "日本語": "japanese",
    "ko": "korean", "kor": "korean", "kr": "korean", "한국어": "korean",
    "de": "german", "deu": "german", "ger": "german", "deutsch": "german",
    "fr": "french", "fra": "french", "fre": "french", "français": "french", "francais": "french",
    "ru": "russian", "rus": "russian", "русский": "russian",
    "pt": "portuguese", "por": "portuguese", "português": "portuguese", "portugues": "portuguese",
    "es": "spanish", "spa": "spanish", "español": "spanish", "espanol": "spanish",
    "it": "italian", "ita": "italian", "italiano": "italian",
}

# Code frames per second: 24000 Hz output / 1920 samples per frame
# (speech_tokenizer/config.json: output_sample_rate, decode_upsample_rate).
_CODEC_FRAME_RATE_HZ: float = 12.5

# Speech-duration estimate per character, deliberately on the slow side of
# narration pace. Whitespace is free, so the Latin figure is per letter:
# 150 words/min at ~4.7 letters per word is ~0.085 s per letter. Mandarin
# narration runs 4-5 characters per second, Japanese ~7 morae per second and
# Korean 5-6 syllables per second. A digit usually expands to a whole word.
_SECONDS_PER_LETTER: float = 0.09
_SECONDS_PER_HAN: float = 0.28
_SECONDS_PER_KANA: float = 0.14
_SECONDS_PER_HANGUL: float = 0.20
_SECONDS_PER_DIGIT: float = 0.40
_SECONDS_PER_PUNCTUATION: float = 0.20

# Budget = expected frames x safety factor + padding, never below the floor
# and never above what the checkpoints' own generation_config.json allows.
_TOKEN_BUDGET_SAFETY: float = 2.5
_TOKEN_BUDGET_PADDING: int = 25        # 2 s for leading / trailing silence
_MIN_NEW_TOKENS: int = 150             # 12 s floor for very short chunks
_MAX_NEW_TOKENS_CAP: int = 8192

# One or two neutral narration sentences (10-15 s of speech) per language.
_CALIBRATION_TEXTS: dict[str, str] = {
    "english": (
        "The morning light spread slowly across the quiet valley, and somewhere in the "
        "distance a church bell began to ring. She closed the old book, smiled to herself, "
        "and wondered what the day would bring."
    ),
    "chinese": (
        "清晨的阳光慢慢洒满了安静的山谷，远处传来一阵悠扬的钟声。"
        "她合上那本旧书，轻轻一笑，心里想着今天会发生什么样的故事。"
    ),
    "japanese": (
        "朝の光が静かな谷にゆっくりと広がり、遠くで鐘の音が鳴りはじめました。"
        "彼女は古い本を閉じて、そっと微笑み、今日はどんな一日になるのだろうと考えました。"
    ),
    "korean": (
        "아침 햇살이 고요한 골짜기에 천천히 퍼지고, 멀리서 종소리가 울리기 시작했습니다. "
        "그녀는 낡은 책을 덮고 조용히 미소 지으며 오늘은 어떤 하루가 될지 생각했습니다."
    ),
    "german": (
        "Das Morgenlicht breitete sich langsam über das stille Tal aus, und irgendwo in der "
        "Ferne begann eine Glocke zu läuten. Sie schloss das alte Buch, lächelte leise und "
        "fragte sich, was der Tag wohl bringen würde."
    ),
    "french": (
        "La lumière du matin s'étendait lentement sur la vallée silencieuse, et quelque part "
        "au loin une cloche se mit à sonner. Elle referma le vieux livre, sourit doucement et "
        "se demanda ce que la journée lui réservait."
    ),
    "russian": (
        "Утренний свет медленно разливался по тихой долине, и где-то вдалеке зазвонил колокол. "
        "Она закрыла старую книгу, тихо улыбнулась и подумала о том, что принесёт ей этот день."
    ),
    "portuguese": (
        "A luz da manhã espalhava-se lentamente pelo vale silencioso, e ao longe um sino "
        "começou a tocar. Ela fechou o velho livro, sorriu baixinho e perguntou-se o que o dia "
        "lhe traria."
    ),
    "spanish": (
        "La luz de la mañana se extendía lentamente por el valle silencioso, y en algún lugar "
        "a lo lejos una campana empezó a sonar. Ella cerró el viejo libro, sonrió en silencio "
        "y se preguntó qué le traería el día."
    ),
    "italian": (
        "La luce del mattino si diffondeva lentamente sulla valle silenziosa, e da qualche "
        "parte in lontananza una campana cominciò a suonare. Lei chiuse il vecchio libro, "
        "sorrise piano e si chiese che cosa le avrebbe portato la giornata."
    ),
}


def _canonical_language(name: str | None) -> str | None:
    """Maps a language name or code to upstream's lowercase name.

    Returns ``"auto"`` for an explicit auto request and None when the name is
    not one this module knows.
    """
    key = (name or "").strip().lower().replace("_", "-")
    known = {language.lower() for language in _LANGUAGES}
    for candidate in (key, key.split("-")[0], key.split("(")[0].strip(), key.split(" ")[0]):
        if candidate in known:
            return candidate
        if candidate in _LANGUAGE_ALIASES:
            return _LANGUAGE_ALIASES[candidate]
    return None


def _static_language(name: str | None) -> str:
    """Language name for a call made before any model is loaded."""
    canonical = _canonical_language(name)
    if canonical is None or canonical == "auto":
        return _AUTO_LANGUAGE
    return canonical.title()


def _estimate_speech_seconds(text: str) -> float:
    """Estimates how long *text* takes to speak, by script.

    A Han character is a whole syllable (often a whole word) while a Latin
    letter is a fraction of one, so the same character count is several times
    longer in Chinese than in English.
    """
    total = 0.0
    for ch in text:
        if ch.isspace():
            continue
        cp = ord(ch)
        if (0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF
                or 0xF900 <= cp <= 0xFAFF or 0x20000 <= cp <= 0x2FA1F):
            total += _SECONDS_PER_HAN
        elif 0x3040 <= cp <= 0x30FF or 0x31F0 <= cp <= 0x31FF or 0xFF66 <= cp <= 0xFF9F:
            total += _SECONDS_PER_KANA
        elif 0xAC00 <= cp <= 0xD7A3 or 0x1100 <= cp <= 0x11FF or 0x3130 <= cp <= 0x318F:
            total += _SECONDS_PER_HANGUL
        elif ch.isdigit():
            total += _SECONDS_PER_DIGIT
        elif ch.isalpha():
            total += _SECONDS_PER_LETTER
        else:
            total += _SECONDS_PER_PUNCTUATION
    return total


def _token_budget(texts: list[str]) -> int:
    """``max_new_tokens`` for a batch: sized for its longest text.

    A batch generates until every row has emitted end-of-speech, so one
    runaway row costs the whole budget. The budget is 2.5x the expected
    length of the longest text plus padding, floored at 12 s and capped at
    the checkpoints' own limit.
    """
    longest = max((_estimate_speech_seconds(text) for text in texts), default=0.0)
    frames = math.ceil(longest * _CODEC_FRAME_RATE_HZ * _TOKEN_BUDGET_SAFETY) + _TOKEN_BUDGET_PADDING
    return int(min(_MAX_NEW_TOKENS_CAP, max(_MIN_NEW_TOKENS, frames)))
