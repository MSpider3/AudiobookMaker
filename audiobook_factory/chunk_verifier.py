"""
audiobook_factory/chunk_verifier.py
====================================
Checks that a synthesized chunk actually says its text.

Neural TTS occasionally truncates a chunk, runs on past the end of the text,
or returns near-silence. Over a ten-hour book that is dozens of audible
defects, so each chunk is checked before it is accepted:

``"duration"``
    Free. Compares the audio length with what the text should take to speak
    and rejects silence. Catches truncation, runaway generation and dead
    chunks, which are the common failures.
``"asr"``
    Also transcribes the chunk with Whisper and compares the transcript with
    the text. Catches skipped or substituted words, at the cost of an ASR pass
    (a few percent of total run time on a GPU) and roughly 2 GB of VRAM.
``"difficult"``
    The duration check for every chunk, and the transcript check only for
    chunks that carry a risk (see :func:`risky`).
``"off"``
    No checks.

A chunk that fails is re-synthesized by the caller; the verifier only judges.
"""
from __future__ import annotations

import io
import logging
import os
import re
import threading
import unicodedata
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any

from audiobook_factory.pronunciation_book import MismatchTally
from audiobook_factory.speech_words import _say_number

logger = logging.getLogger(__name__)

VERIFY_MODES: tuple[str, ...] = ("off", "duration", "asr", "difficult")
_TRANSCRIPT_MODES: tuple[str, ...] = ("asr", "difficult")

# A line meant to be soft, tense, angry or projected may be slower, faster or less like
# the neutral clip: modest extra room, on the ECAPA scale for the voice.
_EXPRESSIVE_STRETCH: float = 1.15
_EXPRESSIVE_VOICE_ALLOWANCE: float = 0.07

# What makes a chunk worth transcribing in "difficult" mode.
_SHORT_SECONDS: float = 1.5    # about four words
_MANY_NUMBERS: int = 3
_MANY_NAMES: int = 3
_NUMBER_WORDS = re.compile(
    r"\d+|\b(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|(?:thir|four|fif|six|seven|eigh|nine)teen"
    r"|(?:twen|thir|for|fif|six|seven|eigh|nine)ty|hundred|thousand|million|billion)\b", re.IGNORECASE)
# A capitalised word after a lower-case word or a comma is a name, not the start of a sentence.
_NAME = re.compile(r"(?<=[a-z,;] )[A-Z][\w'’-]+")
_ODD_NAME = re.compile(r"[^\x00-\x7f’]|\w['’](?!s\b|d\b|ll\b)\w|-")

_LATIN_CHARS_PER_SECOND: float = 15.0
# Narration runs at roughly 150 words a minute ≈ 15 characters a second.
_CJK_CHARS_PER_SECOND: float = 4.5
# A Han character is a syllable, often a whole word.
_KANA_CHARS_PER_SECOND: float = 8.0
_HANGUL_CHARS_PER_SECOND: float = 5.5
# Kana are single short morae and a hangul block is one syllable: both are
# said faster than a Han character, so Japanese and Korean text is shorter
# in audio than the same number of Chinese characters.

_MIN_RATIO: float = 0.4
# Audio shorter than this fraction of the expected length is truncated.
_MIN_RATIO_APPLIES_ABOVE_SEC: float = 1.5
# Very short texts are dominated by the model's own padding; don't judge them.
_MAX_RATIO: float = 3.0
_MAX_SLACK_SEC: float = 3.0
# Audio longer than expected * _MAX_RATIO + _MAX_SLACK_SEC is runaway generation.
_MIN_LONG_LIMIT_SEC: float = 4.0
# Floor of that limit. "Yes." or "—" is expected to take a fraction of a
# second, so any ratio is meaningless: the model's own lead-in and trailing
# silence alone can run a second or two. Babbling past 4 s is still caught.
_MAX_SCORE: float = 9.0
# Speaker embeddings of 1-3 word chunks ("No.", "And then?") score 0.4 against the narrator
# although the voice is right (GPU run); real chunks of one voice score ~0.78.
MIN_VOICE_CHECK_SECONDS: float = 2.0
VOICE_DIFFERS: str = "voice differs from the narrator"  # start of the reason; the repair step reads it
# Whisper plus the speaker model, when a UI-side trial scores takes.
SCORING_MIN_FREE_GB: float = 3.0
# Cap on the score of a take that has audio. Kept below the chapter pipeline's
# fatal score (10.0), which is reserved for unreadable, empty or silent audio:
# a too-long "Yes." must be kept and flagged, never fail the chapter.
_SILENCE_RMS: float = 1e-3
# About -60 dBFS: below this the chunk is effectively silent.
_ASR_SAMPLE_RATE: int = 16000

# Digits are spelled out on both sides: Whisper writes "Chapter 2" for a spoken "Chapter Two".
_NUMBER_PATTERN = re.compile(r"\d[\d,]*(?:\.\d+)?")

_CJK_PATTERN = re.compile(
    "[぀-ヿ㐀-䶿一-鿿가-힯豈-﫿]"
)

_WHISPER_LANGUAGE_CODES: dict[str, str] = {
    "english": "en", "chinese": "zh", "japanese": "ja", "korean": "ko",
    "german": "de", "french": "fr", "russian": "ru", "portuguese": "pt",
    "spanish": "es", "italian": "it", "arabic": "ar", "hindi": "hi",
    "dutch": "nl", "polish": "pl", "turkish": "tr", "vietnamese": "vi",
}


@dataclass(frozen=True)
class ChunkVerdict:
    """Result of checking one chunk.

    Attributes
    ----------
    ok : bool
        True when the chunk is accepted.
    reason : str
        Empty when ok; otherwise a short description of what is wrong.
    score : float
        Badness, 0.0 = perfect. Used to keep the best of several attempts.
    """

    ok: bool
    reason: str = ""
    score: float = 0.0


def expected_seconds(text: str, speed: float = 1.0) -> float:
    """Estimates how long *text* takes to narrate, in seconds."""
    han = kana = hangul = other = 0
    for char in text:
        if char.isspace():
            continue
        code = ord(char)
        if 0x3040 <= code <= 0x30FF or 0x31F0 <= code <= 0x31FF:
            kana += 1
        elif 0xAC00 <= code <= 0xD7AF or 0x1100 <= code <= 0x11FF or 0x3130 <= code <= 0x318F:
            hangul += 1
        elif _CJK_PATTERN.match(char):
            han += 1
        else:
            other += 1
    seconds = (
        han / _CJK_CHARS_PER_SECOND + kana / _KANA_CHARS_PER_SECOND
        + hangul / _HANGUL_CHARS_PER_SECOND + other / (_LATIN_CHARS_PER_SECOND * 0.85)
    )
    return seconds / max(0.25, float(speed or 1.0))


def risky(text: str, renderings: Collection[str] = ()) -> bool:
    """True for a chunk an engine is likelier to get wrong: a pronunciation was applied, it is
    very short, or it holds many numbers or unusual names.

    shortcut: names are guessed from capitals, so only English-like text has any.
    """
    if expected_seconds(text) < _SHORT_SECONDS or len(_NUMBER_WORDS.findall(text)) >= _MANY_NUMBERS:
        return True
    names = {n for n in _NAME.findall(text) if not n.startswith(("I'", "I’"))}  # I'm is not a name
    if len(names) >= _MANY_NAMES or any(_ODD_NAME.search(name) for name in names):
        return True
    return any(re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text, re.IGNORECASE) for word in renderings)


_COMPARE_WORDS: str = "words"
_COMPARE_CHARS: str = "chars"
_COMPARE_PINYIN: str = "pinyin"
_COMPARE_KANA: str = "kana"
# Share of combining marks above which a script is compared by character:
# Devanagari, Bengali, Tamil, Thai ... are written with vowel signs that an
# ASR model spells one way and a book another.
_MARK_HEAVY_SHARE: float = 0.10
# Devanagari spelling variants that sound the same: nukta dropped,
# chandrabindu written as anusvara.
_INDIC_FOLDS: dict[int, int | None] = {0x093C: None, 0x0901: 0x0902}

_kakasi: Any = None


def _comparison_mode(reference: str) -> str:
    """How a transcript of *reference* should be compared with it.

    * ``words`` - space-delimited scripts with a stable spelling (English,
      French, Russian ...).
    * ``pinyin`` - Chinese: by syllable sound, so a homophone the ASR model
      chose ("小鹤" for "小禾") or traditional characters do not count as errors.
    * ``kana`` - Japanese: by reading, so kanji written as kana (or the
      other way round) does not count.
    * ``chars`` - Korean, and scripts whose spelling varies between writers
      (Hindi and other Indic scripts, Thai): by character.
    """
    han = kana = hangul = marks = letters = 0
    for char in reference:
        code = ord(char)
        if 0x3040 <= code <= 0x30FF or 0x31F0 <= code <= 0x31FF:
            kana += 1
        elif 0xAC00 <= code <= 0xD7AF or 0x1100 <= code <= 0x11FF or 0x3130 <= code <= 0x318F:
            hangul += 1
        elif _CJK_PATTERN.match(char):
            han += 1
        category = unicodedata.category(char)[0]
        if category == "M":
            marks += 1
        if category in "LM":
            letters += 1
    if kana:
        return _COMPARE_KANA
    if han:
        return _COMPARE_PINYIN
    if hangul or (letters and marks / letters > _MARK_HEAVY_SHARE):
        return _COMPARE_CHARS
    return _COMPARE_WORDS


def _to_pinyin(text: str) -> str | None:
    """*text* with every Han character replaced by its toneless pinyin, or None without pypinyin."""
    try:
        from pypinyin import lazy_pinyin  # type: ignore
    except ImportError:
        return None
    return " ".join(lazy_pinyin(text, errors=lambda other: [other]))


def _to_kana(text: str) -> str | None:
    """*text* in hiragana, or None without pykakasi."""
    global _kakasi
    try:
        if _kakasi is None:
            import pykakasi  # type: ignore
            _kakasi = pykakasi.kakasi()
        return "".join(item["hira"] for item in _kakasi.convert(text))
    except ImportError:
        return None
    except Exception as exc:
        logger.debug("[verify] Could not convert Japanese text to kana: %s", exc)
        return None


def _normalize_for_compare(text: str, mode: str | None = None) -> list[str]:
    """Lower-cases, strips punctuation and tokenizes for transcript comparison.

    Parameters
    ----------
    text : str
        The reference text or a transcript of it.
    mode : str | None
        One of the ``_COMPARE_*`` modes; by default the mode that suits
        *text* itself. A transcript must be tokenized with the mode of its
        reference, so both sides are cut the same way.

    Returns
    -------
    list[str]
        Words, characters, pinyin syllables or kana, depending on the mode.
    """
    mode = mode or _comparison_mode(text)
    text = unicodedata.normalize("NFKC", text).lower()
    if mode == _COMPARE_PINYIN:
        text = _to_pinyin(text) or text
    elif mode == _COMPARE_KANA:
        text = _to_kana(text) or text
    elif mode == _COMPARE_CHARS:
        text = text.translate(_INDIC_FOLDS)
    else:
        text = _NUMBER_PATTERN.sub(lambda m: " " + (_say_number(m.group()) or m.group()) + " ", text)
    # Letters, digits and combining marks are kept. The marks matter: \w does
    # not match them, and dropping them cuts every Devanagari, Thai or Arabic
    # word into loose consonants.
    text = "".join(
        char if char.isspace() or unicodedata.category(char)[0] in "LMN" else " " for char in text
    )
    tokens: list[str] = []
    for word in text.split():
        if mode in (_COMPARE_CHARS, _COMPARE_KANA) or _CJK_PATTERN.search(word):
            tokens.extend(word)
        else:
            tokens.append(word)
    return tokens


def error_rate(reference: str, hypothesis: str, fold: dict[str, str] | None = None) -> float:
    """Token error rate between a text and a transcript of it.

    English and other space-delimited text is compared word by word; Chinese
    by syllable sound and Japanese by reading (when ``pypinyin`` /
    ``pykakasi`` are installed), other scripts by character. See
    :func:`_comparison_mode`. *fold* maps words that count as the same.

    Returns
    -------
    float
        Edit distance divided by the reference length; 0.0 for identical
        texts, and 1.0 or more when little of the reference was spoken.
    """
    mode = _comparison_mode(reference)
    ref = _normalize_for_compare(reference, mode)
    hyp = _normalize_for_compare(hypothesis, mode)
    if fold:
        ref, hyp = [fold.get(t, t) for t in ref], [fold.get(t, t) for t in hyp]
    if not ref:
        return 0.0 if not hyp else 1.0
    previous = list(range(len(hyp) + 1))
    for i, ref_token in enumerate(ref, 1):
        current = [i]
        for j, hyp_token in enumerate(hyp, 1):
            cost = 0 if ref_token == hyp_token else 1
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost))
        previous = current
    return previous[-1] / len(ref)


_ASR_LOAD_LOCK = threading.Lock()


class ChunkVerifier:
    """Judges synthesized chunks. One instance is shared by all GPU workers.

    Parameters
    ----------
    mode : str
        One of :data:`VERIFY_MODES`.
    language : str
        Book language name (``config.language``), used as the ASR language hint.
    speed : float
        Speaking speed the TTS model was asked for (1.0 = normal).
    asr_model : str
        Whisper model id for ``mode="asr"``.
    max_error_rate : float
        Transcript error rate above which a chunk is rejected.
    voice_file : str | None
        Narrator clip for the voice check.
    check_voice : bool
        Also reject chunks whose speaker embedding is less similar to
        *voice_file* than *min_voice_similarity*. Independent of *mode*.
    min_voice_similarity : float
        Cosine floor for the voice check.
    fold : dict[str, str] | None
        Respellings that count as the word they stand for in a transcript.
    renderings : Collection[str]
        Pronunciations applied to the book; ``"difficult"`` transcribes chunks holding one.
    """

    def __init__(
        self,
        mode: str = "duration",
        language: str = "English",
        speed: float = 1.0,
        asr_model: str = "openai/whisper-large-v3-turbo",
        max_error_rate: float = 0.3,
        voice_file: str | None = None,
        check_voice: bool = False,
        min_voice_similarity: float = 0.5,
        fold: dict[str, str] | None = None,
        renderings: Collection[str] = (),
    ) -> None:
        mode = (mode or "off").lower().strip()
        self.mode: str = mode if mode in VERIFY_MODES else "duration"
        self.language: str = language or "English"
        self.speed: float = float(speed or 1.0)
        self.asr_model: str = asr_model
        self.max_error_rate: float = float(max_error_rate)
        self.min_voice_similarity: float = float(min_voice_similarity)
        self.voice_file: str | None = voice_file
        self.fold: dict[str, str] = dict(fold or {})
        self.renderings: tuple[str, ...] = tuple(renderings)
        # Informational counts for "difficult" mode; a lost update between workers does not matter.
        self.checked: int = 0
        self.transcribed: int = 0
        self.check_voice: bool = bool(check_voice)
        if self.check_voice and not (voice_file and os.path.isfile(voice_file)):
            logger.info("[verify] Voice check skipped: no narrator clip.")
            self.check_voice = False
        self._voice_models: dict[str, Any] = {}
        self._voice_ref: Any = None
        self._voice_failed: bool = False
        self._voice_floor: float | None = None   # the loaded model's floor; None until it is known
        self._expressive_floor: float | None = None
        # One Whisper per device, each behind its own lock: with a single
        # shared model every GPU worker queued behind the others' transcripts.
        self._models: dict[str, tuple[Any, str]] = {}
        self._failed: set[str] = set()
        self.last_error: str = ""   # why the last ASR load failed, for callers that report it
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()
        # Advisory only: repeated word mix-ups become pronunciation suggestions.
        self.mismatches = MismatchTally()

    @property
    def enabled(self) -> bool:
        """False when no check would run."""
        return self.mode != "off" or self.check_voice

    # ── Voice similarity ─────────────────────────────────────────────────────

    def _voice_score(self, samples: Any, rate: int, device: str | None) -> float | None:
        """Similarity of a chunk to the narrator clip, or None when unavailable."""
        if self._voice_failed:
            return None
        device = device or self._freest_device()
        with self._lock_for("voice:" + device):
            try:
                model = self._voice_models.get(device)
                if model is None:
                    from audiobook_factory import voice_similarity
                    model = self._voice_models[device] = voice_similarity.VoiceSimilarity(device)
                if self._voice_ref is None:
                    import soundfile as sf
                    clip, clip_rate = sf.read(self.voice_file, dtype="float32")
                    self._voice_ref = model.embed(clip, clip_rate)
                score = float(model.similarity_to(self._voice_ref, samples, rate))
                if self._voice_floor is None:
                    floor = getattr(model, "floor", None)
                    self._voice_floor = floor(self.min_voice_similarity) if floor else self.min_voice_similarity
                    soft = self.min_voice_similarity - _EXPRESSIVE_VOICE_ALLOWANCE
                    self._expressive_floor = floor(soft) if floor else soft
                return score
            except Exception as exc:
                self._voice_failed = True  # log once, accept every chunk from here on
                logger.warning("[verify] Voice check unavailable (%s); not checking the voice.", exc)
                return None

    # ── Duration / silence ───────────────────────────────────────────────────

    def _check_signal(self, text: str, wav_bytes: bytes, duration: float,
                      stretch: float = 1.0) -> tuple[ChunkVerdict, Any, int]:
        """Runs the free checks and returns (verdict, samples, sample_rate)."""
        import numpy as np
        import soundfile as sf

        try:
            samples, rate = sf.read(io.BytesIO(wav_bytes), dtype="float32")
        except Exception as exc:
            return ChunkVerdict(False, f"unreadable audio ({exc})", 10.0), None, 0
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
        if samples.size == 0 or not np.isfinite(samples).all():
            return ChunkVerdict(False, "empty or non-finite audio", 10.0), samples, rate

        rms = float(np.sqrt(np.mean(np.square(samples))))
        if rms < _SILENCE_RMS:
            return ChunkVerdict(False, f"silent (rms {rms:.5f})", 10.0), samples, rate

        actual = float(duration) if duration and duration > 0 else samples.size / float(rate)
        expected = expected_seconds(text, self.speed)
        if expected > _MIN_RATIO_APPLIES_ABOVE_SEC and actual < expected * _MIN_RATIO / stretch:
            return (
                ChunkVerdict(False, f"too short ({actual:.1f}s for ~{expected:.1f}s of text)",
                             min(_MAX_SCORE, expected / max(actual, 0.05))),
                samples, rate,
            )
        limit = max(expected * _MAX_RATIO + _MAX_SLACK_SEC, _MIN_LONG_LIMIT_SEC) * stretch
        if actual > limit:
            # Scaled so a take just over the limit scores about _MAX_RATIO.
            return (
                ChunkVerdict(False, f"too long ({actual:.1f}s for ~{expected:.1f}s of text)",
                             min(_MAX_SCORE, _MAX_RATIO * actual / limit)),
                samples, rate,
            )
        return ChunkVerdict(True), samples, rate

    # ── ASR ──────────────────────────────────────────────────────────────────

    def _lock_for(self, device: str) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(device, threading.Lock())

    @staticmethod
    def _freest_device(min_free_gb: float = 0.0) -> str:
        """The CUDA device with most free memory, or "cpu" (also when none has *min_free_gb* free)."""
        try:
            import torch
            if torch.cuda.is_available():
                free = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
                best = max(range(len(free)), key=free.__getitem__)
                if free[best] < min_free_gb * 1024 ** 3:
                    logger.info("[verify] No GPU has %.1f GB free (best: %.1f GB); scoring on the CPU.",
                                min_free_gb, free[best] / 1024 ** 3)
                    return "cpu"
                return f"cuda:{best}"
        except Exception as exc:
            logger.debug("Could not probe CUDA for the ASR verifier: %s", exc)
        return "cpu"

    def _load_asr(self, device: str) -> tuple[Any, str]:
        """Loads Whisper on *device*, preferring faster-whisper."""
        on_gpu = device.startswith("cuda")
        index = int(device.split(":")[1]) if on_gpu and ":" in device else 0
        try:
            from faster_whisper import WhisperModel  # type: ignore

            name = self.asr_model.split("/")[-1].replace("whisper-", "")
            kwargs: dict[str, Any] = {"compute_type": "float16" if on_gpu else "int8"}
            if on_gpu:
                kwargs.update(device="cuda", device_index=index)
            else:
                kwargs.update(device="cpu")
            model, backend = WhisperModel(name, **kwargs), "faster-whisper"
        except Exception as exc:
            # Not installed, or its CUDA/cuDNN build does not match this
            # machine: the transformers implementation needs nothing extra.
            if not isinstance(exc, ImportError):
                logger.info("[verify] faster-whisper unavailable (%s); using transformers Whisper.", exc)
            import torch
            from transformers import pipeline  # type: ignore

            model = pipeline(
                "automatic-speech-recognition",
                model=self.asr_model,
                device=index if on_gpu else -1,
                dtype=torch.float16 if on_gpu else torch.float32,
            )
            backend = "transformers"
        logger.info("[verify] ASR %s (%s) loaded on %s.", self.asr_model, backend, device)
        return model, backend

    def _model_for(self, device: str) -> tuple[Any, str] | None:
        """The Whisper of *device*, loaded on first use; None if it cannot load.

        The caller holds ``self._lock_for(device)``.
        """
        if device not in self._models and device not in self._failed:
            try:
                # One load at a time: two transformers loads from two threads
                # fail ("Cannot copy out of meta tensor"), seen on 2 x T4.
                with _ASR_LOAD_LOCK:
                    self._models[device] = self._load_asr(device)
            except Exception as exc:
                self._failed.add(device)
                self.last_error = str(exc) or type(exc).__name__
                logger.warning(
                    "[verify] Could not load ASR model %s on %s (%s). "
                    "Falling back to duration-only verification there.", self.asr_model, device, exc,
                )
        return self._models.get(device)

    def prepare(self, device: str | None = None) -> None:
        """Loads the Whisper of *device* now, if ASR checking is on.

        A GPU worker calls this before measuring free memory for its batch
        size, so the batches leave room for Whisper.
        """
        if self.mode not in _TRANSCRIPT_MODES:
            return
        device = device or self._freest_device()
        with self._lock_for(device):
            self._model_for(device)

    def _transcribe(self, samples: Any, rate: int, device: str | None = None) -> str | None:
        """Transcribes one chunk on *device*. Returns None when ASR is unavailable."""
        import numpy as np

        if rate != _ASR_SAMPLE_RATE:
            try:
                from math import gcd
                from scipy.signal import resample_poly  # type: ignore
                divisor = gcd(int(rate), _ASR_SAMPLE_RATE)
                samples = resample_poly(samples, _ASR_SAMPLE_RATE // divisor, int(rate) // divisor)
            except ImportError:
                positions = np.linspace(0, len(samples) - 1, int(len(samples) * _ASR_SAMPLE_RATE / rate))
                samples = np.interp(positions, np.arange(len(samples)), samples)
        samples = np.ascontiguousarray(samples, dtype=np.float32)
        language = _WHISPER_LANGUAGE_CODES.get(self.language.lower().strip())

        device = device or self._freest_device()
        with self._lock_for(device):
            loaded = self._model_for(device)
            if loaded is None:
                return None
            model, backend = loaded
            if backend == "faster-whisper":
                # No carry-over between 30 s windows: with it, one misheard
                # window makes Whisper repeat or invent the text that follows.
                # No prompt either: Whisper repeats a prompt back as speech
                # when a window starts quietly.
                segments, _ = model.transcribe(
                    samples, language=language, beam_size=1, condition_on_previous_text=False,
                )
                return " ".join(segment.text for segment in segments).strip()
            generate_kwargs = {"language": language} if language else {}
            # Whisper's own long-form pass, not 30 s windows: the windowed mode
            # can write the overlap of two windows twice, which reads as a
            # repeated sentence and rejects a good chunk (seen on Kaggle).
            result = model(
                {"array": samples, "sampling_rate": _ASR_SAMPLE_RATE},
                return_timestamps=True,
                generate_kwargs=generate_kwargs,
            )
            return (result.get("text") or "").strip() if isinstance(result, dict) else ""

    # ── Public API ───────────────────────────────────────────────────────────

    def check(self, text: str, wav_bytes: bytes, duration: float, device: str | None = None, *,
              expressive: bool = False, transcribe: bool = False) -> ChunkVerdict:
        """Judges one synthesized chunk.

        *device* is the GPU that made the chunk; its own Whisper transcribes
        it (None: the freest GPU). Never raises: a verifier failure accepts
        the chunk rather than failing the chapter. *expressive* marks a line
        meant to sound unlike neutral narration; *transcribe* forces the
        transcript check of ``"difficult"`` mode.
        """
        if not self.enabled:
            return ChunkVerdict(True)
        try:
            if self.mode == "off":
                import soundfile as sf
                samples, rate = sf.read(io.BytesIO(wav_bytes), dtype="float32")
                verdict = ChunkVerdict(True)
            else:
                stretch = _EXPRESSIVE_STRETCH if expressive else 1.0
                verdict, samples, rate = self._check_signal(text, wav_bytes, duration, stretch)
            wanted = self.mode == "asr"
            if self.mode == "difficult":
                wanted = expressive or transcribe or risky(text, self.renderings)
                self.checked += 1
                self.transcribed += wanted
            if verdict.ok and wanted and samples is not None:
                verdict = self._check_transcript(text, samples, rate, device, verdict)
            if verdict.ok and self.check_voice and samples is not None:
                verdict = self._check_voice(samples, rate, device, verdict, expressive)
            return verdict
        except Exception as exc:
            logger.warning("[verify] Chunk check failed (%s); accepting the chunk.", exc)
            return ChunkVerdict(True)

    def _check_transcript(self, text: str, samples: Any, rate: int, device: str | None,
                          verdict: ChunkVerdict) -> ChunkVerdict:
        transcript = self._transcribe(samples, rate, device)
        if transcript is None:
            return verdict
        rate_of_error = error_rate(text, transcript, self.fold)
        mode = _comparison_mode(text)
        if mode == _COMPARE_WORDS:
            self.mismatches.record(*([self.fold.get(t, t) for t in _normalize_for_compare(side, mode)]
                                     for side in (text, transcript)))
        if rate_of_error > self.max_error_rate:
            return ChunkVerdict(
                False, f"transcript mismatch ({rate_of_error:.0%} of the text differs)",
                min(_MAX_SCORE, rate_of_error),
            )
        return ChunkVerdict(True, "", rate_of_error)

    def _check_voice(self, samples: Any, rate: int, device: str | None, verdict: ChunkVerdict,
                     expressive: bool = False) -> ChunkVerdict:
        if len(samples) / float(rate) < MIN_VOICE_CHECK_SECONDS:
            logger.debug("[verify] Chunk under %.1f s: voice check skipped, counted as passed.", MIN_VOICE_CHECK_SECONDS)
            return verdict
        similarity = self._voice_score(samples, rate, device)
        floor = self._voice_floor if self._voice_floor is not None else self.min_voice_similarity
        if expressive:
            floor = self._expressive_floor if self._expressive_floor is not None \
                else floor - _EXPRESSIVE_VOICE_ALLOWANCE
        if similarity is None or similarity >= floor:
            return verdict
        # Badness grows with the gap below the floor; capped like every other score.
        return ChunkVerdict(
            False,
            f"{VOICE_DIFFERS} (similarity {similarity:.2f}, floor {floor:.2f})",
            min(_MAX_SCORE, 1.0 + (floor - similarity) * 5.0),
        )

    def close(self) -> None:
        """Releases the ASR and voice models."""
        for model in list(self._voice_models.values()):
            model.close()
        self._voice_models.clear()
        for device in list(self._models):
            with self._lock_for(device):
                self._models.pop(device, None)
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
