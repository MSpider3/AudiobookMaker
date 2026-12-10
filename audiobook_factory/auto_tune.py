"""
audiobook_factory/auto_tune.py
==============================
Pick the sampling settings of a book by listening-by-machine to its start.

A 2-3 minute slice of chapter 1 is read with about four candidate settings
(temperature, top-p, speed, and engine options such as ``cfg`` where the
engine has them). Each take is scored by word errors (Whisper, the same
check the chunk verifier uses) and by voice similarity to the narrator clip.
The best take is the one with the fewest word errors among the takes whose
voice is close enough; when none is close enough, the most similar one, with
a warning. Nothing is applied here: the UI applies the winner only when the
user clicks "Use this".

Voice similarity comes from the shared ``voice_similarity.VoiceSimilarity``
(SpeechBrain ECAPA, WavLM-sv fallback) via :func:`voice_similarity_scorer`;
the floor defaults to ``verify_min_voice_similarity``.
"""
from __future__ import annotations

from audiobook_factory.utils import md_escape

import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from audiobook_factory.engine_trial import TrialRefused, TrialResult, TrialVariant

logger = logging.getLogger(__name__)

__all__ = [
    "Take", "TuneReport", "slice_text", "candidate_variants", "pick_best",
    "run_auto_tune", "voice_similarity_scorer", "format_table", "stop_if_busy",
]

_SLICE_SECONDS: float = 150.0          # middle of the 2-3 minute window
_MIN_TEMPERATURE: float = 0.05
_SPEED_STEP: float = 0.05
_OPTION_STEP: float = 0.2              # relative change of a cfg-like engine option
_FALLBACK_FLOOR: float = 0.5           # provisional, as verify_min_voice_similarity (decision U6)
_SENTENCE_END = re.compile(r"(?<=[.!?。！？])\s+")


def slice_text(text: str, seconds: float = _SLICE_SECONDS) -> str:
    """The start of *text* that takes about *seconds* to read, cut at a sentence end."""
    from audiobook_factory.chunk_verifier import expected_seconds

    kept: list[str] = []
    total = 0.0
    for paragraph in re.split(r"\n\s*\n", text or ""):
        paragraph = " ".join(paragraph.split())
        if not paragraph:
            continue
        sentences: list[str] = []
        for sentence in _SENTENCE_END.split(paragraph):
            sentences.append(sentence)
            total += expected_seconds(sentence)
            if total >= seconds:
                kept.append(" ".join(sentences))
                return "\n\n".join(kept)
        kept.append(paragraph)
    return "\n\n".join(kept)


def _clamp(value: float, low: float | None, high: float | None) -> float:
    if low is not None:
        value = max(low, value)
    if high is not None:
        value = min(high, value)
    return round(value, 2)


def candidate_variants(engine: str, base: dict[str, Any], info: Any = None) -> list[TrialVariant]:
    """About four settings to try: the current one and three neighbours.

    Parameters
    ----------
    engine : str
        Engine name.
    base : dict
        Current ``temperature``, ``top_p``, ``speed`` and ``tts_options``.
    info : ProviderInfo | None
        ``supports_speed`` and ``options`` decide the engine-specific part.
    """
    temp = float(base.get("temperature", 0.3))
    top_p = float(base.get("top_p", 0.8))
    speed = float(base.get("speed", 1.0))
    options = dict(base.get("tts_options") or {})
    cfg_option = next(
        (o for o in getattr(info, "options", ()) if o.kind == "float" and "cfg" in o.key.lower()), None,
    )

    def make(label: str, t: float, p: float, **extra: Any) -> TrialVariant:
        overrides: dict[str, Any] = {
            "temperature": _clamp(t, _MIN_TEMPERATURE, None), "top_p": _clamp(p, 0.1, 1.0), **extra,
        }
        return TrialVariant(engine=engine, label=label, overrides=overrides)

    # The user's own settings are tried as they are; only the variants are clamped.
    current = TrialVariant(engine=engine, label="current", overrides={"temperature": temp, "top_p": top_p})

    def cfg_extra(factor: float) -> dict[str, Any]:
        if cfg_option is None:
            return {}
        current = float(options.get(cfg_option.key, cfg_option.default or 0.0))
        value = _clamp(current * factor, cfg_option.minimum, cfg_option.maximum)
        return {"tts_options": {**options, cfg_option.key: value}}

    variants = [
        current,
        make("steadier", temp * 0.7, top_p - 0.1, **cfg_extra(1 + _OPTION_STEP)),
        make("livelier", temp * 1.3, top_p + 0.1, **cfg_extra(1 - _OPTION_STEP)),
    ]
    if getattr(info, "supports_speed", False):
        variants.append(make("slower", temp, top_p, speed=_clamp(speed - _SPEED_STEP, 0.5, None)))
    else:
        variants.append(make("very steady", temp * 0.5, min(top_p, 0.7)))
    return variants


@dataclass
class Take:
    """One scored candidate."""

    label: str
    overrides: dict[str, Any] = field(default_factory=dict)
    wav_path: str = ""
    ok: bool = False
    error: str = ""
    word_error: float | None = None
    similarity: float | None = None
    score_error: str = ""


def pick_best(takes: list[Take], floor: float) -> tuple[Take | None, str]:
    """The take to use, and a warning ("" when there is none).

    Lowest word errors among takes at or above *floor* similarity; a take
    without a similarity score counts as passing. A take whose speech could
    not be recognised is never ranked (no pick on similarity alone); when
    none could be scored there is no pick. When none passes the floor, the
    most similar scored take, with a warning.
    """
    usable = [t for t in takes if t.ok]
    if not usable:
        return None, "No take could be scored; keep your current settings."
    scored = [t for t in usable if t.word_error is not None]
    skipped = [t for t in usable if t.word_error is None]
    reason = next((t.score_error for t in skipped if t.score_error), "speech recognition unavailable")
    if not scored:
        return None, f"Could not score the takes (speech recognition failed: {reason}). Free the GPU or try again."
    note = (f" Not scored (speech recognition failed: {reason}): {', '.join(t.label for t in skipped)}."
            if skipped else "")
    passing = [t for t in scored if t.similarity is None or t.similarity >= floor]
    if passing:
        best = min(passing, key=lambda t: (t.word_error, -(t.similarity or 0.0)))
        if all(t.similarity is None for t in scored):
            return best, "Voice similarity could not be measured; chosen by word errors only." + note
        return best, note.strip()
    best = max(scored, key=lambda t: t.similarity or 0.0)
    return best, (
        f"No take sounded close enough to the narrator (similarity floor {floor:.2f}); "
        f"showing the closest one, '{best.label}'. Check the reference clip." + note
    )


def voice_similarity_scorer(
    device: str = "cpu",
) -> tuple[Callable[[str, str], float | None], Callable[[float | None], float], Callable[[], None]]:
    """``(score(reference_wav, take_wav) -> cosine or None, floor_for(configured), close)``.

    Wraps the shared :class:`voice_similarity.VoiceSimilarity` (ECAPA, WavLM-sv
    fallback). The score is None when no speaker model can be loaded.
    ``floor_for`` maps the user's floor (None: the config default) to the
    loaded model's scale, as the chunk verifier does.
    """
    import soundfile as sf
    from audiobook_factory.config import AudiobookConfig
    from audiobook_factory.voice_similarity import VoiceSimilarity

    model = VoiceSimilarity(device)

    def floor_for(configured: float | None) -> float:
        value = float(AudiobookConfig().verify_min_voice_similarity if configured is None else configured)
        try:
            return model.floor(value)
        except Exception as exc:  # no speaker model: nothing is scored, the floor is unused
            logger.info("No speaker model for the floor (%s); using %.2f.", exc, value)
            return value

    def read(path: str) -> tuple[Any, int]:
        samples, rate = sf.read(path, dtype="float32", always_2d=True)
        return samples.mean(axis=1), rate

    def score(reference: str, take: str) -> float | None:
        try:
            ref_wav, ref_rate = read(reference)
            take_wav, take_rate = read(take)
            return float(model.similarity_to(model.embed(ref_wav, ref_rate), take_wav, take_rate))
        except Exception as exc:
            logger.warning("No speaker model available (%s); similarity is not scored.", exc)
            return None

    return score, floor_for, model.close


@dataclass
class TuneReport:
    """Outcome of an auto-tune run."""

    text: str
    takes: list[Take]
    best: Take | None
    warning: str
    floor: float

    @property
    def table(self) -> str:
        return format_table(self.takes, self.best, self.floor)


def format_table(takes: list[Take], best: Take | None = None, floor: float | None = None) -> str:
    """The takes as a Markdown table."""
    rows = ["| Take | Word errors | Voice similarity | Settings |", "|---|---|---|---|"]
    for t in takes:
        if not t.ok:
            rows.append(f"| {t.label} | failed: {md_escape(t.error[:60])} | | |")
            continue
        errors = f"{t.word_error:.0%}" if t.word_error is not None else "?"
        sim = f"{t.similarity:.2f}" if t.similarity is not None else "n/a"
        mark = " **(best)**" if best is not None and t is best else ""
        settings = ", ".join(f"{k}={v}" for k, v in t.overrides.items() if k != "tts_options")
        rows.append(f"| {t.label}{mark} | {errors} | {sim} | {settings} |")
    if floor is not None:
        rows.append(f"\nSimilarity floor: {floor:.2f}")
    return "\n".join(rows)


def _default_trial(variants: list[TrialVariant], voice: str, transcript: str, text: str, out_dir: str,
                   language: str, device: str) -> list[TrialResult]:
    from audiobook_factory.engine_trial import try_engines
    return try_engines(variants, voice, transcript, text, out_dir, language, device, log=logger.info)


def _default_wer(results: list[TrialResult], text: str, language: str, device: str,
                 check: Callable[[], None] | None = None) -> None:
    from audiobook_factory.engine_trial import score_with_whisper
    score_with_whisper(results, text, language, device, check)


def stop_if_busy(check: Callable[[], str] | None) -> None:
    """Raises ``TrialRefused`` when *check* returns a reason (e.g. the backend started a book)."""
    reason = check() if check else ""
    if reason:
        raise TrialRefused(f"Stopped: {reason.removeprefix('⚠️').strip()}")


def run_auto_tune(
    chapter_text: str,
    engine: str,
    base: dict[str, Any],
    voice: str,
    transcript: str,
    out_dir: str,
    *,
    language: str = "English",
    device: str = "cuda:0",
    floor: float | None = None,
    info: Any = None,
    guard: Callable[[], Any] | None = None,
    trial: Callable[..., list[TrialResult]] = _default_trial,
    wer_fn: Callable[..., None] = _default_wer,
    similarity: Callable[[str, str], float | None] | None = None,
    check: Callable[[], str] | None = None,
    score_device: str | Callable[[], str] | None = None,
) -> TuneReport:
    """Tries the candidate settings on a slice of chapter 1 and scores them.

    Holds the GPU for the whole run (``guard``, default
    :func:`engine_trial.gpu_exclusive`), so it is refused while a book is
    generating and no book starts in the middle of it. *check* returns a
    reason to stop ("" to go on); it runs before each take is scored, and the
    models of this process are freed when it stops. *score_device* is where
    Whisper and the speaker model run (None: ``device`` and the CPU); a callable is
    called after the takes, when the backend has had time to claim its GPU. The model hooks
    (``trial``, ``wer_fn``, ``similarity``) are injectable for tests.

    Raises
    ------
    TrialRefused
        A book is being generated.
    ValueError
        *chapter_text* has no text.
    """
    from audiobook_factory.engine_trial import gpu_exclusive

    sample = slice_text(chapter_text)
    if not sample.strip():
        raise ValueError("There is no text to tune on.")
    os.makedirs(out_dir, exist_ok=True)
    variants = candidate_variants(engine, base, info)

    def resolve_floor(configured: float | None) -> float:
        return _FALLBACK_FLOOR if configured is None else configured

    close: Callable[[], None] = lambda: None  # noqa: E731
    with (guard or gpu_exclusive)():
        try:
            results = trial(variants, voice, transcript, sample, out_dir, language, device)
            stop_if_busy(check)
            if callable(score_device):
                score_device = score_device()
            if check is None:
                wer_fn(results, sample, language, score_device or device)
            else:
                wer_fn(results, sample, language, score_device or device, check=lambda: stop_if_busy(check))
            if similarity is None:
                similarity, resolve_floor, close = voice_similarity_scorer(score_device or "cpu")
            takes = []
            for variant, result in zip(variants, results):
                take = Take(label=variant.label, overrides=variant.overrides, wav_path=result.wav_path,
                            ok=result.ok, error=result.error, word_error=result.word_error,
                            score_error=getattr(result, "score_error", ""))
                if result.ok:
                    stop_if_busy(check)
                    try:
                        take.similarity = similarity(voice, result.wav_path)
                    except Exception as exc:
                        logger.warning("Voice similarity failed for %s: %s", variant.label, exc)
                takes.append(take)
            used_floor = resolve_floor(floor)
        finally:
            close()
    best, warning = pick_best(takes, used_floor)
    return TuneReport(text=sample, takes=takes, best=best, warning=warning, floor=used_floor)
