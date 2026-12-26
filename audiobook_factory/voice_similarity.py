"""
audiobook_factory/voice_similarity.py
=====================================
Speaker-embedding similarity, used to check that every chunk still sounds
like the narrator clip.

The embedder is SpeechBrain ECAPA (``speechbrain/spkrec-ecapa-voxceleb``,
Apache-2.0). When SpeechBrain is missing or fails to import, the
``microsoft/wavlm-base-plus-sv`` x-vector model from ``transformers`` is used
instead. Preprocessing matches the Kaggle scorer, so app flags and README
numbers agree: mono, 16 kHz, up to six evenly spaced 20 s windows, mean cosine.

The model loads on first use and is released by :meth:`VoiceSimilarity.close`.
"""
from __future__ import annotations

import importlib.util
import logging
import os
import threading
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_SAMPLE_RATE: int = 16000
_WINDOW_SEC: int = 20
_MAX_WINDOWS: int = 6
_ECAPA_SOURCE: str = "speechbrain/spkrec-ecapa-voxceleb"
_WAVLM_SOURCE: str = "microsoft/wavlm-base-plus-sv"
# Hub commits the models are pinned to (checked 2026-12-11); update both on purpose, after a check.
_ECAPA_REVISION: str = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"
_WAVLM_REVISION: str = "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e"
_LOAD_LOCK = threading.Lock()
_ECAPA_BACKEND: str = "speechbrain-ecapa"
_WAVLM_BACKEND: str = "wavlm-base-plus-sv"
# WavLM x-vector cosines run higher than ECAPA's. 0.86 is the threshold in the
# model card's example (https://huggingface.co/microsoft/wavlm-base-plus-sv);
# the card says the optimum is dataset-dependent: calibrate on Kaggle.
_WAVLM_DEFAULT_FLOOR: float = 0.86
_ECAPA_DEFAULT_FLOOR: float = 0.5   # = AudiobookConfig.verify_min_voice_similarity


def floor_for(backend: str, configured: float) -> float:
    """The similarity floor that fits *backend*'s score scale.

    The setting is on the ECAPA scale. WavLM scores run higher, so for WavLM
    the setting is mapped linearly onto WavLM's range: the ECAPA default (0.5)
    becomes WavLM's default (0.86) and 1.0 stays 1.0.
    shortcut: a straight-line map between two uncalibrated defaults; replace it with
    floors measured on Kaggle.
    """
    value = float(configured)
    if backend != _WAVLM_BACKEND:
        return value
    slope = (1.0 - _WAVLM_DEFAULT_FLOOR) / (1.0 - _ECAPA_DEFAULT_FLOOR)
    return min(1.0, max(0.0, _WAVLM_DEFAULT_FLOOR + (value - _ECAPA_DEFAULT_FLOOR) * slope))


def available() -> bool:
    """True when the speaker model that would load is already downloaded."""
    from .model_load import hub_folder

    source, revision = ((_ECAPA_SOURCE, _ECAPA_REVISION) if importlib.util.find_spec("speechbrain")
                        else (_WAVLM_SOURCE, _WAVLM_REVISION))
    return os.path.isdir(os.path.join(hub_folder(source), "snapshots", revision))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two vectors (0.0 when either is all zeros)."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def _to_16k_mono(wav: np.ndarray, sr: int) -> np.ndarray:
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if int(sr) != _SAMPLE_RATE and wav.size:
        try:
            from math import gcd
            from scipy.signal import resample_poly  # type: ignore
            div = gcd(int(sr), _SAMPLE_RATE)
            wav = resample_poly(wav, _SAMPLE_RATE // div, int(sr) // div).astype(np.float32)
        except ImportError:
            pos = np.linspace(0, len(wav) - 1, int(len(wav) * _SAMPLE_RATE / sr))
            wav = np.interp(pos, np.arange(len(wav)), wav).astype(np.float32)
    return np.ascontiguousarray(wav, dtype=np.float32)


def _window_starts(n: int) -> list[int]:
    win = _WINDOW_SEC * _SAMPLE_RATE
    if n <= win:
        return [0]
    k = min(_MAX_WINDOWS, n // win)
    return [int(i * (n - win) / max(1, k - 1)) for i in range(k)] if k > 1 else [0]


class VoiceSimilarity:
    """Speaker embedder with lazy loading.

    Parameters
    ----------
    device : str
        ``"cpu"`` or ``"cuda:N"``.
    """

    def __init__(self, device: str = "cpu") -> None:
        self.device: str = device or "cpu"
        self.backend: str = ""
        self._fn: Any = None

    def _load(self) -> None:
        if self._fn is not None:
            return
        with _LOAD_LOCK:  # two parallel transformers loads fail on 2 GPUs
            if self._fn is not None:
                return
            try:
                self._fn = self._load_ecapa()
                self.backend = _ECAPA_BACKEND
            except Exception as exc:
                logger.info("[voice] SpeechBrain unavailable (%s); using WavLM x-vector.", exc)
                self._fn = self._load_wavlm()
                self.backend = _WAVLM_BACKEND
            logger.info("[voice] Speaker model %s loaded on %s.", self.backend, self.device)

    def _load_ecapa(self) -> Any:
        import torch
        try:
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError:
            from speechbrain.pretrained import EncoderClassifier  # type: ignore
        from speechbrain.utils.fetching import FetchConfig
        clf = EncoderClassifier.from_hparams(
            source=_ECAPA_SOURCE, savedir=None, run_opts={"device": self.device},
            fetch_config=FetchConfig(revision=_ECAPA_REVISION),
        )
        self._model = clf

        def fn(a: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                t = torch.from_numpy(a)[None].to(self.device)
                return clf.encode_batch(t).squeeze().float().cpu().numpy()
        return fn

    def _load_wavlm(self) -> Any:
        import torch
        from transformers import AutoFeatureExtractor, WavLMForXVector
        extractor = AutoFeatureExtractor.from_pretrained(_WAVLM_SOURCE, revision=_WAVLM_REVISION)
        model = WavLMForXVector.from_pretrained(_WAVLM_SOURCE, revision=_WAVLM_REVISION).to(self.device).eval()
        self._model = model

        def fn(a: np.ndarray) -> np.ndarray:
            inputs = extractor(a, sampling_rate=_SAMPLE_RATE, return_tensors="pt")
            with torch.no_grad():
                out = model(**{k: v.to(self.device) for k, v in inputs.items()})
            return out.embeddings.squeeze().float().cpu().numpy()
        return fn

    def floor(self, configured: float) -> float:
        """Floor for the loaded model (see :func:`floor_for`); loads the model if needed."""
        self._load()
        used = floor_for(self.backend, configured)
        why = "mapped from the ECAPA-scale setting" if self.backend == _WAVLM_BACKEND else "the setting"
        logger.info("[voice] Similarity floor %.2f for %s (%s %.2f; model default floors: ECAPA 0.50, WavLM 0.86).", used, self.backend, why, float(configured))
        return used

    def embed(self, wav: np.ndarray, sr: int) -> np.ndarray:
        """Embedding of the first 20 s of *wav* (any rate, mono or stereo)."""
        self._load()
        audio = _to_16k_mono(wav, sr)[: _WINDOW_SEC * _SAMPLE_RATE]
        return np.asarray(self._fn(audio), dtype=np.float32).ravel()

    def similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity of two embeddings."""
        return cosine(a, b)

    def similarity_to(self, reference: np.ndarray, wav: np.ndarray, sr: int) -> float:
        """Mean cosine between *reference* and up to six 20 s windows of *wav*."""
        self._load()
        audio = _to_16k_mono(wav, sr)
        win = _WINDOW_SEC * _SAMPLE_RATE
        sims = [cosine(self._fn(audio[s:s + win]), reference) for s in _window_starts(len(audio))]
        return float(np.mean(sims))

    def close(self) -> None:
        """Releases the model."""
        self._fn = None
        self._model = None
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
