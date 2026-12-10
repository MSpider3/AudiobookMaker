"""
audiobook_factory/tts_providers/registry.py
============================================
Single source of truth for which TTS providers exist.

Provider modules are imported lazily, so listing providers (for the UI
dropdown, ``--help`` text or settings validation) never loads torch or any
model library.
"""
from __future__ import annotations

import importlib
import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from audiobook_factory.tts_providers.base_tts_provider import BaseTTSProvider, ProviderInfo

logger = logging.getLogger(__name__)

# canonical name → (module, class name)
_PROVIDERS: dict[str, tuple[str, str]] = {
    "qwen":      ("audiobook_factory.tts_providers.qwen_provider", "QwenTTSProvider"),
    "indextts":  ("audiobook_factory.tts_providers.indextts_provider", "IndexTTSProvider"),
    "moss":      ("audiobook_factory.tts_providers.moss_provider", "MossTTSProvider"),
    "omnivoice": ("audiobook_factory.tts_providers.omnivoice_provider", "OmniVoiceProvider"),
    "fish":      ("audiobook_factory.tts_providers.fish_provider", "FishSpeechProvider"),
    "higgs":     ("audiobook_factory.tts_providers.higgs_provider", "HiggsAudioProvider"),
    "f5tts":     ("audiobook_factory.tts_providers.f5tts_provider", "F5TTSProvider"),
    "breeze":    ("audiobook_factory.tts_providers.breeze_provider", "BreezeTTSProvider"),
    "ming":      ("audiobook_factory.tts_providers.ming_provider", "MingTTSProvider"),
    "maya":      ("audiobook_factory.tts_providers.maya_provider", "MayaTTSProvider"),
    "chatterbox": ("audiobook_factory.tts_providers.chatterbox_provider", "ChatterboxProvider"),
    "voxcpm":    ("audiobook_factory.tts_providers.voxcpm_provider", "VoxCPMProvider"),
    "dots":      ("audiobook_factory.tts_providers.dots_provider", "DotsTTSProvider"),
    "pocket":    ("audiobook_factory.tts_providers.pocket_provider", "PocketTTSProvider"),
    "kitten":    ("audiobook_factory.tts_providers.kitten_provider", "KittenTTSProvider"),
    "drama3":    ("audiobook_factory.tts_providers.drama3_provider", "Drama3Provider"),
    "silero":    ("audiobook_factory.tts_providers.silero_provider", "SileroProvider"),
    "voxtral":   ("audiobook_factory.tts_providers.voxtral_provider", "VoxtralProvider"),
    "kokoro":    ("audiobook_factory.tts_providers.kokoro_provider", "KokoroProvider"),
    "magpie":    ("audiobook_factory.tts_providers.magpie_provider", "MagpieProvider"),
    "phonon":    ("audiobook_factory.tts_providers.phonon_provider", "PhononProvider"),
    "phonon40":  ("audiobook_factory.tts_providers.phonon_provider", "Phonon40Provider"),
    "mock":      ("tests.fixtures.mock_provider", "MockTTSProvider"),
}

_ALIASES: dict[str, str] = {
    "": "qwen", "qwen3": "qwen", "qwen3-tts": "qwen",
    "index-tts": "indextts", "indextts2": "indextts", "indextts-2": "indextts",
    "indextts-2.5": "indextts", "index-tts-2.5": "indextts",
    "moss-tts": "moss", "mosstts": "moss",
    "omni-voice": "omnivoice",
    "fish-speech": "fish", "fishspeech": "fish", "s2-pro": "fish", "fish-s2-pro": "fish",
    "higgs-audio": "higgs", "higgs-audio-v3": "higgs", "higgs-v3": "higgs", "higgs-tts": "higgs",
    "f5-tts": "f5tts", "f5_tts": "f5tts",
    "breeze-tts": "breeze", "breeze-tts-2": "breeze",
    "ming-tts": "ming", "ming-3.0-tts": "ming", "ming3": "ming",
    "maya2": "maya", "maya-2": "maya", "maya2-native": "maya", "maya-2-native": "maya", "maya3": "maya",
    "chatterbox-tts": "chatterbox", "chatterbox-multilingual": "chatterbox", "chatterbox-v3": "chatterbox",
    "voxcpm2": "voxcpm", "vox-cpm": "voxcpm", "vox-cpm2": "voxcpm", "voxcpm-2": "voxcpm",
    "dots-tts": "dots", "dots.tts": "dots", "dotstts": "dots", "dots_tts": "dots",
    "pocket-tts": "pocket", "pockettts": "pocket", "kyutai-pocket": "pocket",
    "kitten-tts": "kitten", "kittentts": "kitten", "kitten-tts-2": "kitten", "kitten2": "kitten", "kittenml": "kitten",
    "drama-3": "drama3", "drama_3": "drama3", "fish-drama-3": "drama3", "drama": "drama3",
    "silero-tts": "silero", "sileromodels": "silero",
    "voxtral-tts": "voxtral", "voxtral-4b": "voxtral", "crispasr": "voxtral",
    "kokoro-82m": "kokoro", "kokoro82m": "kokoro", "kokoro-tts": "kokoro",
    "phonon-31m": "phonon", "phonon31m": "phonon", "phonon-31m-en": "phonon", "gradium-phonon": "phonon",
    "phonon-40m": "phonon40", "phonon40m": "phonon40", "phonon-40m-multilingual": "phonon40",
    "magpie-tts": "magpie", "magpietts": "magpie", "nemo-magpie": "magpie", "magpie-tts-multilingual": "magpie",
    "dummy": "mock", "test": "mock",
}

# Measured speed on Kaggle T4 GPUs, for the run-time estimate (estimate.py):
# engine -> (audio seconds per synthesis second on 2 T4s, gain from the 2nd GPU).
# Source: README.md "Measured on Kaggle (2 x Tesla T4)" table (long chapters),
# the Ming line under it (0.44x per T4, 0.61x on two) and the "Every engine"
# table for Breeze (about 0.9x) and F5 (1.9x, a short chapter). Gain None =
# not measured, so only the two-GPU figure can be used. Engines absent here
# have no estimate.
ENGINE_SPEED_T4: dict[str, tuple[float, float | None]] = {
    "qwen":      (3.3, 1.6),
    "higgs":     (3.1, 1.6),
    "omnivoice": (0.6, 1.95),
    "indextts":  (0.6, 1.85),
    "moss":      (0.6, 1.85),
    "fish":      (0.5, 1.45),
    "ming":      (0.61, 0.61 / 0.44),
    "breeze":    (0.9, None),
    "f5tts":     (1.9, None),
    # Maya: Kaggle 2026-12, one 3-chapter book: 368 s on two T4s, 444 s on one, for ~615 s of
    # audio; minus an assumed 120-150 s model load (not logged separately).
    "maya":      (2.5, 1.3),
}

# Not offered in the UI or CLI help.
_HIDDEN: frozenset[str] = frozenset({"mock"})


def canonical_name(name: str | None) -> str:
    """Maps a provider name or alias to its registry key.

    Raises
    ------
    ValueError
        If the name is not a known provider or alias.
    """
    key = (name or "").lower().strip()
    key = _ALIASES.get(key, key)
    if key not in _PROVIDERS:
        raise ValueError(
            f"Unknown TTS provider: '{name}'. "
            f"Currently supported: {', '.join(repr(n) for n in provider_names(include_hidden=True))}."
        )
    return key


def is_known_provider(name: str | None) -> bool:
    """Returns True if *name* is a registered provider name or alias."""
    try:
        canonical_name(name)
        return True
    except ValueError:
        return False


def provider_names(include_hidden: bool = False) -> list[str]:
    """Returns registered provider keys in display order."""
    return [n for n in _PROVIDERS if include_hidden or n not in _HIDDEN]


def provider_class(name: str | None) -> type["BaseTTSProvider"]:
    """Imports and returns the provider class for *name*."""
    module_name, class_name = _PROVIDERS[canonical_name(name)]
    module = importlib.import_module(module_name)
    return getattr(module, class_name)


def provider_info(name: str | None) -> "ProviderInfo":
    """Returns the capability description of the provider *name*."""
    return provider_class(name).info()


def list_providers(include_hidden: bool = False) -> list["ProviderInfo"]:
    """Returns the capability descriptions of every importable provider.

    A provider whose module fails to import is skipped with a warning rather
    than breaking the UI for every other engine.
    """
    infos = []
    for name in provider_names(include_hidden=include_hidden):
        try:
            infos.append(provider_info(name))
        except Exception as exc:
            logger.warning("TTS provider '%s' is unavailable: %s", name, exc)
    return infos


def apply_recommended_settings(name: str | None, settings: dict, explicit: set[str] | None = None) -> dict:
    """Fills a settings dict with the provider's recommended sampling values.

    Args:
        name: Provider name or alias.
        settings: ``AudiobookConfig`` field values (mutated and returned).
        explicit: Keys the user set deliberately; these are never overwritten.

    Returns:
        ``settings``, with every recommended key not in ``explicit`` set.
    """
    explicit = explicit or set()
    try:
        recommended = provider_info(name).recommended_settings
    except Exception as exc:
        logger.debug("No recommended settings for provider %r: %s", name, exc)
        return settings
    for key, value in recommended.items():
        if key not in explicit:
            settings[key] = value
    return settings
