"""
audiobook_factory/tts_providers/phonon_provider.py
===================================================
Phonon (Gradium): small text-to-speech models with built-in voices, no
cloning, run on the CPU by a Rust runtime (no PyTorch). 24 kHz output.

* ``phonon`` : Phonon 31m, English only. Weights Apache-2.0, not gated.
* ``phonon40`` : Phonon 40m, one model per language (en fr de es pt ar nl fi hi
  it ja ko no pl sv) and a multilingual one (the first five). Weights CC BY-NC
  4.0 (non-commercial use only) and gated: accept the terms on the model page
  and set ``HF_TOKEN``.

Upstream: https://github.com/gradium-ai/xn-ptts (PyPI ``ptts`` 0.8.4, code MIT
OR Apache-2.0; API: ptts-pyo3/README.md and python/ptts/__init__.pyi there).

* ``ptts.TTS("hf://gradium/phonon-31m-en", lang="en", device="cpu")`` loads a
  model (``lang`` is required: it picks the text normaliser);
  ``tts.synth(text, voice=<name>)`` returns a 1-D float32 array at
  ``tts.sample_rate`` (24 kHz).
* Voices come from the catalogue https://huggingface.co/gradium/phonon-voices
  (Apache-2.0, 160 voices): a name the model lacks is looked up there and
  downloaded on first use. A voice speaks its own language, so the book's
  language picks the voices that are offered.
* Voice cloning is only available through the hosted Gradium Studio (the
  encoders are not released), so these are preset-only engines.
"""
from __future__ import annotations

import logging
import os
import threading
from typing import TYPE_CHECKING, Any

from audiobook_factory.tts_providers.base_tts_provider import (
    BaseTTSProvider,
    ProviderInfo,
    ProviderOption,
)

if TYPE_CHECKING:
    from audiobook_factory.pipeline import AudiobookConfig

logger = logging.getLogger(__name__)

_SAMPLE_RATE: int = 24000
_MAX_THREADS: int = 4   # upstream: the default of one thread per core is slower for a single stream
_REPO_31M: str = "gradium/phonon-31m-en"
_REPO_40M_PREFIX: str = "gradium/phonon-40m-"
_REPO_40M_MULTI: str = _REPO_40M_PREFIX + "multilingual"
# config.language (lower case) -> ptts language code.
_LANGUAGES: dict[str, str] = {
    "english": "en", "french": "fr", "german": "de", "spanish": "es", "portuguese": "pt", "arabic": "ar",
    "dutch": "nl", "finnish": "fi", "hindi": "hi", "italian": "it", "japanese": "ja", "korean": "ko",
    "norwegian": "no", "polish": "pl", "swedish": "sv",
}
# Pinned Hugging Face commits as of 2026-12-11; ptts.TTS accepts "hf://owner/name@revision" for every file.
_REVISIONS: dict[str, str] = {
    "gradium/phonon-31m-en": "0a1604157a6c659480e779361a61f809451d0d49",
    "gradium/phonon-40m-en": "7f272ab628805f627d4551034d9b7be3555723e9",
    "gradium/phonon-40m-fr": "7db22da98fd41e5e7a7e78ef49998689438999f8",
    "gradium/phonon-40m-de": "c73d3ca41871acf1ed12c11850781a1f29eed43e",
    "gradium/phonon-40m-es": "10ebf088aa5f45982b1c418ecba239e6198efa40",
    "gradium/phonon-40m-pt": "ad0847cbc01113a323a027963e1ee5fe9bc1b2d6",
    "gradium/phonon-40m-ar": "ca178996b704fe683460e475b7bdc4e409381382",
    "gradium/phonon-40m-nl": "327dae12de9b8e6669f9a78ef0df08f13dc55b1d",
    "gradium/phonon-40m-fi": "a824fb0974ccd069372022d154ce69c21835717c",
    "gradium/phonon-40m-hi": "bca09534eb973fcacf087f67cab8e8400eba7451",
    "gradium/phonon-40m-it": "8dee8696bdeb7e7df54792e656e9ae7c00ad1ea9",
    "gradium/phonon-40m-ja": "3836dd92b398740fa098b4f1339adb057fa64a4a",
    "gradium/phonon-40m-ko": "465cbb073b089036a411a2b4884be569ef59cc3d",
    "gradium/phonon-40m-no": "af20d77ddb926d808a064c09ad560b8dd493f4e5",
    "gradium/phonon-40m-pl": "e8c97ceb00e15e1273849ed1e2114c0950409baf",
    "gradium/phonon-40m-sv": "0aa0272c5c36c98f82abe4c7019a76b5cd9296bd",
    "gradium/phonon-40m-multilingual": "6cd789ef4d045ecaaf164e8c49483f90f7346c48",
}
_VOICES_CATALOG: str = "hf://gradium/phonon-voices@bedb08b99d9e5470eb17fc0005b0049c7e54f748"  # as of 2026-12-11


def _hf_uri(repo: str) -> str:
    """``hf://repo@<pinned commit>``, or ``hf://repo`` for a repo with no pin."""
    revision = _REVISIONS.get(repo)
    return f"hf://{repo}@{revision}" if revision else f"hf://{repo}"


_MULTILINGUAL: frozenset[str] = frozenset({"en", "fr", "de", "es", "pt"})   # what phonon-40m-multilingual speaks
_TOKEN_VARIABLES: tuple[str, ...] = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")

# Voice names of gradium/phonon-voices (voices.jsonl), by language code.
_VOICES: dict[str, tuple[str, ...]] = {
    "en": (
        "Zoey", "Juniper", "Everly", "Harper", "Hadley", "Delia", "Easton", "Micah", "Trevor", "Russell",
        "Preston", "Miles", "Maeve", "Freya", "Pippa", "Elodie-Rose", "Imogen", "Lottie", "Alfie", "Hugh",
        "Edwin", "Spencer", "Toby", "Teddy", "Bryony", "Captain Silas Blackwater", "Morwenna of the Deep",
        "Old Mortlake", "Azgorath", "Fennick the Young Elf", "The Thing Under the Stairs",
        "Vyrmathrax the Ancient", "Grub the Ogre", "Master Aldric", "The Snow Queen", "Sir Bramwell",
        "Fairy Godmother",
    ),
    "fr": (
        "Noémie", "Coralie", "Tiphaine", "Maëlys", "Orianne", "Solène", "Augustin", "Arnaud", "Jules",
        "Baptiste", "Lucien", "Marius", "Ninon", "Lilou", "Hélène",
    ),
    "de": (
        "Nele", "Jette", "Annika", "Jule", "Lotta", "Josefine", "Anton", "Mirko", "Mats", "Henrik", "Leon",
        "Mika", "Svea",
    ),
    "es": (
        "Noa", "Lucía-Sol", "Candela", "Celia", "Alba", "Alicia", "Marcos", "Borja", "Iker", "Nuno", "Izan",
        "Guillermo", "Rebeca", "Regina", "Danae", "Azucena", "Jimena", "Ximena", "Lalo", "Aldo", "Yael",
        "Ulises", "Leonel", "Nico", "Nerea",
    ),
    "pt": (
        "Manuela-Lu", "Isadora", "Débora", "Rafaela", "Clarice", "Flávia", "Davi", "Igor", "Kauã", "Vitor",
        "Otávio", "Marcelo",
    ),
    "ar": (
        "Asma", "Zainab", "Tala", "Ammar", "Bilal", "Suhaib",
    ),
    "nl": (
        "Ingrid", "Eva", "Annemiek", "Thijs", "Rutger", "Maarten",
    ),
    "fi": (
        "Emmi", "Aino", "Sami", "Petri", "Juha",
    ),
    "hi": (
        "Neha", "Priya", "Shreya", "Siddharth", "Aditya", "Rahul",
    ),
    "it": (
        "Giulia", "Martina", "Francesca", "Luca", "Matteo", "Corrado",
    ),
    "ja": (
        "Yui", "Rina", "Haruka", "Kenji", "Takumi", "Haruto",
    ),
    "ko": (
        "Yerin", "Mijin", "Hyesun", "Hyunwoo", "Jinwoo", "Kyungmin",
    ),
    "no": (
        "Hanne", "Marte", "Eirik", "Morten", "Kjetil",
    ),
    "pl": (
        "Karolina", "Marta", "Natalia", "Paweł", "Łukasz", "Michał",
    ),
    "sv": (
        "Mattias", "Gustav", "Fredrik", "Lovisa", "Maja", "Saga",
    ),
}

_PRESETS_ALL: tuple[str, ...] = tuple(name for names in _VOICES.values() for name in names)


def _pick_voice(requested: str, code: str) -> tuple[str, bool]:
    """Voice for a book of language *code*: *requested* when it speaks that language, else its first voice."""
    canonical = next((n for n in _VOICES[code] if n.lower() == (requested or "").strip().lower()), "")
    return (canonical, True) if canonical else (_VOICES[code][0], False)


def _hf_token() -> str:
    """The Hugging Face token from the environment or a saved login, or ""."""
    for variable in _TOKEN_VARIABLES:
        if os.environ.get(variable, "").strip():
            return os.environ[variable].strip()
    try:
        from huggingface_hub import get_token  # type: ignore

        return get_token() or ""
    except Exception as exc:   # huggingface_hub is optional in this environment
        logger.debug("No saved Hugging Face login: %s", exc)
        return ""


class _PhononBase(BaseTTSProvider):
    """Shared loading and synthesis; the subclasses differ in models, licence and gating."""

    _GATED: bool = False

    def __init__(
        self,
        config: "AudiobookConfig",
        device: str | None = None,
        dtype_override: str | None = None,
    ) -> None:
        super().__init__(config)
        self._device = device or getattr(config, "device", None) or "cpu"
        self._models: dict[str, Any] = {}
        self._lock = threading.RLock()

    @property
    def device(self) -> str:
        return self._device

    @property
    def is_ready(self) -> bool:
        return bool(self._models)

    def _book_code(self) -> str:
        language = str(getattr(self.config, "language", "") or "English").strip().lower()
        code = _LANGUAGES.get(language)
        if code is None or code not in self._supported_codes():
            raise RuntimeError(
                f"{self.get_name()} does not speak {language.title()}. It speaks: "
                f"{', '.join(n.title() for n, c in _LANGUAGES.items() if c in self._supported_codes())}."
            )
        return code

    def _supported_codes(self) -> frozenset[str]:
        raise NotImplementedError

    def _repo_for(self, code: str) -> str:
        raise NotImplementedError

    def _missing_token_message(self, repo: str) -> str:
        return (
            f"{self.get_name()} is gated and its weights are CC BY-NC 4.0 (non-commercial use only). Accept the terms "
            f"at https://huggingface.co/{repo} (approval is automatic), then set HF_TOKEN or run: hf auth login."
        )

    def _ensure_initialised(self) -> None:
        code = self._book_code()
        repo = self._repo_for(code)
        with self._lock:
            if repo in self._models:
                return
            try:
                import ptts  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    f"Phonon is not installed ({exc}). Run: python -m audiobook_factory.engine_envs install "
                    f"{self.info().name}"
                ) from exc
            if self._GATED and not _hf_token():
                raise RuntimeError(self._missing_token_message(repo))
            try:
                ptts.set_num_threads(max(1, min(_MAX_THREADS, os.cpu_count() or 1)))   # global; before loading
            except Exception as exc:
                logger.debug("[Phonon] Could not set the thread count: %s", exc)
            device = str(self.option("device", "cpu"))
            logger.info("[Phonon] Loading %s (%s) on %s...", repo, code, device)
            try:
                model = ptts.TTS(_hf_uri(repo), lang=code, device=None if device == "auto" else device,
                                voice_catalog=_VOICES_CATALOG)
            except Exception as exc:
                text = str(exc)
                if self._GATED and any(m in text.lower() for m in ("401", "403", "gated", "unauthorized", "forbidden")):
                    raise RuntimeError(self._missing_token_message(repo) + f" ({text})") from exc
                raise RuntimeError(f"{self.get_name()} could not load {repo}: {text}") from exc
            self._models[repo] = model
            logger.info("[Phonon] Ready (%s).", repo)

    def cleanup(self) -> None:
        with self._lock:
            self._models = {}
        import gc
        gc.collect()

    def synthesize(
        self,
        text: str,
        voice_ref: str | bytes,
        out_path: str | None = None,
        *,
        return_bytes: bool = False,
    ) -> tuple[str | bytes, float]:
        code = self._book_code()
        requested = str(getattr(self.config, "tts_timbre", "") or "")
        voice, matched = _pick_voice(requested, code)
        if requested.strip() and not matched:   # a voice of another engine or language; none chosen: the default, silently
            self._warn_once(f"voice:{requested}", "[Phonon] '%s' is not a voice of this book's language; using '%s'.",
                            requested, voice)
        seed = getattr(self.config, "seed", -1)
        with self._lock:
            self._ensure_initialised()
            model = self._models[self._repo_for(code)]
            waveform = model.synth(text, voice=voice, seed=int(seed) if seed is not None and int(seed) >= 0 else None)
            rate = int(getattr(model, "sample_rate", 0) or _SAMPLE_RATE)
        return self.finish(waveform, rate, out_path=out_path, return_bytes=return_bytes or not out_path)


_DEVICE_OPTION = ProviderOption(
    key="device", label="Device", kind="choice", default="cpu", choices=("cpu", "auto"),
    help="cpu is what Phonon is built for; auto lets the runtime use a GPU if this build has one.",
)


class PhononProvider(_PhononBase):
    """Phonon 31m (English, Apache-2.0)."""

    INFO = ProviderInfo(
        name="phonon",
        display_name="Phonon 31m (English)",
        description="Built-in voices, no cloning. Tiny (31M) and fast on the CPU; English only, 37 English voices. "
                    "Weights and voices Apache-2.0.",
        license="Apache-2.0 (weights and voices; code MIT OR Apache-2.0)",
        commercial_use=True,
        homepage="https://huggingface.co/gradium/phonon-31m-en",
        default_model=_REPO_31M,
        models=(_REPO_31M,),
        native_sample_rate=_SAMPLE_RATE,
        min_vram_gb=0.0,
        languages=("English",),
        supports_voice_clone=False,
        transcript="unused",
        supports_batch=False,
        supports_seed=True,
        supports_voice_preset=False,
        preset_voices=_VOICES["en"],
        options=(_DEVICE_OPTION,),
        pip_requirements=("ptts==0.8.4",),
        install_notes=(
            "python -m audiobook_factory.engine_envs install phonon. Pure Rust wheel, no PyTorch; runs on the CPU. "
            "The model (65 MB) and each voice download from Hugging Face on first use; no login needed."
        ),
    )

    def _supported_codes(self) -> frozenset[str]:
        return frozenset({"en"})

    def _repo_for(self, code: str) -> str:
        return _REPO_31M


class Phonon40Provider(_PhononBase):
    """Phonon 40m (15 languages, CC BY-NC 4.0, gated)."""

    _GATED = True

    INFO = ProviderInfo(
        name="phonon40",
        display_name="Phonon 40m",
        description="Built-in voices, no cloning. Non-commercial use only: the weights are CC BY-NC 4.0. 40M "
                    "model, CPU, one model per language (English, French, German, Spanish, Portuguese, Arabic, "
                    "Dutch, Finnish, Hindi, Italian, Japanese, Korean, Norwegian, Polish, Swedish) and a "
                    "multilingual one (the first five); 160 voices (Apache-2.0). Gated: accept the terms on the "
                    "model page and set HF_TOKEN.",
        license="CC BY-NC 4.0 (weights; code MIT OR Apache-2.0, voices Apache-2.0)",
        commercial_use=False,
        homepage="https://huggingface.co/gradium/phonon-40m-multilingual",
        default_model=_REPO_40M_PREFIX + "en",
        models=(_REPO_40M_PREFIX + "en", _REPO_40M_MULTI,
                *(_REPO_40M_PREFIX + code for code in _LANGUAGES.values() if code != "en")),
        native_sample_rate=_SAMPLE_RATE,
        min_vram_gb=0.0,
        languages=tuple(name.title() for name in _LANGUAGES),
        supports_voice_clone=False,
        transcript="unused",
        supports_batch=False,
        supports_seed=True,
        supports_voice_preset=False,
        preset_voices=_PRESETS_ALL,
        options=(_DEVICE_OPTION,),
        pip_requirements=("ptts==0.8.4",),
        install_notes=(
            "python -m audiobook_factory.engine_envs install phonon40. The 40m models are gated (CC BY-NC 4.0, "
            "non-commercial use only): accept the terms at https://huggingface.co/gradium/phonon-40m-<language> "
            "(approval is automatic) and set HF_TOKEN or run hf auth login. The model for the book's language "
            "is chosen automatically (the multilingual model only when you pick it and the language is one of "
            "en, fr, de, es, pt)."
        ),
    )

    def _supported_codes(self) -> frozenset[str]:
        return frozenset(_LANGUAGES.values())

    def _repo_for(self, code: str) -> str:
        requested = self.resolve_model_id()
        if requested == _REPO_40M_MULTI and code in _MULTILINGUAL:
            return requested
        return _REPO_40M_PREFIX + code
