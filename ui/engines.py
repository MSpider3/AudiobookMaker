"""What each TTS engine offers and how the page shows it."""
from __future__ import annotations

import dataclasses
import html
import importlib
import importlib.metadata
import importlib.util
import logging
import os
import re
from typing import Any


from audiobook_factory.config import coerce_option
from audiobook_factory.pipeline import AudiobookConfig
from ui import shared

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class _VoiceUi:
    """Which voice controls an engine + model combination uses."""

    mode: str             # "clone" | "speaker" | "design" | "any"
    show_clip: bool
    show_speaker: bool
    show_instruct: bool
    show_design: bool
    show_preset: bool
    show_transcript: bool
    clip_required: bool


_NO_VOICE_UI = _VoiceUi("any", True, False, False, False, False, True, False)


def _provider_keys() -> list[str]:
    """Registry keys of the engines whose module imports, in display order."""
    from audiobook_factory.tts_providers import registry

    keys = []
    for name in registry.provider_names(include_hidden=shared._env_flag(shared._SHOW_MOCK_ENV)):
        if _provider_info(name) is not None:
            keys.append(name)
    return keys


def _canonical_provider(name: Any) -> str:
    """Registry key for a provider name or alias (the input when unknown)."""
    from audiobook_factory.tts_providers import registry

    text = str(name or "").strip()
    try:
        return registry.canonical_name(text)
    except ValueError:
        return text.lower()


def _provider_info(name: Any) -> Any:
    """``ProviderInfo`` of an engine, or None when it is unknown / broken."""
    from audiobook_factory.tts_providers import registry

    try:
        return registry.provider_info(_canonical_provider(name))
    except Exception as exc:
        logger.debug("TTS provider %r is unavailable: %s", name, exc)
        return None


def _provider_class(name: Any) -> Any:
    from audiobook_factory.tts_providers import registry

    try:
        return registry.provider_class(_canonical_provider(name))
    except Exception:
        return None


def _provider_choices() -> list[tuple[str, str]]:
    """Dropdown choices: ``(display name, registry key)``."""
    choices = []
    for key in _provider_keys():
        info = _provider_info(key)
        label = getattr(info, "display_name", "") or key
        if not getattr(info, "commercial_use", True):
            label += " (non-commercial)"
        choices.append((label, key))
    return choices


def _default_provider() -> str:
    keys = _provider_keys()
    preferred = _canonical_provider(AudiobookConfig().tts_provider_name)
    return preferred if preferred in keys or not keys else keys[0]


def _missing_requirements(info: Any) -> list[str]:
    """Pip requirements of an engine that are not satisfied here.

    Uses installed-package metadata only — nothing is imported, so the check
    costs milliseconds even for engines that pull in torch.
    """
    try:
        from packaging.requirements import Requirement
    except Exception:
        Requirement = None  # type: ignore[assignment]

    from audiobook_factory import engine_envs

    if engine_envs.is_installed(str(getattr(info, "name", ""))):
        return []   # installed with engine_envs, possibly in an environment of its own
    missing: list[str] = []
    for spec in getattr(info, "pip_requirements", ()) or ():
        name = re.split(r"[\s\[<>=!~;@]", str(spec).strip(), maxsplit=1)[0]
        if not name:
            continue
        requirement = None
        if Requirement is not None:
            try:
                requirement = Requirement(str(spec))
                if requirement.marker is not None and not requirement.marker.evaluate():
                    continue
            except Exception:
                requirement = None
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            missing.append(name)
            continue
        except Exception:
            continue
        if requirement is not None and requirement.specifier:
            try:
                if not requirement.specifier.contains(installed, prereleases=True):
                    missing.append(f"{name}{requirement.specifier} (installed: {installed})")
            except Exception:
                pass
    return missing


def _install_command(key: str, info: Any) -> str:
    """The command that installs an engine's own dependencies."""
    from audiobook_factory import engine_envs

    if key in engine_envs.SETUPS and key != "qwen":
        return engine_envs.install_command(key)
    requirements_file = os.path.join("requirements", f"tts-{key}.txt")
    if os.path.isfile(os.path.join(shared._ROOT, requirements_file)):
        return f"pip install -r {requirements_file}"
    reqs = getattr(info, "pip_requirements", ()) or ()
    return "pip install " + " ".join(f'"{r}"' for r in reqs) if reqs else ""


def _engine_problem(name: Any) -> str | None:
    """Why an engine cannot run in this environment, or None when it can.

    The engines need different ``transformers`` versions and cannot share
    one environment, so choosing one that is not installed here is normal.
    It is refused with its install command instead of crashing mid-load.
    """
    key = _canonical_provider(name)
    info = _provider_info(key)
    if info is None:
        return f"⚠️ The engine '{name}' is not available. Choose another one in Voice Studio."
    if shared._env_flag(shared._SKIP_ENGINE_CHECK_ENV):
        return None
    missing = _missing_requirements(info)
    if not missing:
        return None
    shown = ", ".join(missing[:6]) + (" …" if len(missing) > 6 else "")
    command = _install_command(key, info)
    message = f"⚠️ {info.display_name} is not installed in this environment (missing: {shown})."
    if command:
        message += f" Install it with `{command}`"
        message += " — in an environment of its own, see the engine notes in Voice Studio." if info.install_notes else "."
    return message + f" (Set {shared._SKIP_ENGINE_CHECK_ENV}=1 to try anyway.)"


def _instruct_hint(info: Any) -> str:
    """What the engine's instruction box accepts: its own description."""
    return str(getattr(info, "description", "") or "")


def _provider_markdown(name: Any) -> str:
    """Description panel of an engine: what it is, licence, VRAM, install."""
    key = _canonical_provider(name)
    info = _provider_info(key)
    if info is None:
        return f"⚠ Engine `{html.escape(str(name))}` is not available in this installation."
    lines = [f"**{info.display_name}** — {info.description}".rstrip(" —")]
    if not info.commercial_use:
        lines.append(
            f"> ⚠ **Non-commercial weights** ({info.license}). "
            "Audiobooks made with this engine may not be sold."
        )
    facts = [f"Licence: {info.license}", f"Needs about {info.min_vram_gb:g} GB VRAM"]
    if info.languages:
        facts.append(f"{len(info.languages)} languages")
    if info.homepage:
        facts.append(f"[Project page]({info.homepage})")
    lines.append(" · ".join(facts))
    missing = _missing_requirements(info)
    command = _install_command(key, info)
    if missing:
        shown = ", ".join(missing[:6]) + (" …" if len(missing) > 6 else "")
        lines.append(f"⚠ **Not installed here** — missing: {shown}")
    if command and (missing or info.install_notes):
        lines.append(f"Install: `{command}`")
    if info.install_notes:
        lines.append(f"<small>{html.escape(info.install_notes)}</small>")
    return "\n\n".join(lines)


def _resolve_model(info: Any, model: Any) -> str:
    """The model id to use: *model* when the engine lists it, else its default."""
    if info is None:
        return str(model or "")
    models = tuple(getattr(info, "models", ()) or ())
    if model and (not models or model in models):
        return str(model)
    return getattr(info, "default_model", "") or (models[0] if models else "")


def _voice_ui(provider: Any, model: Any = None) -> _VoiceUi:
    """Decides which voice controls apply to an engine and checkpoint.

    Engines whose checkpoints are named ``…-CustomVoice`` / ``…-VoiceDesign``
    choose the voice source by checkpoint (clip, built-in speaker or a
    described voice). Every other engine shows whatever its ``ProviderInfo``
    says it supports.
    """
    info = _provider_info(provider)
    if info is None:
        return _NO_VOICE_UI
    model = _resolve_model(info, model)
    cls = _provider_class(provider)
    can_design = cls is not None and callable(getattr(cls, "design_voice", None))
    by_checkpoint = any("CustomVoice" in m or "VoiceDesign" in m for m in info.models)
    has_speakers = bool(info.preset_voices)

    if by_checkpoint:
        if "CustomVoice" in model:
            mode = "speaker"
        elif "VoiceDesign" in model:
            mode = "design"
        else:
            mode = "clone"
        show_clip = info.supports_voice_clone and mode == "clone"
        show_speaker = has_speakers and mode == "speaker"
        # The small CustomVoice checkpoint takes no style instruction.
        show_instruct = info.supports_instruct and (
            mode == "design" or (mode == "speaker" and "0.6B" not in model)
        )
        show_design = can_design and mode == "design"
        clip_required = show_clip
    else:
        mode = "any"
        show_clip = info.supports_voice_clone
        show_speaker = has_speakers
        show_instruct = info.supports_instruct
        show_design = can_design
        # An engine that can invent a voice, or has built-in ones, works
        # without a clip.
        clip_required = show_clip and not can_design and not has_speakers
    return _VoiceUi(
        mode=mode,
        show_clip=show_clip,
        show_speaker=show_speaker,
        show_instruct=show_instruct,
        show_design=show_design,
        show_preset=bool(info.supports_voice_preset),
        show_transcript=show_clip and info.transcript != "unused",
        clip_required=clip_required,
    )


_NO_CLONING_HINT: str = "built-in voices, no cloning"


def _speaker_hint(voice: Any) -> str:
    """Label under the speaker list when the voice cannot be cloned from a clip."""
    return _NO_CLONING_HINT if voice.show_speaker and not voice.show_clip else ""


def _transcript_hint(info: Any) -> str:
    """Says how the engine uses the reference clip's transcript."""
    mode = getattr(info, "transcript", "optional")
    name = getattr(info, "display_name", "This engine")
    if mode == "required":
        return f"Required: {name} needs the exact words spoken in the clip."
    if mode == "unused":
        return f"{name} ignores the transcript."
    return f"Optional: {name} clones more faithfully when it knows the exact words spoken in the clip."


def _pick_language(info: Any, current: Any) -> str:
    """A language the engine supports, keeping *current* when possible."""
    languages = list(getattr(info, "languages", ()) or ())
    current = str(current or "").strip()
    if not languages:
        return current or AudiobookConfig().language
    for candidate in (current, AudiobookConfig().language, "Auto"):
        for language in languages:
            if language.lower() == candidate.lower():
                return language
    return languages[0]


def _pick_speaker(info: Any, current: Any) -> str | None:
    """A built-in speaker of the engine, matching *current* loosely."""
    voices = list(getattr(info, "preset_voices", ()) or ())
    if not voices:
        return None
    current = str(current or "").strip().lower()
    # Older files stored "[English] ryan"; the engine now lists "Ryan". Labels
    # with spaces ("cosette (Non-commercial use only)") must match whole.
    for wanted in (current, current.split()[-1] if current else ""):
        for voice in voices:
            if voice.lower() == wanted:
                return voice
    return voices[0]


def _sampling_values(info: Any, saved: dict[str, Any] | None = None) -> dict[str, Any]:
    """Values for the shared sampling controls.

    The engine's recommended operating point where it publishes one, the
    application defaults otherwise; *saved* (a restored config) wins.
    """
    base = AudiobookConfig()
    recommended = dict(getattr(info, "recommended_settings", {}) or {})
    saved = saved or {}
    values: dict[str, Any] = {}
    for key, cast in (("temperature", float), ("top_p", float), ("top_k", int), ("repetition_penalty", float)):
        raw = saved.get(key, recommended.get(key, getattr(base, key)))
        values[key] = shared._clamp(key, raw, getattr(base, key), cast)
    return values


def _option_spec(option: Any) -> tuple[str, dict[str, Any]]:
    """Maps a ``ProviderOption`` to a component kind and its arguments.

    Returns
    -------
    tuple[str, dict[str, Any]]
        ``(component, kwargs)`` where component is ``"checkbox"``,
        ``"dropdown"``, ``"slider"``, ``"number"``, ``"textbox"`` or
        ``"file"``.
    """
    kwargs: dict[str, Any] = {"label": option.label or option.key, "info": option.help or None}
    kind = option.kind
    if kind == "bool":
        return "checkbox", {**kwargs, "value": bool(option.default)}
    if kind == "choice":
        choices = [str(c) for c in option.choices]
        value = option.default if option.default in choices else (choices[0] if choices else None)
        return "dropdown", {**kwargs, "choices": choices, "value": value}
    if kind in ("float", "int"):
        is_int = kind == "int"
        default = shared._num(option.default, 0, int if is_int else float)
        if option.minimum is not None and option.maximum is not None:
            step = option.step or (1 if is_int else round((option.maximum - option.minimum) / 100.0, 4) or 0.01)
            return "slider", {
                **kwargs, "minimum": option.minimum, "maximum": option.maximum,
                "step": step, "value": min(option.maximum, max(option.minimum, default)),
            }
        number: dict[str, Any] = {**kwargs, "value": default}
        if is_int:
            number["precision"] = 0
        return "number", number
    if kind == "file":
        return "file", {"label": kwargs["label"]}
    return "textbox", {**kwargs, "value": "" if option.default is None else str(option.default)}


def _coerce_option(option: Any, value: Any) -> Any:
    """Casts an option value to its declared kind (None when unusable)."""
    if option.kind == "file" and value is not None:
        value = shared._file_path(value)   # a Gradio upload object becomes its path
    return coerce_option(option, value, strict=False)


def _clean_tts_options(provider: Any, values: Any) -> dict[str, Any]:
    """The ``tts_options`` to send for an engine.

    Keeps only options the engine declares, cast to their kind, and drops
    those left at their default (the provider applies defaults itself).
    """
    info = _provider_info(provider)
    if info is None or not isinstance(values, dict):
        return {}
    cleaned: dict[str, Any] = {}
    for option in info.options:
        if option.key not in values:
            continue
        value = _coerce_option(option, values[option.key])
        if value is None:
            continue
        if option.kind == "file" and not os.path.isfile(value):
            continue   # cleared, or an upload that has since been removed
        default = _coerce_option(option, option.default)
        if value == default or (value == "" and default in (None, "")):
            continue
        cleaned[option.key] = value
    return cleaned


def _provider_options_for(state: Any, provider: Any) -> dict[str, Any]:
    """Raw option values the user set for *provider* in this session."""
    if not isinstance(state, dict):
        return {}
    values = state.get(_canonical_provider(provider))
    return dict(values) if isinstance(values, dict) else {}


def set_provider_option(value: Any, state: Any, provider: Any, key: str) -> dict[str, Any]:
    """Stores one engine option in the per-engine options state."""
    new_state = {k: dict(v) for k, v in state.items() if isinstance(v, dict)} if isinstance(state, dict) else {}
    new_state.setdefault(_canonical_provider(provider), {})[key] = value
    return new_state
