"""The speech engines: whether one is installed, how to install it, and its options."""
from __future__ import annotations

import os
import re
import shlex
from typing import Any, Iterable

from audiobook_factory.config import coerce_option
from headless.console import _CliError, _h, _ok, _warn


def _provider_info(name: str) -> Any:
    """Returns the ProviderInfo of *name* (imports the provider module)."""
    from audiobook_factory.tts_providers.registry import provider_info
    return provider_info(name)


def _canonical_provider(name: Any) -> str:
    """Registry key for *name*, or the cleaned name itself when it is unknown."""
    from audiobook_factory.tts_providers.registry import canonical_name
    try:
        return canonical_name(str(name))
    except ValueError:
        return str(name).lower().strip()


def _requirement_name(spec: str) -> str | None:
    """Distribution name of a pip requirement, or None when it does not apply here.

    Requirements whose environment marker is false on this machine, and
    arguments that are not a named requirement (a bare URL, an option), are
    skipped.
    """
    try:
        from packaging.requirements import InvalidRequirement, Requirement
    except ImportError:
        if ";" in spec:
            return None
        match = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:$|[\[<>=!~@])", spec)
        return match.group(1) if match else None
    try:
        requirement = Requirement(spec)
    except InvalidRequirement:
        return None
    if requirement.marker is not None and not requirement.marker.evaluate():
        return None
    return requirement.name


def _missing_requirements(requirements: Iterable[str]) -> list[str]:
    """Returns the pip requirements whose distribution is not installed.

    Only presence is checked, not versions: a version mismatch is the
    engine's to report when it loads.
    """
    from importlib import metadata

    missing: list[str] = []
    for spec in requirements:
        name = _requirement_name(spec)
        if not name:
            continue
        try:
            metadata.distribution(name)
        except metadata.PackageNotFoundError:
            missing.append(spec)
        except Exception:
            continue
    return missing


def _engine_missing(info: Any) -> list[str]:
    """Missing packages of an engine; none once installed with engine_envs."""
    from audiobook_factory import engine_envs

    if engine_envs.is_installed(str(getattr(info, "name", ""))):
        return []
    return _missing_requirements(getattr(info, "pip_requirements", ()) or ())


def _install_command(info: Any) -> str:
    """The command that installs a provider's own dependencies."""
    from audiobook_factory import engine_envs

    name = str(getattr(info, "name", ""))
    if name in engine_envs.SETUPS and name != "qwen":
        return engine_envs.install_command(name)
    requirements = list(getattr(info, "pip_requirements", ()) or ())
    if not requirements:
        return ""
    return "pip install " + " ".join(shlex.quote(r) for r in requirements)


def _install_help(provider: str, info: Any) -> str:
    """Install command and notes for an engine, as indented text."""
    lines: list[str] = []
    command = _install_command(info)
    if command:
        lines.append(f"   Install it with:\n     {command}")
    notes = (getattr(info, "install_notes", "") or "").strip()
    if notes:
        lines.append("   Notes:")
        lines.extend(f"     {line}" for line in notes.splitlines())
    if not lines:
        lines.append(f"   See `python cli.py --list-providers` for engine '{provider}'.")
    return "\n".join(lines)


def _check_provider_installed(provider: str) -> None:
    """Fails with the engine's install command when it cannot run here.

    Raises
    ------
    _CliError
        The provider module cannot be imported, or one of the packages it
        declares in ``ProviderInfo.pip_requirements`` is not installed.
    """
    try:
        info = _provider_info(provider)
    except Exception as exc:
        raise _CliError(
            f"TTS engine '{provider}' is not available in this installation: {exc}\n"
            "   Run `python cli.py --list-providers` to see the engines that are."
        ) from exc
    if os.environ.get("ABM_SKIP_INSTALL_CHECK") == "1":
        return
    missing = _engine_missing(info)
    if missing:
        raise _CliError(
            f"TTS engine '{info.display_name}' ({provider}) is not installed — "
            f"missing: {', '.join(missing)}\n"
            f"{_install_help(provider, info)}\n"
            "   (Set ABM_SKIP_INSTALL_CHECK=1 to run anyway.)"
        )


def _has_import_error(exc: BaseException | None) -> bool:
    """True when *exc* or anything in its cause chain is an ImportError."""
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, ImportError):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def _print_providers() -> None:
    """Prints every registered TTS engine (the ``--list-providers`` output)."""
    from audiobook_factory.tts_providers.registry import provider_names

    names = provider_names()
    print(_h(f"TTS engines ({len(names)}):"))
    for name in names:
        print()
        try:
            info = _provider_info(name)
        except Exception as exc:
            print(f"{_h(name)} — {_warn('unavailable')}: {exc}")
            continue
        commercial = "commercial use allowed" if info.commercial_use else "NON-COMMERCIAL use only"
        missing = _engine_missing(info)
        installed = _ok("installed") if not missing else _warn("not installed (missing: " + ", ".join(missing) + ")")
        extra_models = max(0, len(info.models) - 1)
        languages = str(len(info.languages)) if info.languages else "not restricted"
        print(f"{_h(name)} — {info.display_name}")
        print(f"    Licence:       {info.license} ({commercial})")
        print(f"    Default model: {info.default_model or '(none)'}"
              + (f"  (+{extra_models} more)" if extra_models else ""))
        print(f"    Min VRAM:      {info.min_vram_gb:g} GB")
        print(f"    Languages:     {languages}")
        print(f"    Status:        {installed}")
        print(f"    Install:       {_install_command(info) or '(no extra packages)'}")
        if info.options:
            print("    Options (--tts-option KEY=VALUE):")
            for option in info.options:
                kind = option.kind
                if option.kind == "choice" and option.choices:
                    kind = "choice: " + "|".join(str(c) for c in option.choices)
                elif option.minimum is not None and option.maximum is not None:
                    kind = f"{option.kind} {option.minimum:g}..{option.maximum:g}"
                print(f"      {option.key}={option.default!r}  [{kind}]  {option.label}")
        else:
            print("    Options:       (none)")
    print()


def _coerce_option(option: Any, raw: str) -> Any:
    """Converts a ``--tts-option`` value to the type the provider declared."""
    try:
        return coerce_option(option, raw, strict=True)
    except ValueError as exc:
        raise _CliError(f"--tts-option {option.key}: {exc}") from None


def _parse_tts_options(provider: str, pairs: list[str]) -> dict[str, Any]:
    """Turns ``KEY=VALUE`` strings into typed entries for ``config.tts_options``.

    Raises
    ------
    _CliError
        For a malformed pair, a key the provider does not declare (the
        message lists the valid ones) or a value of the wrong type.
    """
    try:
        info = _provider_info(provider)
    except Exception as exc:
        raise _CliError(
            f"--tts-option needs the option list of engine '{provider}', which is not available: {exc}"
        ) from exc
    declared = {option.key: option for option in info.options}
    parsed: dict[str, Any] = {}
    for pair in pairs:
        key, sep, raw = str(pair).partition("=")
        key = key.strip()
        if not sep or not key:
            raise _CliError(f"--tts-option expects KEY=VALUE, got {pair!r}.")
        option = declared.get(key)
        if option is None:
            valid = ", ".join(sorted(declared)) or "(this engine has no options)"
            raise _CliError(
                f"Unknown --tts-option '{key}' for engine '{provider}'. Valid options: {valid}"
            )
        value = _coerce_option(option, raw)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            low, high = option.minimum, option.maximum
            if (low is not None and value < low) or (high is not None and value > high):
                bounds = f"{'' if low is None else format(low, 'g')}..{'' if high is None else format(high, 'g')}"
                print(_warn(f"  ⚠️  --tts-option {key}={value} is outside the usual range {bounds}."))
        parsed[key] = value
    return parsed
