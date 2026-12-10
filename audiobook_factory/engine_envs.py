"""
audiobook_factory/engine_envs.py
================================
One environment per TTS engine, all installed side by side.

The engines pin different ``transformers`` versions (Ming 4.46, IndexTTS 4.52,
Qwen 4.57, MOSS 5.0, OmniVoice and Higgs 5.3+), and one Python process can
load only one. So each engine that needs other versions gets its own
environment under ``ENVS_DIR/<engine>``: a venv whose own packages come first
and which falls back to the main environment's packages (torch, numpy, the
app's own dependencies) through a ``.pth`` file. Only what the engine pins
differently is installed into it, about 0.1-1 GB per engine.

The app runs such an engine in a worker process with that environment's
Python (``engine_worker.py``, ``tts_providers/remote_provider.py``).
Qwen3-TTS and Breeze run in the main environment, as before.

Usage::

    python -m audiobook_factory.engine_envs list
    python -m audiobook_factory.engine_envs install moss higgs
    python -m audiobook_factory.engine_envs remove moss
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import os
import shutil
import site
import subprocess
import sys
import tarfile
import time
import urllib.request
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

__all__ = ["ENVS_DIR", "SETUPS", "EngineSetup", "BinarySetup", "env_python", "engine_env_vars", "is_installed",
           "runs_in_own_env", "install", "remove", "install_command"]

_ROOT: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENVS_DIR: str = os.environ.get("ABM_ENGINE_ENVS") or os.path.join(
    os.path.expanduser("~"), ".cache", "audiobookmaker", "engines")
_MANIFEST: str = "abm-engine.json"
_BASE_PTH: str = "_abm_base_packages.pth"


@dataclass(frozen=True)
class BinarySetup:
    """A prebuilt program an engine runs as a subprocess (no Python package).

    Attributes
    ----------
    archives : dict[str, tuple[str, str]]
        ``{"cuda": (URL, SHA-256), "cpu": (URL, SHA-256)}``: the ``.tar.gz``
        release archives. The CUDA one is used when ``nvidia-smi`` exists.
    executable : str
        File name of the program inside the archive.
    env_var : str
        Environment variable that will hold the program's path.
    pull : tuple[str, ...]
        Arguments of a command run once to download the models ("" = none).
    model_dir_var : str
        Environment variable the program reads its model folder from; set to
        a folder next to the program ("" = none).
    """

    archives: dict
    executable: str
    env_var: str
    pull: tuple[str, ...] = ()
    model_dir_var: str = ""


@dataclass(frozen=True)
class EngineSetup:
    """How one engine is installed.

    Attributes
    ----------
    requirements : str
        Requirements file relative to the repository root, or "".
    extra_pip : tuple[tuple[str, ...], ...]
        Further ``pip install`` argument lists, run in order.
    clone : tuple[str, str, str] | None
        ``(git URL, commit, environment variable)`` for engines that run from
        a clone of their repository.
    own_env : bool
        False for engines that run in the main environment.
    env : dict[str, str]
        Environment variables the engine needs.
    python : str
        A Python version (e.g. "3.12") for an engine the main Python cannot
        run. Its environment is built with uv and shares no packages with the
        main one. "" = a venv of the main Python with the ``.pth`` fallback.
    binary : BinarySetup | None
        A prebuilt program to download, check and unpack (an engine that
        runs a command-line tool).
    """

    requirements: str = ""
    extra_pip: tuple[tuple[str, ...], ...] = ()
    clone: tuple[str, str, str] | None = None
    own_env: bool = True
    env: dict = field(default_factory=dict)
    python: str = ""
    binary: BinarySetup | None = None


SETUPS: dict[str, EngineSetup] = {
    "qwen": EngineSetup(own_env=False),
    "breeze": EngineSetup(own_env=False, clone=(
        "https://github.com/breezeblue-ai/breeze-tts.git", "6eba901", "ABM_BREEZE_REPO")),
    "indextts": EngineSetup(
        requirements="requirements/tts-indextts.txt",
        extra_pip=(("--no-deps", "--ignore-requires-python", "descript-audiotools",
                    "indextts @ git+https://github.com/index-tts/index-tts.git@d9e41aac89fd00b3d71497fddb287b7f24613712"),),
        env={"USE_MODELSCOPE": "false"}),
    "moss": EngineSetup(requirements="requirements/tts-moss.txt"),
    "omnivoice": EngineSetup(requirements="requirements/tts-omnivoice.txt"),
    "fish": EngineSetup(
        requirements="requirements/tts-fish.txt",
        extra_pip=(("--no-deps", "descript-audiotools", "descript-audio-codec",
                    "fish-speech @ git+https://github.com/fishaudio/fish-speech.git@214da3cd841bda85da2496b96cd3c4d7edb1337e"),)),
    "higgs": EngineSetup(requirements="requirements/tts-higgs.txt"),
    "ming": EngineSetup(requirements="requirements/tts-ming.txt", clone=(
        "https://github.com/inclusionAI/Ming-3.0-tts.git", "028c1ea", "ABM_MING_REPO")),
    "f5tts": EngineSetup(extra_pip=(("f5-tts",),)),
    # Python 3.10-3.12 and torch 2.8 (CUDA 12.8) only: Kaggle's Python is 3.13.
    "maya": EngineSetup(requirements="requirements/tts-maya.txt", python="3.12"),
    # chatterbox-tts 0.1.7 pins torch 2.6.0 and transformers 5.2.0: an environment of its own.
    "chatterbox": EngineSetup(requirements="requirements/tts-chatterbox.txt", python="3.12"),
    # voxcpm 2.0.3 needs Python <3.13.
    "voxcpm": EngineSetup(requirements="requirements/tts-voxcpm.txt", python="3.12"),
    # Python < 3.13 and torch 2.8 (CUDA 12.8).
    "dots": EngineSetup(requirements="requirements/tts-dots.txt", python="3.12"),
    # Python 3.10-3.14, torch>=2.5: a venv of the main Python with the .pth fallback is enough.
    "pocket": EngineSetup(requirements="requirements/tts-pocket.txt"),
    # kittenml needs misaki>=0.9.4, which runs on Python <3.13 only (Kaggle's is 3.13).
    "kitten": EngineSetup(requirements="requirements/tts-kitten.txt", python="3.12"),
    # Silero: torch.package models, needs only omegaconf; a venv of the main Python is enough.
    "silero": EngineSetup(requirements="requirements/tts-silero.txt"),
    # Voxtral: a CrispASR binary and a GGUF, downloaded (sha256-checked) by the provider on first use.
    "voxtral": EngineSetup(own_env=False),
    # kokoro 0.9.4 and misaki 0.9.4 need Python <3.13.
    # ptts 0.8.4: Rust wheel (abi3, Python >=3.9) that needs only numpy; Phonon runs on the CPU.
    "phonon": EngineSetup(requirements="requirements/tts-phonon.txt"),
    "phonon40": EngineSetup(requirements="requirements/tts-phonon.txt"),
    # NVIDIA NeMo-Speech.cpp v0.3.1 prebuilt CLI (Linux x86_64; the CUDA archive supports Turing/sm75) and
    # the MagpieTTS GGUF it pulls itself. SHA-256 = the release's *.tar.gz.sha256 files.
    "magpie": EngineSetup(own_env=False, binary=BinarySetup(
        archives={
            "cuda": ("https://github.com/NVIDIA/NeMo-Speech.cpp/releases/download/v0.3.1/"
                     "nemo-speech-0.3.1-linux-x86_64-cuda.tar.gz",
                     "b9e5e436bb0e1b1958f1a1ddaacf99f68631f0dde7cfb11ecba33464b4f6396a"),
            "cpu": ("https://github.com/NVIDIA/NeMo-Speech.cpp/releases/download/v0.3.1/"
                    "nemo-speech-0.3.1-linux-x86_64-cpu.tar.gz",
                    "3613e32436ed8a760b6faafdb70121c53fe2a39341df33182fd946685d712e68"),
        },
        executable="nemo-speech", env_var="ABM_NEMO_SPEECH_BIN", pull=("pull", "magpie"),
        model_dir_var="NEMO_SPEECH_MODEL_DIR")),
    "kokoro": EngineSetup(requirements="requirements/tts-kokoro.txt", python="3.12"),
}


def _engine_dir(engine: str) -> str:
    return os.path.join(ENVS_DIR, engine)


def _manifest(engine: str) -> dict:
    try:
        with open(os.path.join(_engine_dir(engine), _MANIFEST), encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def is_installed(engine: str) -> bool:
    """True once ``install(engine)`` has finished successfully."""
    return bool(_manifest(engine).get("installed"))


def runs_in_own_env(engine: str) -> bool:
    """True when *engine* is installed in an environment of its own."""
    return bool(_manifest(engine).get("python"))


def env_python(engine: str) -> str | None:
    """The interpreter of *engine*'s own environment, or None."""
    python = _manifest(engine).get("python")
    return python if python and os.path.exists(python) else None


def engine_env_vars(engine: str) -> dict[str, str]:
    """Environment variables *engine* needs (clone locations and the like)."""
    return dict(_manifest(engine).get("env") or {})


def install_command(engine: str) -> str:
    """The command that installs *engine* side by side with the others."""
    return f"python -m audiobook_factory.engine_envs install {engine}"


def _base_package_dirs() -> list[str]:
    """Package folders of the main environment, for the engine envs to fall back on."""
    dirs: list[str] = []
    extra = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    candidates = list(sys.path) + extra + [site.getusersitepackages()]
    for path in candidates:
        if not path or not os.path.isdir(path) or os.path.abspath(path) == _ROOT:
            continue
        if path.endswith(("site-packages", "dist-packages")) or path in extra:
            if path not in dirs:
                dirs.append(path)
    return dirs


def _venv_python(venv: str) -> str:
    return os.path.join(venv, "Scripts", "python.exe") if os.name == "nt" else os.path.join(venv, "bin", "python")


def _run(command: list[str], log: callable, env: dict | None = None) -> None:
    log("$ " + " ".join(command))
    result = subprocess.run(command, cwd=_ROOT, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for line in (result.stdout or "").splitlines()[-40:]:
        log("  " + line)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(command)}")


def _isolated_env(venv: str, python: str, version: str, log: callable) -> list[str]:
    """Creates a uv environment on Python *version*; returns its install command."""
    if importlib.util.find_spec("uv") is None:
        _run([sys.executable, "-m", "pip", "install", "-q", "uv"], log)
    if not os.path.exists(python):
        # uv downloads that Python when the machine has none.
        _run([sys.executable, "-m", "uv", "venv", "--python", version, venv], log)
    # unsafe-best-match: torch from the CUDA index next to everything else from PyPI.
    return [sys.executable, "-m", "uv", "pip", "install", "--python", python, "--index-strategy", "unsafe-best-match"]


def _find_executable(folder: str, name: str) -> str | None:
    """Path of the file called *name* anywhere under *folder*, or None."""
    for root, _, files in os.walk(folder):
        if name in files:
            return os.path.join(root, name)
    return None


_DOWNLOAD_TIMEOUT_S: float = 60.0


def _download(url: str, destination: str, log: callable) -> None:
    """Downloads *url* (HTTPS only) to *destination*; a stalled connection times out."""
    if not url.startswith("https://"):
        raise RuntimeError(f"Refusing a non-HTTPS download: {url}")
    log(f"$ download {url}")
    with urllib.request.urlopen(url, timeout=_DOWNLOAD_TIMEOUT_S) as reply, open(destination, "wb") as out:
        shutil.copyfileobj(reply, out, 1 << 20)


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_extract_tar(archive: str, folder: str) -> None:
    """Unpacks a tarball into *folder*, refusing anything that could land outside it.

    Refused: absolute paths, ``..``, devices, links pointing out of the folder and any entry
    written through a link (``l1 -> .`` then ``l1/l2 -> ..`` escapes a per-entry check).
    Python's ``data`` filter checks again where it exists.
    """
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        links = {m.name.replace("\\", "/").rstrip("/") for m in members if m.issym() or m.islnk()}
        for member in members:
            name = member.name.replace("\\", "/")
            parts = name.split("/")
            through_link = any("/".join(parts[:i]) in links for i in range(1, len(parts)))
            bad_link = False
            if member.issym() or member.islnk():
                linkname = member.linkname.replace("\\", "/")
                base = os.path.dirname(name) if member.issym() else ""
                bad_link = linkname.startswith("/") or os.path.normpath(
                    os.path.join(base, linkname)).split(os.sep)[0] == ".."
            if name.startswith("/") or ".." in parts or member.isdev() or through_link or bad_link:
                raise RuntimeError(f"Unsafe path in the archive: {member.name}")
        tar.extractall(folder, members=members, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))


def _install_binary(spec: BinarySetup, folder: str, log: callable) -> dict[str, str]:
    """Downloads and checks the program, runs its model pull; returns the variables it needs."""
    flavour = "cuda" if shutil.which("nvidia-smi") else "cpu"
    url, digest = spec.archives[flavour]
    target = os.path.join(folder, "bin", f"{flavour}-{digest[:8]}")
    executable = _find_executable(target, spec.executable)
    if executable is None:
        os.makedirs(target, exist_ok=True)
        archive = os.path.join(folder, os.path.basename(url))
        _download(url, archive, log)
        try:
            if _sha256(archive) != digest:
                raise RuntimeError(f"Checksum mismatch for {url}: expected SHA-256 {digest}")
            safe_extract_tar(archive, target)
        finally:
            if os.path.exists(archive):
                os.remove(archive)
        executable = _find_executable(target, spec.executable)
        if executable is None:
            raise RuntimeError(f"{spec.executable} not found in {url}")
        os.chmod(executable, 0o755)
    variables = {spec.env_var: executable}
    if spec.model_dir_var:
        variables[spec.model_dir_var] = os.path.join(folder, "models")
        os.makedirs(variables[spec.model_dir_var], exist_ok=True)
    if spec.pull:
        _run([executable, *spec.pull], log, dict(os.environ, **variables))
    return variables


def install(engine: str, log: callable = print) -> dict:
    """Installs *engine* into its own environment (or clones what it needs).

    Safe to run again: an existing environment is reused and its packages
    updated. Returns the manifest written for the engine.

    Raises:
        ValueError: If *engine* is unknown.
        RuntimeError: If a step fails; nothing is marked installed then.
    """
    if engine not in SETUPS:
        raise ValueError(f"Unknown engine {engine!r}. Known: {', '.join(SETUPS)}")
    setup = SETUPS[engine]
    folder = _engine_dir(engine)
    os.makedirs(folder, exist_ok=True)
    manifest: dict = {"engine": engine, "python": None, "env": dict(setup.env)}

    if setup.clone:
        url, commit, variable = setup.clone
        clone = os.path.join(folder, "upstream")
        if not os.path.isdir(os.path.join(clone, ".git")):
            _run(["git", "clone", "-q", url, clone], log)
        _run(["git", "-C", clone, "checkout", "-q", commit], log)
        manifest["env"][variable] = clone

    if setup.binary:
        manifest["env"].update(_install_binary(setup.binary, folder, log))

    if setup.own_env:
        venv = os.path.join(folder, "venv")
        python = _venv_python(venv)
        if setup.python:
            pip = _isolated_env(venv, python, setup.python, log)
        else:
            pip = [python, "-m", "pip", "install", "-q"]
            if not os.path.exists(python):
                # --without-pip: ensurepip fails on Kaggle; pip comes from the base packages.
                _run([sys.executable, "-m", "venv", "--without-pip", venv], log)
            purelib = subprocess.run([python, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                                     capture_output=True, text=True, check=True).stdout.strip()
            os.makedirs(purelib, exist_ok=True)
            with open(os.path.join(purelib, _BASE_PTH), "w", encoding="utf-8") as fh:
                fh.write("\n".join(_base_package_dirs()) + "\n")
        env = dict(os.environ, **manifest["env"])
        env.pop("PYTHONPATH", None)   # the venv's own packages must come first
        if setup.requirements:
            _run(pip + ["-r", setup.requirements], log, env)
        for args in setup.extra_pip:
            _run(pip + list(args), log, env)
        manifest["python"] = python
        manifest["versions"] = subprocess.run(
            [python, "-c", "import torch, transformers; print(torch.__version__, transformers.__version__)"],
            capture_output=True, text=True, env=env).stdout.strip()
    elif setup.requirements:
        _run([sys.executable, "-m", "pip", "install", "-q", "-r", setup.requirements], log)

    manifest["installed"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(os.path.join(folder, _MANIFEST), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1)
    log(f"✅ {engine} installed" + (f" ({manifest.get('versions')})" if manifest.get("versions") else ""))
    return manifest


def remove(engine: str) -> bool:
    """Deletes *engine*'s environment and clone. Returns False if there was none."""
    folder = _engine_dir(engine)
    if not os.path.isdir(folder):
        return False
    shutil.rmtree(folder)
    return True


def _main(argv: list[str]) -> int:
    if not argv or argv[0] not in ("list", "install", "remove"):
        print(__doc__)
        return 2
    command, engines = argv[0], argv[1:]
    if command == "list":
        for engine in SETUPS:
            manifest = _manifest(engine)
            where = "own environment" if manifest.get("python") else "main environment"
            state = f"installed {manifest['installed']} ({where})" if manifest.get("installed") else "not installed"
            print(f"{engine:10} {state}")
        return 0
    if not engines:
        print(f"Name the engine(s): {', '.join(SETUPS)}")
        return 2
    failed = 0
    for engine in engines:
        try:
            if command == "install":
                install(engine)
            else:
                print(f"{engine}: {'removed' if remove(engine) else 'was not installed'}")
        except Exception as exc:
            failed += 1
            print(f"❌ {engine}: {exc}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
