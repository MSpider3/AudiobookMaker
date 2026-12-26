"""``--director-model``: run the local AI director before speaking, and keep its script.

The script stays in the output folder for review. A chapter is directed again only
when its text, the model or the director settings change, and a row a person edited
or locked is carried into the new result.
"""
from __future__ import annotations

import importlib.util
import json
import signal
import subprocess
import sys
import tempfile
from hashlib import sha256
from pathlib import Path

from audiobook_factory.config import AudiobookConfig
from audiobook_factory.narration_book import book_rows, read_book_script
from audiobook_factory.narration_delivery import direction_option, mode_tts_options
from audiobook_factory.narration_director import _atomic_write
from audiobook_factory.text_extractor import ExtractedChapter
from headless.console import _CliError, _info, _ok, _warn

_SCRIPT: str = "director_script.jsonl"
_STATE: str = "director_script.state.json"
_ROOT: str = str(Path(__file__).resolve().parent.parent)


def _hash(value: object) -> str:
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8", "replace")).hexdigest()


def _model_id(path: Path) -> str:
    """Name and size of the model file, after checking it looks like a model."""
    try:
        with path.open("rb") as handle:
            magic = handle.read(4)
    except OSError as exc:
        raise _CliError(f"--director-model: cannot read '{path}': {exc.strerror}") from exc
    if magic != b"GGUF":
        raise _CliError(f"--director-model: '{path}' is not a GGUF model file (broken or unfinished download?)")
    return f"{path.name}:{path.stat().st_size}"


def _load(folder: Path) -> tuple[list[dict], dict]:
    """The saved script and what the director recorded about it."""
    script = folder / _SCRIPT
    try:
        rows = read_book_script(script) if script.exists() else []
        if any(type(row.get("chapter")) is not int or not isinstance(row.get("id"), str) for row in rows):
            raise ValueError("every row needs its chapter and id")
    except (OSError, ValueError) as exc:
        raise _CliError(f"--director-model: fix or move away '{script}': {exc}") from exc
    try:
        state = json.loads((folder / _STATE).read_text(encoding="utf-8"))
        state = {"chapters": dict(state["chapters"]), "rows": dict(state["rows"]),
                 "handed": list(state["handed"])}
    except (OSError, ValueError, TypeError, KeyError):
        state = {"chapters": {}, "rows": {}, "handed": []}  # unknown: every saved row counts as edited
    return rows, state


def _write(folder: Path, rows: list[dict], state: dict) -> None:
    with _atomic_write(folder / _SCRIPT) as stream:
        stream.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    with _atomic_write(folder / _STATE) as stream:
        json.dump(state, stream)


def _run_director(rows: list[dict], output: Path, model: Path, genre: str, takes: bool) -> list[dict]:
    """Direct *rows* in a separate process, so the model's memory is free before speaking."""
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "rows.jsonl"
        source.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        command = [sys.executable, "-m", "audiobook_factory.narration_director", str(source), str(output),
                   "--model", str(model), "--extra-notes", "--require-answers", f"--genre={genre}"]
        # A plain SIGTERM would leave the director running; an exception makes run() stop it.
        previous = signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        try:
            code = subprocess.run(command + ([] if takes else ["--no-takes"]), cwd=_ROOT).returncode
        finally:
            signal.signal(signal.SIGTERM, previous)
    if code:
        raise _CliError(
            f"The director stopped (exit status {code}; see the lines above). Nothing was spoken. "
            "Run the same command again to continue, try another model, or leave out --director-model."
        )
    return read_book_script(output)


def _apply_edit(mine: dict, written: object, fresh: dict) -> dict:
    """*fresh* with what the person changed in *mine*. A locked or unrecorded row stays whole."""
    if mine.get("locked") is True or not isinstance(written, dict):
        return mine
    changed = {key for key in mine.keys() | written.keys() if mine.get(key) != written.get(key)}
    return ({key: value for key, value in fresh.items() if key not in changed}
            | {key: mine[key] for key in changed if key in mine})


def _keep_edits(old: list[dict], new: list[dict], recorded: dict) -> tuple[list[dict], int]:
    """*new* with the edits and locked rows of *old*; also how many of those no longer fit the book."""
    edited = {row["id"]: row for row in old
              if row.get("locked") is True or recorded.get(row["id"]) != row}
    merged = [_apply_edit(edited.pop(row["id"]), recorded.get(row["id"]), row)
              if edited.get(row["id"], {}).get("text") == row["text"] else row
              for row in new]
    return merged, len(edited)


def _backup(script: Path) -> Path:
    number = 1
    while (copy := script.with_name(f"{script.name}.{number}.bak")).exists():
        number += 1
    copy.write_bytes(script.read_bytes())
    return copy


def _direct(folder: Path, stale: list[dict], keys: dict[int, str], model: Path, genre: str, takes: bool) -> None:
    """Run the director on the stale rows and merge the result into the saved script."""
    if importlib.util.find_spec("llama_cpp") is None:
        raise _CliError("--director-model needs llama-cpp-python: pip install llama-cpp-python. Nothing was spoken.")
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / "director_script.new.jsonl"
    directed = _run_director(stale, output, model, genre, takes)
    old, state = _load(folder)  # read now: it may have been edited while the director ran
    chapters = {row["chapter"] for row in stale}
    merged, lost = _keep_edits([r for r in old if r["chapter"] in chapters], directed, state["rows"])
    if lost:
        print(_warn(f"  ⚠️  {lost} edited line(s) no longer match the book; "
                    f"your old script is kept as {_backup(folder / _SCRIPT)}"))
    rows = sorted([r for r in old if r["chapter"] not in chapters] + merged, key=lambda r: r["chapter"])
    state["rows"].update({row["id"]: row for row in directed})
    state["chapters"].update({str(num): keys[num] for num in chapters})
    _write(folder, rows, state)
    output.unlink(missing_ok=True)


def _check_held(held: list, chapters: dict, rows: list[dict], state: dict) -> None:
    """Stop when the progress JSON holds rows the director neither wrote nor handed to a run."""
    known = {_hash(row) for row in [*rows, *state["rows"].values()]} | set(state["handed"])
    if any(isinstance(r, dict) and r.get("chapter") in chapters and _hash(r) not in known for r in held):
        raise _CliError("The progress JSON holds narration rows of your own (edited, locked or a reviewed "
                        "script). Add --no-narration-script to drop them and use the director's notes, "
                        "or leave out --director-model.")


def _delivery_note(cfg: AudiobookConfig) -> None:
    """One line when the director's styles will not be heard. Nothing is switched on."""
    key = direction_option(cfg.tts_provider_name)
    _, cannot = mode_tts_options({name: getattr(cfg, name) for name in
                                  ("tts_provider_name", "tts_model_name", "language", "voice_transcript")}, True)
    if cannot:
        print(_info("  ℹ️  This engine, model or book language has no delivery of its own for single lines: "
                    "the director's styles will not be heard."))
    elif (cfg.tts_options or {}).get(key) != "directed":
        print(_info("  ℹ️  The director's styles are only heard with dialogue delivery on "
                    "(for example --narration-mode expressive)."))


def use_director(cfg: AudiobookConfig, numbered: list[tuple[int, ExtractedChapter]],
                 model_path: str, genre: str, dry_run: bool) -> None:
    """Make the director's script this run's narration script, directing what changed first.

    With *dry_run*, only says what would happen.
    """
    if cfg.language.lower().split("-")[0] not in ("english", "en", "eng"):
        raise _CliError(f"--director-model works for English books only (this one is set to {cfg.language}).")
    model = Path(model_path).expanduser().resolve()
    takes = "voicedesign" not in cfg.tts_model_name.lower()
    genre = " ".join(genre.split())
    settings = [_model_id(model), genre, takes]
    fresh = book_rows(numbered, cfg.language, continuity=cfg.emotional_continuity)
    by_chapter: dict[int, list[dict]] = {}
    for row in fresh:
        by_chapter.setdefault(row["chapter"], []).append(row)
    # Keys ignore mood continuity, so changing the reading style does not read the book again.
    plain = book_rows(numbered, cfg.language) if cfg.emotional_continuity else fresh
    keys = {num: _hash([settings, [r for r in plain if r["chapter"] == num]]) for num in by_chapter}

    folder = Path(cfg.output_dir)
    rows, state = _load(folder)
    _check_held(cfg.narration_script or [], by_chapter, rows, state)
    saved = {row["chapter"] for row in rows}
    todo = sorted(n for n, key in keys.items() if n not in saved or state["chapters"].get(str(n)) != key)
    script = folder / _SCRIPT
    _delivery_note(cfg)
    if todo and dry_run:
        print(_info(f"  Director: would read chapter(s) {', '.join(map(str, todo))} with {model.name} "
                    f"and write {script}."))
        if importlib.util.find_spec("llama_cpp") is None:
            print(_warn("  ⚠️  llama-cpp-python is not installed, so a real run would stop here."))
        return
    if todo:
        print(_info(f"  Director: reading chapter(s) {', '.join(map(str, todo))}. "
                    "This can take hours on a CPU; an interrupted run continues where it stopped."))
        _direct(folder, [r for r in fresh if r["chapter"] in todo], keys, model, genre, takes)
        rows, state = _load(folder)
        print(_ok(f"  Director: notes saved in {script}"))
    else:
        print(_ok(f"  Director: using the finished notes in {script}"))
    chosen = [row for row in rows if row["chapter"] in by_chapter]
    cfg.narration_script = chosen
    if not dry_run:  # so these rows are recognised when the progress JSON brings them back
        state["handed"] = sorted({*state["handed"], *map(_hash, chosen)})
        _write(folder, rows, state)
