"""Save/restore progress helper and the notebook cells that use it (no execution)."""
from __future__ import annotations

import ast
import json
import os
import shlex
import sys
import zipfile
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "scripts"))
import progress_archive as pa  # noqa: E402


def _make_book(root: Path) -> None:
    book = root / "Book"
    (book / ".temp_chunks" / "abm_ch002").mkdir(parents=True)
    (book / "01 One.mp3").write_bytes(b"audio")
    (book / ".temp_chunks" / "abm_ch002" / "chunk_0.wav").write_bytes(b"wav")
    (book / "weights.safetensors").write_bytes(b"x")
    (book / pa.PROGRESS_FILE_NAME).write_text(
        json.dumps({"chapters": [{"status": "completed"}, {"status": "pending"}]})
    )


def test_pack_keeps_resume_files_and_drops_weights(tmp_path):
    _make_book(tmp_path / "out")
    size = pa.pack(str(tmp_path / "out"), str(tmp_path / "a" / pa.ARCHIVE_NAME))
    names = set(zipfile.ZipFile(tmp_path / "a" / pa.ARCHIVE_NAME).namelist())
    assert size > 0
    assert "Book/generation_progress.json" in names
    assert "Book/.temp_chunks/abm_ch002/chunk_0.wav" in names
    assert "Book/weights.safetensors" not in names


def test_round_trip_and_summary(tmp_path):
    _make_book(tmp_path / "out")
    archive = tmp_path / "x.zip"
    pa.pack(str(tmp_path / "out"), str(archive))
    result = pa.unpack(str(archive), str(tmp_path / "new"))
    assert "Book/01 One.mp3" in result["restored"]
    assert pa.summarize(str(tmp_path / "new")) == ["Book: 1 chapters done, 1 pending"]


@pytest.mark.parametrize("bad", ["../evil.txt", "/abs.txt", "a/../../evil.txt", "C:/x.txt", "..\\evil.txt"])
def test_unpack_refuses_zip_slip_and_writes_nothing(tmp_path, bad):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("ok.txt", "fine")
        zf.writestr(bad, "evil")
    dest = tmp_path / "dest"
    with pytest.raises(ValueError):
        pa.unpack(str(archive), str(dest))
    assert not dest.exists() and not (tmp_path / "evil.txt").exists()


def test_unpack_does_not_overwrite_newer_file(tmp_path):
    _make_book(tmp_path / "out")
    archive = tmp_path / "x.zip"
    pa.pack(str(tmp_path / "out"), str(archive))
    dest = tmp_path / "dest"
    prog = dest / "Book" / pa.PROGRESS_FILE_NAME
    prog.parent.mkdir(parents=True)
    prog.write_text("newer")
    future = prog.stat().st_mtime + 10_000
    os.utime(prog, (future, future))
    result = pa.unpack(str(archive), str(dest))
    assert "Book/generation_progress.json" in result["skipped_newer"]
    assert prog.read_text() == "newer"


@pytest.mark.parametrize("name", ["Kaggle", "Colab"])
def test_notebook_has_save_and_restore_cells(name):
    nb = json.loads((_ROOT / "notebooks" / f"AudiobookMaker_{name}.ipynb").read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for marker in ("RESTORE_FROM", "progress_archive.pack"):
        cells = [s for s in code if marker in s]
        assert cells, f"{name}: no code cell mentions {marker}"
        ast.parse(cells[0])
    restore = next(s for s in code if "RESTORE_FROM" in s)
    assert "progress_archive" in restore and "unpack" in restore
    for c in nb["cells"]:
        assert c.get("outputs", []) == []


def test_book_folder_named_models_is_packed(tmp_path):
    book = tmp_path / "out" / "models"
    book.mkdir(parents=True)
    (book / pa.PROGRESS_FILE_NAME).write_text("{}")
    pa.pack(str(tmp_path / "out"), str(tmp_path / "x.zip"))
    assert "models/generation_progress.json" in zipfile.ZipFile(tmp_path / "x.zip").namelist()


def test_manifest_records_output_root_and_is_not_restored(tmp_path):
    _make_book(tmp_path / "out")
    pa.pack(str(tmp_path / "out"), str(tmp_path / "x.zip"))
    assert pa.read_manifest(str(tmp_path / "x.zip")) == str(tmp_path / "out")
    pa.validate_member_name(pa.MANIFEST_NAME)
    pa.unpack(str(tmp_path / "x.zip"), str(tmp_path / "new"))
    assert not (tmp_path / "new" / pa.MANIFEST_NAME).exists()


def test_single_book_archive_restores_into_the_book_folder_in_a_fresh_session(tmp_path):
    book = tmp_path / "old" / "audiobook_output" / "My Book"
    book.mkdir(parents=True)
    (book / pa.PROGRESS_FILE_NAME).write_text('{"chapters": [{"num": 1, "status": "completed"}]}')
    pa.pack(str(book), str(tmp_path / "x.zip"), book_dir=True)
    out = pa.read_manifest(str(tmp_path / "x.zip"))
    assert out == str(book.parent)
    fresh = tmp_path / "fresh" / "audiobook_output"
    pa.unpack(str(tmp_path / "x.zip"), str(fresh))
    assert (fresh / "My Book" / pa.PROGRESS_FILE_NAME).is_file()
    assert pa.summarize(str(fresh)) == ["My Book: 1 chapters done, 0 pending"]


def test_pack_ignores_superscript_chapter_numbers(tmp_path):
    book = tmp_path / "Book"
    book.mkdir()
    (book / pa.PROGRESS_FILE_NAME).write_text(
        '{"chapters": [{"num": "\\u00b2", "status": "completed"}, {"num": 1, "status": "completed"}]}')
    assert pa._finished_chunk_dirs(str(tmp_path)) == [str(book / ".temp_chunks" / "abm_ch001")]


@pytest.mark.parametrize("name", ["AudiobookMaker_Kaggle.ipynb", "AudiobookMaker_Colab.ipynb"])
def test_the_cli_cell_only_uses_options_that_exist(name, monkeypatch, tmp_path):
    """Runs the real cell with every field filled in and hands its command to the real parser."""
    from headless.arguments import _build_parser

    notebook = json.loads((_ROOT / "notebooks" / name).read_text(encoding="utf-8"))
    cell, = [s for c in notebook["cells"] if "READING_STYLE = " in (s := "".join(c["source"]))]
    files = {key: tmp_path / key for key in ("CONFIG_JSON", "BOOK_FILE", "VOICE_FILE", "COVER_FILE", "NARRATION_SCRIPT")}
    for path in files.values():
        path.write_text("x")
    values = {**{key: str(path) for key, path in files.items()}, "OUTPUT_DIR": "out", "OUTPUT_FMT": "m4b",
              "QUANTIZATION": "none", "ENGINE": "qwen", "LANGUAGE": "English", "VOICE_TRANSCRIPT": "Hello there.",
              "CHAPTERS": "1-3", "SINGLE_FILE": True, "PARALLEL_MODE": "auto", "READING_STYLE": "natural",
              "PREVIEW_MINUTES": 4, "EXTRA_FLAGS": "--review-report"}
    lines = []
    for line in cell.splitlines():
        key = line.split("=")[0].strip()
        lines.append(f"    {key} = {values.pop(key)!r}" if key in values and line.startswith("    " + key) else line)
    assert not values
    commands = []
    monkeypatch.setattr("subprocess.run", lambda cmd, **_: commands.append(cmd) or type("R", (), {"returncode": 0}))
    exec(compile("\n".join(lines), name, "exec"), {"USE_WEB_UI": False})

    args = _build_parser().parse_args(shlex.split(commands[0])[2:])

    assert (args.narration_mode, args.preview_passages, args.review_report) == ("natural", 4, True)
    assert args.narration_script == str(files["NARRATION_SCRIPT"])
