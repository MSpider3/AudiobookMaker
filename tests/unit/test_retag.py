"""--update-tags-only: new tags and cover in finished files, with the audio untouched."""
from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess

import mutagen
import pytest

import cli
from audiobook_factory import retag
from audiobook_factory.filename_sanitizer import make_safe_filename
from tests.unit.test_cli_run import _isolated, _job, no_pipeline  # noqa: F401  (fixtures)

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")

_OLD = {"title": "Old Book", "artist": "Old Author"}
_NEW = {"author": "New Author", "narrator": "New Voice", "series": "New Series", "series_index": "2",
        "year": "2001", "description": "A new description."}


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)


def _tone(path: str, title: str, cover: str = "", chapters: str = "") -> None:
    args = ["-f", "lavfi", "-i", "sine=frequency=440:duration=1"]
    if chapters:
        args += ["-i", chapters]
    if cover:
        args += ["-i", cover, "-map", "0:a", "-map", f"{2 if chapters else 1}:v", "-c:v", "copy",
                 "-disposition:v", "attached_pic"]
    if chapters:
        args += ["-map_chapters", "1"]
    for key, value in {"title": title, "artist": "Old Author", "album": "Old Book", "track": "1",
                       "composer": "Old Voice", "description": "Old words."}.items():
        args += ["-metadata", f"{key}={value}"]
    _ffmpeg(*args, path)


def _image(path: str, colour: str) -> str:
    _ffmpeg("-f", "lavfi", "-i", f"color=c={colour}:s=64x64", "-frames:v", "1", path)
    return path


def _audio_md5(path: str) -> str:
    return subprocess.run(["ffmpeg", "-loglevel", "error", "-i", path, "-map", "0:a", "-c", "copy", "-f", "md5", "-"],
                          check=True, capture_output=True, text=True).stdout


def _probe(path: str) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-of", "json", "-show_format", "-show_streams",
                          "-show_chapters", path], check=True, capture_output=True, text=True).stdout
    data = json.loads(out)
    tags = dict(data["format"].get("tags") or {})
    for stream in data["streams"]:
        if stream["codec_type"] == "audio":
            tags.update(stream.get("tags") or {})
    return {
        "tags": {k.lower(): v for k, v in tags.items()},
        "chapters": [(c["start_time"], c["tags"]["title"]) for c in data.get("chapters", [])],
        "pictures": sum(s["codec_type"] == "video" for s in data["streams"]),
    }


def _picture(path: str) -> bytes:
    return subprocess.run(["ffmpeg", "-loglevel", "error", "-i", path, "-map", "0:v", "-c", "copy",
                           "-f", "image2pipe", "-"], check=True, capture_output=True).stdout


def _tag_job(tmp_path, fmt: str, **settings):
    path, out = _job(tmp_path, output_format=fmt, **{**_NEW, **settings})
    os.makedirs(out)
    return path, out


def _chapter_file(out: str, num: int, fmt: str) -> str:
    return os.path.join(out, make_safe_filename(f"Chapter {num}", num, out, f".{fmt}"))


@pytest.mark.parametrize("fmt", ["mp3", "m4a", "m4b", "mp4", "flac", "ogg", "wav", "webm", "mov"])
def test_tags_change_and_audio_does_not(tmp_path, fmt, no_pipeline):  # noqa: F811
    path, out = _tag_job(tmp_path, fmt)
    target = _chapter_file(out, 1, fmt)
    _tone(target, "Chapter 1")
    before = _audio_md5(target)

    assert cli.main([path, "--update-tags-only"]) == 0

    assert _audio_md5(target) == before
    tags = _probe(target)["tags"]
    assert tags["artist"] == "New Author"
    assert tags["album"] == "Cli Run Book"
    assert tags["title"] == "Chapter 1", "the chapter name stays"
    if fmt not in ("wav", "mov"):  # FFmpeg writes no composer or series into these
        assert tags["composer"] == "New Voice"
        assert tags["series"] == "New Series"
        assert "Old words." not in tags.values()
    if fmt not in ("wav", "webm", "mov"):
        assert tags["track"] == "1"
        assert "A new description." in (tags.get("description"), tags.get("comment"))
    assert os.listdir(out) == [os.path.basename(target)], "no temp files left"


@pytest.mark.parametrize("fmt", ["mp3", "m4a", "m4b", "flac"])
def test_the_cover_is_kept_or_replaced(tmp_path, fmt, no_pipeline):  # noqa: F811
    path, out = _tag_job(tmp_path, fmt)
    target = _chapter_file(out, 1, fmt)
    _tone(target, "Chapter 1", cover=_image(str(tmp_path / "old.png"), "red"))
    old = _picture(target)

    assert cli.main([path, "--update-tags-only"]) == 0
    assert _picture(target) == old

    assert cli.main([path, "--update-tags-only", "--cover-image", _image(str(tmp_path / "new.png"), "blue")]) == 0
    assert _picture(target) != old and _probe(target)["pictures"] == 1


@pytest.mark.parametrize("source", ["json", "output folder"])
def test_a_cover_nobody_asked_for_does_not_replace_the_embedded_one(tmp_path, source, no_pipeline):  # noqa: F811
    other = _image(str(tmp_path / "other.jpg"), "red")
    settings = {}
    if source == "json":
        with open(other, "rb") as fh:
            settings["cover_image_b64"] = base64.b64encode(fh.read()).decode("ascii")
    path, out = _tag_job(tmp_path, "mp3", **settings)
    if source == "output folder":
        shutil.copy(other, os.path.join(out, "cover.jpg"))
    target = _chapter_file(out, 1, "mp3")
    _tone(target, "Chapter 1", cover=_image(str(tmp_path / "embedded.png"), "blue"))
    embedded = _picture(target)

    assert cli.main([path, "--update-tags-only"]) == 0

    assert _picture(target) == embedded


@pytest.mark.parametrize("fmt", ["m4b", "mp3", "ogg"])
def test_the_combined_book_keeps_its_chapters_and_title_note(tmp_path, fmt, capsys, no_pipeline):  # noqa: F811
    path, out = _tag_job(tmp_path, fmt, single_file_mode=True)
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    data["settings"]["book_title"] = "Old Book"
    data["book_title"] = "New Title"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    marks = tmp_path / "marks.txt"
    marks.write_text(";FFMETADATA1\n" + "".join(
        f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={i * 500}\nEND={i * 500 + 500}\ntitle=Chapter {i + 1}\n"
        for i in range(2)), encoding="utf-8")
    target = os.path.join(out, f"Old Book.{fmt}")
    _tone(target, "Old Book", chapters="" if fmt == "ogg" else str(marks))
    if fmt == "ogg":  # FFmpeg does not write Ogg chapters; players read these comments
        ogg = mutagen.File(target)
        for i in range(2):
            ogg[f"CHAPTER{i:03d}"], ogg[f"CHAPTER{i:03d}NAME"] = [f"00:00:00.{i * 500:03d}"], [f"Chapter {i + 1}"]
        ogg.save()
    before, chapters = _audio_md5(target), _probe(target)["chapters"]
    assert len(chapters) == 2

    assert cli.main([path, "--update-tags-only"]) == 0

    after = _probe(target)
    assert _audio_md5(target) == before and after["chapters"] == chapters
    assert after["tags"]["title"] == "New Title" and after["tags"]["album"] == "New Title"
    text = capsys.readouterr().out
    assert sum("New Title." + fmt in line for line in text.splitlines()) == 1


def test_embedded_lyrics_survive(tmp_path, no_pipeline):  # noqa: F811
    from mutagen.id3 import ID3, USLT

    path, out = _tag_job(tmp_path, "mp3")
    target = _chapter_file(out, 1, "mp3")
    _tone(target, "Chapter 1")
    tags = ID3(target)
    tags.add(USLT(encoding=3, lang="eng", desc="", text="Line one\nLine two"))
    tags.save(target)
    assert cli.main([path, "--update-tags-only"]) == 0
    assert [f.text for f in ID3(target).getall("USLT")] == ["Line one\nLine two"]


def test_an_emptied_value_removes_the_tag(tmp_path, no_pipeline):  # noqa: F811
    path, out = _tag_job(tmp_path, "mp3", narrator="")
    target = _chapter_file(out, 1, "mp3")
    _tone(target, "Chapter 1")
    assert cli.main([path, "--update-tags-only"]) == 0
    assert "composer" not in _probe(target)["tags"]


def test_other_audio_in_the_folder_is_left_alone(tmp_path, capsys, no_pipeline):  # noqa: F811
    path, out = _tag_job(tmp_path, "mp3")
    _tone(_chapter_file(out, 1, "mp3"), "Chapter 1")
    other = os.path.join(out, "holiday.mp3")
    _tone(other, "Holiday")
    with open(other, "rb") as fh:
        before = fh.read()
    assert cli.main([path, "--update-tags-only"]) == 0
    with open(other, "rb") as fh:
        assert fh.read() == before
    assert "holiday.mp3" in capsys.readouterr().out


@pytest.mark.parametrize("error", [OSError("disk full"), KeyboardInterrupt()])
def test_a_failure_leaves_the_original_whole(tmp_path, monkeypatch, error, no_pipeline):  # noqa: F811
    path, out = _tag_job(tmp_path, "mp3")
    target = _chapter_file(out, 1, "mp3")
    _tone(target, "Chapter 1")
    with open(target, "rb") as fh:
        before = fh.read()

    def _broken(path_, *args):
        with open(path_, "wb") as handle:
            handle.write(b"half")
        raise error

    monkeypatch.setattr(retag, "_tag_id3", _broken)
    assert cli.main([path, "--update-tags-only"]) == (130 if isinstance(error, KeyboardInterrupt) else 1)
    with open(target, "rb") as fh:
        assert fh.read() == before
    assert os.listdir(out) == [os.path.basename(target)]


def test_a_cover_that_is_not_an_image_is_not_embedded(tmp_path, no_pipeline):  # noqa: F811
    secret = tmp_path / "secret.png"
    secret.write_text("not a picture", encoding="utf-8")
    path, out = _tag_job(tmp_path, "mp3", cover_image=str(secret))
    target = _chapter_file(out, 1, "mp3")
    _tone(target, "Chapter 1")
    assert cli.main([path, "--update-tags-only"]) == 0
    assert _probe(target)["pictures"] == 0


def test_aac_cannot_carry_tags(tmp_path, capsys, no_pipeline):  # noqa: F811
    path, out = _tag_job(tmp_path, "aac")
    _ffmpeg("-f", "lavfi", "-i", "sine=duration=1", _chapter_file(out, 1, "aac"))
    assert cli.main([path, "--update-tags-only"]) == 1
    assert "cannot carry tags" in capsys.readouterr().out


@pytest.mark.parametrize("flags", [
    ["--embed-cover-only"], ["--dry-run"], ["--redo", "1"], ["--redo-flagged"], ["--force-reprocess"],
    ["--export-narration-script", "x.jsonl"], ["--chapters", "1"],
])
def test_combinations_that_make_no_sense_are_refused(tmp_path, capsys, flags):
    path, _ = _job(tmp_path)
    with pytest.raises(SystemExit) as stop:
        cli.main([path, "--update-tags-only", *flags])
    assert stop.value.code == 2
    assert "cannot be combined" in capsys.readouterr().err
