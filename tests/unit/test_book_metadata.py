"""
test_book_metadata.py
=====================
EPUB metadata pre-fill, the extra audio tags (read back with ffprobe, the way
Audiobookshelf reads them), MP3 chapter markers, and the Audiobookshelf export.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import zipfile

import pytest

from audiobook_factory import book_metadata as bm
from audiobook_factory.pipeline import AudiobookConfig
from audiobook_factory.book_assembly import _combine_chapters

_CONTAINER = (
    '<?xml version="1.0"?><container version="1.0" '
    'xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>'
    '<rootfile full-path="content.opf" media-type="application/oebps-package+xml"/>'
    "</rootfiles></container>"
)
_OPF = """<?xml version="1.0"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0">
<metadata xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:opf="http://www.idpf.org/2007/opf">
<dc:title>T</dc:title>
<dc:creator>An Author</dc:creator>
<dc:contributor opf:role="nrt">Nora Reader</dc:contributor>
<dc:date>2011-05-04T00:00:00+00:00</dc:date>
<dc:description>&lt;p&gt;A &lt;b&gt;bold&lt;/b&gt; tale.&lt;/p&gt;</dc:description>
{extra}
</metadata></package>"""


def _epub(tmp_path, extra: str, name: str = "b.epub") -> str:
    path = str(tmp_path / name)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("META-INF/container.xml", _CONTAINER)
        zf.writestr("content.opf", _OPF.format(extra=extra))
    return path


class TestReadEpubMetadata:

    def test_calibre_series_and_opf_role_narrator(self, tmp_path):
        path = _epub(tmp_path, '<meta name="calibre:series" content="Saga"/>'
                               '<meta name="calibre:series_index" content="2.0"/>')
        assert bm.read_epub_metadata(path) == {
            "series": "Saga", "series_index": "2", "year": "2011",
            "description": "A bold tale.", "narrator": "Nora Reader",
        }

    def test_epub3_collection_and_refined_narrator_role(self, tmp_path):
        extra = (
            '<meta property="belongs-to-collection" id="c1">Epic</meta>'
            '<meta refines="#c1" property="collection-type">series</meta>'
            '<meta refines="#c1" property="group-position">1.5</meta>'
        )
        opf = _OPF.format(extra=extra).replace(
            '<dc:contributor opf:role="nrt">', '<dc:contributor id="n1">'
        ) .replace("</metadata>", '<meta refines="#n1" property="role">nrt</meta></metadata>')
        path = str(tmp_path / "e3.epub")
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("META-INF/container.xml", _CONTAINER)
            zf.writestr("content.opf", opf)
        meta = bm.read_epub_metadata(path)
        assert meta["series"] == "Epic" and meta["series_index"] == "1.5"
        assert meta["narrator"] == "Nora Reader"

    def test_not_an_epub_gives_empty_dict(self, tmp_path):
        bad = tmp_path / "x.epub"
        bad.write_text("nope")
        assert bm.read_epub_metadata(str(bad)) == {}
        assert bm.read_epub_metadata(str(tmp_path / "missing.epub")) == {}

    def test_year_prefers_publication_event_and_skips_placeholders(self, tmp_path):
        extra = ('<dc:date opf:event="modification">2020-01-01</dc:date>'
                 '<dc:date opf:event="publication">1999-03-02</dc:date>')
        assert bm.read_epub_metadata(_epub(tmp_path, extra))["year"] == "1999"
        opf_dates = _OPF.replace("<dc:date>2011-05-04T00:00:00+00:00</dc:date>", "<dc:date>0101-01-01T00:00:00+00:00</dc:date>")
        path = str(tmp_path / "calibre.epub")
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("META-INF/container.xml", _CONTAINER)
            zf.writestr("content.opf", opf_dates.format(extra=extra))
        assert bm.read_epub_metadata(path)["year"] == "1999"
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("META-INF/container.xml", _CONTAINER)
            zf.writestr("content.opf", opf_dates.format(extra=""))
        assert "year" not in bm.read_epub_metadata(path)

    def test_oversized_container_is_not_read(self, tmp_path, monkeypatch):
        path = _epub(tmp_path, "")
        monkeypatch.setattr(bm, "_MAX_OPF_BYTES", 10)
        assert bm.read_epub_metadata(path) == {}

    def test_unreadable_member_gives_empty_dict(self, tmp_path, monkeypatch):
        path = _epub(tmp_path, "")

        def encrypted(*a, **k):
            raise RuntimeError("File is encrypted, password required for extraction")

        monkeypatch.setattr(zipfile.ZipFile, "read", encrypted)
        assert bm.read_epub_metadata(path) == {}


def _cfg(tmp_path, **kw) -> AudiobookConfig:
    base = dict(book_title="My Book", author="Ann Author", narrator="Nora Reader",
                series="Saga", series_index="1.5", year="2011", description="A tale.",
                language="English", output_dir=str(tmp_path / "out"))
    base.update(kw)
    return AudiobookConfig(**base)


class TestExport:

    def _files(self, tmp_path):
        out = tmp_path / "out"
        out.mkdir()
        f = out / "book.mp3"
        f.write_bytes(b"audio")
        return [str(f)]

    def test_layout_metadata_json_and_originals_kept(self, tmp_path):
        files = self._files(tmp_path)
        cover = tmp_path / "c.jpg"
        cover.write_bytes(b"\xff\xd8\xff\xe0jpg")
        lib = tmp_path / "lib"
        cfg = _cfg(tmp_path, abs_library_dir=str(lib), cover_image=str(cover))
        book_dir = bm.export_to_audiobookshelf(cfg, files)
        assert book_dir == str(lib / "Ann Author" / "Saga" / "My Book")
        assert os.path.isfile(os.path.join(book_dir, "book.mp3")) and os.path.isfile(files[0])
        assert os.path.isfile(os.path.join(book_dir, "cover.jpg"))
        meta = json.load(open(os.path.join(book_dir, "metadata.json"), encoding="utf-8"))
        assert meta == {
            "title": "My Book", "authors": ["Ann Author"], "narrators": ["Nora Reader"],
            "series": ["Saga #1.5"], "publishedYear": "2011", "description": "A tale.",
            "language": "English",
        }

    def test_no_series_level_when_series_is_empty(self, tmp_path):
        lib = tmp_path / "lib"
        cfg = _cfg(tmp_path, series="", abs_library_dir=str(lib))
        book_dir = bm.export_to_audiobookshelf(cfg, self._files(tmp_path))
        assert book_dir == str(lib / "Ann Author" / "My Book")
        assert "series" not in json.load(open(os.path.join(book_dir, "metadata.json")))

    def test_path_parts_cannot_escape_the_library(self, tmp_path):
        lib = tmp_path / "lib"
        cfg = _cfg(tmp_path, author="../evil", series="../../x", book_title="a/../../b",
                   abs_library_dir=str(lib))
        book_dir = bm.export_to_audiobookshelf(cfg, self._files(tmp_path))
        assert book_dir and os.path.commonpath([book_dir, str(lib)]) == str(lib)

    def test_library_that_is_the_output_folder_keeps_the_book(self, tmp_path):
        lib = tmp_path / "lib"
        book_dir = lib / "Ann Author" / "Saga" / "My Book"
        book_dir.mkdir(parents=True)
        f = book_dir / "book.mp3"
        f.write_bytes(b"audio")
        cfg = _cfg(tmp_path, abs_library_dir=str(lib))
        assert bm.export_to_audiobookshelf(cfg, [str(f)]) == str(book_dir)
        assert f.read_bytes() == b"audio"

    def test_incomplete_book_is_not_exported(self, tmp_path):
        from audiobook_factory.pipeline import _export_if_complete
        lib = tmp_path / "lib"
        cfg = _cfg(tmp_path, abs_library_dir=str(lib))
        logs: list[str] = []
        _export_if_complete(cfg, self._files(tmp_path), [3], logs.append)
        _export_if_complete(cfg, [], [], logs.append)
        assert not lib.exists() and len(logs) == 2 and all("skipped" in line for line in logs)
        _export_if_complete(cfg, [str(tmp_path / "out" / "book.mp3")], [], logs.append)
        assert (lib / "Ann Author" / "Saga" / "My Book" / "book.mp3").is_file()

    def test_tag_values_are_text_and_only_audio_tags_are_capped(self, tmp_path):
        cfg = AudiobookConfig.from_dict({"book_title": "My Book", "author": "Ann Author", "series": None,
                                         "year": 1999, "series_index": 2.5, "description": "x" * 10_000,
                                         "abs_library_dir": str(tmp_path / "lib")})
        assert (cfg.series, cfg.year, cfg.series_index) == ("", "1999", "2.5")
        assert dict(bm.extra_tags(cfg))["description"] == "x" * bm._MAX_TAG_CHARS
        book_dir = bm.export_to_audiobookshelf(cfg, self._files(tmp_path))
        assert json.load(open(os.path.join(book_dir, "metadata.json")))["description"] == "x" * 10_000

    def test_off_when_library_empty(self, tmp_path):
        assert bm.export_to_audiobookshelf(_cfg(tmp_path), self._files(tmp_path)) == ""

    def test_failure_is_logged_not_raised(self, tmp_path):
        blocker = tmp_path / "file"
        blocker.write_text("x")  # a file where a folder is needed
        logs: list[str] = []
        cfg = _cfg(tmp_path, abs_library_dir=str(blocker / "lib"))
        assert bm.export_to_audiobookshelf(cfg, self._files(tmp_path), logs.append) == ""
        assert any("export failed" in line for line in logs)

    def test_extra_tags_skip_empty_values(self, tmp_path):
        assert bm.extra_tags(_cfg(tmp_path, narrator="", series="", year="", description="")) == []
        keys = [k for k, _ in bm.extra_tags(_cfg(tmp_path))]
        assert keys == ["composer", "series", "series-part", "date", "description"]


# ── ffmpeg read-back ──────────────────────────────────────────────────────────

needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="FFmpeg is needed"
)


def _tone(path: str, codec: list[str]) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
         "-ar", "44100", "-ac", "1", *codec, path],
        check=True, capture_output=True,
    )


def _ffprobe_tags(path: str) -> dict[str, str]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-of", "json", path],
        check=True, capture_output=True, text=True,
    ).stdout
    return {k.lower(): v for k, v in json.loads(out)["format"].get("tags", {}).items()}


def _combined(tmp_path, fmt: str, codec: list[str]) -> str:
    cfg = _cfg(tmp_path, output_format=fmt)
    os.makedirs(cfg.output_dir)
    files = []
    for i in (1, 2):
        p = os.path.join(cfg.output_dir, f"c{i}.{fmt}")
        _tone(p, codec)
        files.append(p)
    return _combine_chapters(cfg, files, ["One", "Two"])


@needs_ffmpeg
class TestTagsReadBack:

    def _check(self, tags: dict[str, str]) -> None:
        assert tags["title"] == "My Book" and tags["artist"] == "Ann Author"
        assert tags["composer"] == "Nora Reader"
        assert tags["series"] == "Saga" and tags["series-part"] == "1.5"
        assert tags["date"].startswith("2011")
        assert tags["description"] == "A tale."

    def test_m4b_keeps_narrator_series_year_description(self, tmp_path):
        self._check(_ffprobe_tags(_combined(tmp_path, "m4b", ["-c:a", "aac"])))

    def test_m4b_with_series_keeps_cover_and_itunes_title(self, tmp_path):
        mutagen_mp4 = pytest.importorskip("mutagen.mp4")
        cover = str(tmp_path / "cover.jpg")
        subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=red:s=32x32", "-frames:v", "1", cover],
                       check=True, capture_output=True)
        cfg = _cfg(tmp_path, output_format="m4b", cover_image=cover)
        os.makedirs(cfg.output_dir)
        files = []
        for i in (1, 2):
            p = os.path.join(cfg.output_dir, f"c{i}.m4b")
            _tone(p, ["-c:a", "aac"])
            files.append(p)
        path = _combine_chapters(cfg, files, ["One", "Two"])
        tags = mutagen_mp4.MP4(path).tags
        assert tags["\xa9nam"] == ["My Book"] and tags.get("covr")
        self._check(_ffprobe_tags(path))

    def test_mp3_keeps_narrator_series_year_description(self, tmp_path):
        self._check(_ffprobe_tags(_combined(tmp_path, "mp3", ["-c:a", "libmp3lame"])))

    @pytest.mark.parametrize("fmt, codec", [("ogg", "libvorbis"), ("webm", "libopus -ar 48000"), ("m4b", "aac")])
    def test_combined_book_lists_its_chapters(self, tmp_path, fmt, codec):
        path = _combined(tmp_path, fmt, ["-c:a", *codec.split()])
        out = subprocess.run(["ffprobe", "-v", "error", "-show_chapters", "-of", "json", path],
                             check=True, capture_output=True, text=True).stdout
        chapters = json.loads(out)["chapters"]
        assert [c["tags"]["title"] for c in chapters] == ["One", "Two"]
        assert float(chapters[0]["start_time"]) == 0 and float(chapters[1]["start_time"]) > 0

    def test_combined_ogg_has_the_books_title_and_every_chapter(self, tmp_path):
        """Its tags sit on the audio stream, where the first chapter's used to win."""
        cfg = _cfg(tmp_path, output_format="ogg")
        os.makedirs(cfg.output_dir)
        files = [os.path.join(cfg.output_dir, f"c{i}.ogg") for i in (1, 2, 3)]
        for i, path in enumerate(files, 1):
            _tone(path, ["-c:a", "libvorbis", "-metadata", f"title=Chapter {i}", "-metadata", f"track={i}"])
        path = _combine_chapters(cfg, files, ["Ends in a backslash\\", "Two; #2 =\r\nmore", "三"])
        out = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_chapters", "-of", "json", path],
                             check=True, capture_output=True, text=True).stdout
        data = json.loads(out)
        tags = {k.lower(): v for k, v in data["streams"][0]["tags"].items()}
        assert tags["title"] == "My Book" and "track" not in tags
        assert [c["tags"]["title"].strip() for c in data["chapters"]] == [
            "Ends in a backslash\\", "Two; #2 = more", "三"]

    def test_combined_mp3_has_one_chap_frame_per_chapter(self, tmp_path):
        mutagen_id3 = pytest.importorskip("mutagen.id3")
        path = _combined(tmp_path, "mp3", ["-c:a", "libmp3lame"])
        chaps = mutagen_id3.ID3(path).getall("CHAP")
        assert len(chaps) == 2
        assert [str(c.sub_frames["TIT2"].text[0]) for c in chaps] == ["One", "Two"]
        assert chaps[0].start_time == 0 and chaps[1].start_time >= 900


def test_rust_path_mp3_tags_include_the_book_tags(tmp_path):
    id3 = pytest.importorskip("mutagen.id3")
    from audiobook_factory.chapter_files import _tag_mp3
    from audiobook_factory.text_extractor import ExtractedChapter

    path = str(tmp_path / "c.mp3")
    with open(path, "wb") as fh:
        fh.write(b"\x00" * 64)
    _tag_mp3(path, ExtractedChapter(1, "One", "t", ["t"]), _cfg(tmp_path), 1)
    tags = id3.ID3(path)
    assert tags["TCOM"].text == ["Nora Reader"] and str(tags["TDRC"].text[0]) == "2011"
    assert tags["TXXX:series"].text == ["Saga"] and tags["TXXX:series-part"].text == ["1.5"]
    assert tags["TXXX:description"].text == ["A tale."]


def test_a_non_image_cover_is_not_copied_into_the_library(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    audio = out / "book.mp3"
    audio.write_bytes(b"audio")
    secret = tmp_path / "secret.txt"
    secret.write_text("not an image")
    lib = tmp_path / "lib"
    book_dir = bm.export_to_audiobookshelf(_cfg(tmp_path, abs_library_dir=str(lib), cover_image=str(secret)), [str(audio)])
    assert not [n for n in os.listdir(book_dir) if n.startswith("cover")]
