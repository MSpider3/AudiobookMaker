"""chunk_store: FLAC chunk files, edits, stale edits, finish book, archive with/without chunks. No audio models."""
from __future__ import annotations

import ast
import io
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "scripts"))

from audiobook_factory import chunk_store  # noqa: E402
from audiobook_factory.config import AudiobookConfig  # noqa: E402
from audiobook_factory.progress_io import read_progress_file, write_progress_file  # noqa: E402
import progress_archive as pa  # noqa: E402


def _wav_bytes(seconds: float = 0.5, rate: int = 24000) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, (0.3 * np.sin(np.linspace(0, 200, int(rate * seconds)))).astype(np.float32), rate, format="WAV")
    return buffer.getvalue()


def _progress(tmp_path: Path, entry_extra: dict | None = None) -> str:
    path = str(tmp_path / "generation_progress.json")
    write_progress_file(path, {"chapters": [{"num": 1, "title": "One", "status": "completed", **(entry_extra or {})}]})
    return path


class TestChunkFiles:

    def test_chunk_is_stored_as_flac_with_the_same_audio(self, tmp_path):
        path = chunk_store.write_chunk(str(tmp_path), 1, 0, _wav_bytes())
        assert path.endswith("chunk_ch_1_0.flac") and not os.path.exists(path + ".part")
        data, rate = sf.read(path, dtype="float32")
        assert rate == 24000 and len(data) == 12000

    def test_audio_that_cannot_be_decoded_is_kept_as_it_came(self, tmp_path):
        path = chunk_store.write_chunk(str(tmp_path), 5, 0, b"X" * 200)
        assert path.endswith("chunk_ch_5_0.wav") and Path(path).read_bytes() == b"X" * 200

    def test_old_wav_cache_is_read_and_replaced_by_a_new_flac(self, tmp_path):
        old = tmp_path / "chunk_ch_1_2.wav"
        old.write_bytes(_wav_bytes())
        assert chunk_store.existing_chunk(str(tmp_path), 1, 2) == str(old)
        chunk_store.write_chunk(str(tmp_path), 1, 2, _wav_bytes(1.0))
        assert chunk_store.existing_chunk(str(tmp_path), 1, 2).endswith(".flac") and not old.exists()

    def test_remove_and_clear_take_both_formats_and_unfinished_writes(self, tmp_path):
        for name in ("chunk_ch_1_0.wav", "chunk_ch_1_1.flac", "chunk_ch_1_2.flac.part", "chunk_ch_2_0.flac", "chunk_cache.key"):
            (tmp_path / name).write_bytes(b"x")
        chunk_store.remove_chunks(str(tmp_path), 1, [0])
        assert not (tmp_path / "chunk_ch_1_0.wav").exists() and (tmp_path / "chunk_ch_1_1.flac").exists()
        assert chunk_store.clear_chunks(str(tmp_path), 1) == 2
        assert sorted(os.listdir(tmp_path)) == ["chunk_cache.key", "chunk_ch_2_0.flac"]


class TestEdits:

    def test_edit_is_current_while_the_planned_chunk_is_unchanged_and_stale_after(self):
        edits = {1: {"original": "Old text.", "text": "New text."}, 7: {"original": "Gone.", "text": "x"}}
        current, stale = chunk_store.resolve_overrides(edits, ["A.", "Old text.", "C."])
        assert current == {1: "New text."} and stale == [7]
        current, stale = chunk_store.resolve_overrides(edits, ["A.", "Reworded text.", "C."])
        assert current == {} and stale == [1, 7]

    def test_progress_entry_without_chunk_edits_loads_as_no_edits(self):
        assert chunk_store.edits_of({"num": 1, "status": "completed"}) == {}
        assert chunk_store.edits_of({"chunk_edits": "junk"}) == {}
        assert chunk_store.edits_of({"chunk_edits": {"x": {}, "2": {"original": "a", "text": " "}}}) == {}

    def test_save_edit_writes_to_the_progress_file_and_equal_text_removes_it(self, tmp_path):
        path = _progress(tmp_path)
        chunk_store.save_edit(path, 1, 2, "Original.", "  Changed.  ", max_len=200, pause=0.3)
        entry = read_progress_file(path)["chapters"][0]
        assert entry["chunk_edits"] == {"2": {"original": "Original.", "text": "Changed."}}
        chunk_store.save_edit(path, 1, 2, "Original.", "Original.", max_len=200, pause=0.3)
        assert read_progress_file(path)["chapters"][0]["chunk_edits"] == {}

    def test_save_edit_is_refused_while_the_book_runs(self, tmp_path):
        path = _progress(tmp_path)
        with pytest.raises(chunk_store.EditRefused):
            chunk_store.save_edit(path, 1, 0, "A.", "B.", max_len=200, pause=0.3, running=True)
        assert "chunk_edits" not in read_progress_file(path)["chapters"][0]

    def test_empty_and_too_long_text_is_rejected(self, tmp_path):
        path = _progress(tmp_path)
        with pytest.raises(ValueError):
            chunk_store.save_edit(path, 1, 0, "A.", "   ", max_len=200, pause=0.3)
        with pytest.raises(ValueError, match="Too long"):
            chunk_store.save_edit(path, 1, 0, "A.", "word " * 200, max_len=100, pause=0.3)

    def test_text_over_four_times_the_chunk_limit_is_rejected_before_any_split(self, tmp_path, monkeypatch):
        import audiobook_factory.chapter_pipeline as cp
        monkeypatch.setattr(cp, "_expand_chunks", lambda *a, **k: pytest.fail("split must not run"))
        with pytest.raises(ValueError, match="at most 400"):
            chunk_store.save_edit(_progress(tmp_path), 1, 0, "A.", "x" * 401, max_len=100, pause=0.3)

    def test_edits_read_from_a_progress_file_skip_oversized_and_non_string_text(self, caplog):
        entry = {"chunk_edits": {
            "0": {"original": "a", "text": "ok"},
            "1": {"original": "a", "text": "x" * 401},
            "2": {"original": "a", "text": 5},
        }}
        with caplog.at_level("WARNING"):
            assert chunk_store.edits_of(entry, 100) == {0: {"original": "a", "text": "ok"}}
        assert any("too long" in r.message for r in caplog.records)

    def test_drop_stale_edits_keeps_the_current_ones(self, tmp_path):
        path = _progress(tmp_path, {"chunk_edits": {
            "0": {"original": "a", "text": "A"}, "1": {"original": "b", "text": "B"},
        }})
        chunk_store.drop_stale_edits(path, 1, [1])
        assert list(read_progress_file(path)["chapters"][0]["chunk_edits"]) == ["0"]

    def test_redo_map_accepts_json_string_keys(self):
        assert chunk_store.normalize_redo({"2": [3, "1", 3], 4: [], "x": [1], 5: "junk"}) == {2: [1, 3], 4: [], 5: []}
        assert chunk_store.normalize_redo(None) == {}


class TestListChunks:

    def test_flagged_chunks_come_first_and_show_the_edit_and_audio(self, tmp_path):
        out = tmp_path / "Book"
        cache = out / ".temp_chunks" / "abm_ch001"
        cache.mkdir(parents=True)
        (cache / "chunk_ch_1_0.flac").write_bytes(b"x")
        entry = {
            "num": 1, "title": "One", "text": "ignored by the fake planner",
            "flagged_chunks": [{"chunk": 2, "reason": "too long"}],
            "chunk_edits": {"1": {"original": "Two.", "text": "Zwei."}, "9": {"original": "gone", "text": "x"}},
        }
        cfg = AudiobookConfig(output_dir=str(out))
        chunks = chunk_store.list_chunks(cfg, entry, planner=lambda c, ch: ["One.", "Two.", "Three."])
        assert [c.index for c in chunks] == [2, 0, 1]
        assert chunks[0].flag == "too long" and chunks[0].audio == ""
        assert chunks[1].audio.endswith("chunk_ch_1_0.flac")
        assert chunks[2].edited and chunks[2].text == "Zwei." and chunks[2].planned == "Two."


class TestFinishBook:

    def test_finish_deletes_only_the_chunk_folders(self, tmp_path):
        book = tmp_path / "Book"
        for name in ("abm_ch001", "abm_ch002"):
            (book / ".temp_chunks" / name).mkdir(parents=True)
            (book / ".temp_chunks" / name / "chunk_ch_1_0.flac").write_bytes(b"x")
        (book / ".temp_chunks" / "other").mkdir()
        for name in ("Book.mp3", "01 One.mp3", "generation_progress.json", "01 One.srt"):
            (book / name).write_bytes(b"keep")
        assert chunk_store.finish_book(str(book)) == 2
        assert sorted(os.listdir(book)) == [".temp_chunks", "01 One.mp3", "01 One.srt", "Book.mp3", "generation_progress.json"]
        assert os.listdir(book / ".temp_chunks") == ["other"]

    def test_finish_is_refused_while_the_book_runs(self, tmp_path):
        (tmp_path / ".temp_chunks" / "abm_ch001").mkdir(parents=True)
        with pytest.raises(chunk_store.EditRefused):
            chunk_store.finish_book(str(tmp_path), running=True)
        assert (tmp_path / ".temp_chunks" / "abm_ch001").exists()

    def test_finish_without_chunks_is_a_no_op(self, tmp_path):
        assert chunk_store.finish_book(str(tmp_path)) == 0


class TestArchiveWithAndWithoutChunks:

    @staticmethod
    def _book(root: Path) -> None:
        book = root / "Book"
        for num in (1, 2):
            (book / ".temp_chunks" / f"abm_ch00{num}").mkdir(parents=True)
            (book / ".temp_chunks" / f"abm_ch00{num}" / f"chunk_ch_{num}_0.flac").write_bytes(b"c")
        (book / "01 One.mp3").write_bytes(b"audio")
        (book / pa.PROGRESS_FILE_NAME).write_text(json.dumps({"chapters": [
            {"num": 1, "status": "completed", "chunk_edits": {"0": {"original": "a", "text": "b"}}},
            {"num": 2, "status": "pending"},
        ]}))

    def test_with_chunks_is_the_default_and_keeps_everything(self, tmp_path):
        self._book(tmp_path / "out")
        pa.pack(str(tmp_path / "out"), str(tmp_path / "a.zip"))
        names = set(zipfile.ZipFile(tmp_path / "a.zip").namelist())
        assert {"Book/.temp_chunks/abm_ch001/chunk_ch_1_0.flac", "Book/.temp_chunks/abm_ch002/chunk_ch_2_0.flac"} <= names

    def test_without_chunks_drops_finished_chapters_but_keeps_the_resume_cache(self, tmp_path):
        self._book(tmp_path / "out")
        pa.pack(str(tmp_path / "out"), str(tmp_path / "a.zip"), include_chunks=False)
        names = set(zipfile.ZipFile(tmp_path / "a.zip").namelist())
        assert "Book/.temp_chunks/abm_ch001/chunk_ch_1_0.flac" not in names
        assert "Book/.temp_chunks/abm_ch002/chunk_ch_2_0.flac" in names
        assert {"Book/01 One.mp3", "Book/generation_progress.json"} <= names

    @pytest.mark.parametrize("name", ["Kaggle", "Colab"])
    def test_save_cell_offers_with_and_without_chunks(self, name):
        nb = json.loads((_ROOT / "notebooks" / f"AudiobookMaker_{name}.ipynb").read_text(encoding="utf-8"))
        cell = next("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code" and "progress_archive.pack" in "".join(c["source"]))
        ast.parse(cell)
        assert 'SAVE_CHUNKS = "with chunks"' in cell and '"without chunks"' in cell and "include_chunks=" in cell
