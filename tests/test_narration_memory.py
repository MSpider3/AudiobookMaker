"""Test chapter as-of continuity and conservative English attribution."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from audiobook_factory.narration_director import direct_rows, main
from audiobook_factory.narration_memory import (
    ChapterMemory,
    infer_speaker,
    series_memory,
)
from tests.test_narration_director import FakeModel, _row

_EMPTY: str = '{"annotations":[]}'


class NarrationMemoryTests(unittest.TestCase):
    """Cover book direction with no real model or audio provider."""

    def test_names_only_in_unambiguous_attributions(self) -> None:
        """Both attribution orders work, while pronouns and conflicts stay unlabeled."""
        for text, expected in [
            ("“Go,” Rosa whispered.", "Rosa"),
            ('"Wait," said Rosa Alton.', "Rosa Alton"),
            ("The Mask replied: ‘Soon.’", "The Mask"),
            ("“Go,” she said.", None),
            ("“Go,” Someone shouted.", None),
            ("“Go,” Rosa did not say.", None),
            ("Rosa said, “Go,” whispered Li.", None),
            ("“Go,” said Rosa. “Wait,” said Li.", None),
            ("“Rosa said to go.”", None),
            ("The report called it “go time.”", None),
        ]:
            with self.subTest(text=text):
                self.assertEqual(infer_speaker(text), expected)

    def test_book_rerun_keeps_reveal_out_of_earlier_prompts(self) -> None:
        """A chapter sees earlier names and reviewed preferences effective at that point."""
        rows = [
            dict(_row("“Away,” said The Mask."), chapter=1),
            dict(_row("“Here,” said Mara.", "dialogue"), chapter=2),
            dict(_row("“Stay,” said The Mask."), chapter=2),
        ]
        memory = ChapterMemory(
            aliases={2: {"The Mask": "Mara"}},
            preferences={2: {"Mara": "projected"}},
        )
        model = FakeModel([
            '{"annotations":[{"index":0,"style":"soft","speaker":"Mara"}]}',
            '{"annotations":[{"index":0,"style":"tense"}]}',
            _EMPTY,
        ])
        directed = list(direct_rows(rows, model, memory))
        self.assertEqual(directed[0]["speaker"], "The Mask")
        self.assertEqual(directed[0]["character_id"], "the mask")
        self.assertEqual(directed[1]["character_id"], "mara")
        self.assertEqual(directed[2]["character_id"], "mara")
        self.assertEqual(directed[2]["speaker"], "The Mask")
        self.assertEqual(model.prompts[1]["speaker_preferences"], {"Mara": "projected"})
        self.assertEqual(model.prompts[1]["known_speakers"], ["Mara"])
        self.assertEqual(model.prompts[1]["previous_rows"], [])
        self.assertEqual(model.prompts[2]["rows"][0]["speaker"], "Mara")
        self.assertEqual(model.prompts[2]["rows"][0]["style"], "projected")
        self.assertEqual(directed[2]["style"], "projected")

        later_observations = memory.chapters[2].copy()
        rerun = FakeModel([_EMPTY])
        restored = list(direct_rows(rows[:1], rerun, memory))
        self.assertEqual(restored[0]["character_id"], "the mask")
        self.assertEqual(rerun.prompts[0]["speaker_preferences"], {})
        self.assertNotIn("Mara", json.dumps(rerun.prompts))
        self.assertNotIn("Here", json.dumps(rerun.prompts))
        self.assertEqual(memory.chapters[2], later_observations)

        later_rerun = FakeModel([_EMPTY, _EMPTY])
        list(direct_rows(rows[1:], later_rerun, memory))
        self.assertEqual(later_rerun.prompts[0]["speaker_preferences"], {"Mara": "projected"})

    def test_notes_enter_only_their_reviewed_chapter_or_scene(self) -> None:
        """An extra pause cannot make later notes visible before their row anchor."""
        rows = [
            dict(_row("“No news.”"), chapter=1, id="1:earlier"),
            dict(_row("“Are you sure?”"), chapter=2, id="2:opening", pause_after_ms=2000),
            dict(_row("“Perhaps.”"), chapter=2, id="2:added-break", pause_after_ms=2000),
            dict(_row("“Now, listen.”"), chapter=2, id="2:reveal", locked=True),
            dict(_row("“Go on.”"), chapter=2, id="2:reaction", pause_after_ms=2000),
            dict(_row("“Until dawn.”"), chapter=2, id="2:next"),
            dict(_row("“Good morning.”"), chapter=3, id="3:morning"),
        ]
        chapter_note = "The two speakers are whispering in the library."
        scene_note = "The council is missing."
        data = {"notes": {"2": {"chapter": [chapter_note], "2:reveal": [scene_note]}}}
        memory = ChapterMemory.from_dict(data)
        self.assertEqual(json.loads(json.dumps(memory.to_dict()))["notes"], data["notes"])
        model = FakeModel([_EMPTY] * 6)
        self.assertEqual(list(direct_rows(rows, model, memory)), rows)
        self.assertEqual([prompt.get("story_notes") for prompt in model.prompts], [
            None, [chapter_note], [chapter_note], [chapter_note, scene_note], [chapter_note], None,
        ])
        rerun = FakeModel([_EMPTY])
        list(direct_rows(rows[:1], rerun, memory))
        self.assertNotIn("story_notes", rerun.prompts[0])

    def test_observed_delivery_never_becomes_a_book_default(self) -> None:
        """A scene performance stays out of approved preferences on both runs."""
        rows = [
            dict(_row("“Behind you,” Rosa said."), chapter=1, pause_after_ms=2000),
            dict(_row("“All clear,” Rosa said."), chapter=1),
            dict(_row("“Good morning,” Rosa said."), chapter=2),
        ]
        memory = ChapterMemory()
        model = FakeModel([
            '{"annotations":[{"index":0,"style":"projected"}]}', _EMPTY, _EMPTY,
        ])
        directed = list(direct_rows(rows, model, memory))
        self.assertEqual([row["style"] for row in directed], ["projected", "neutral", "neutral"])
        self.assertEqual(model.prompts[1]["previous_rows"], [])
        self.assertEqual(model.prompts[2]["known_speakers"], ["Rosa"])
        self.assertTrue(all(prompt["speaker_preferences"] == {} for prompt in model.prompts))
        self.assertEqual(list(direct_rows(rows, None, memory)), [
            dict(row, character_id="rosa", speaker="Rosa") for row in rows
        ])

    def test_preserves_manual_direction_and_resets_scene_context(self) -> None:
        """Preserve edits and give no automatic identity to ambiguous dialogue."""
        rows = [
            dict(_row("“Go,” Rosa said."), chapter=1, speaker="Editor Name",
                 style="soft", takes=2, spoken_text="Go, Rosa said."),
            dict(_row("“Now,” Rosa whispered."), chapter=1, locked=True,
                 speaker="", pause_after_ms=2000),
            dict(_row("“Maybe.”"), chapter=1),
        ]
        model = FakeModel([
            '{"annotations":[{"index":0,"style":"neutral","speaker":"Editor Name"}]}',
        ])
        result = list(direct_rows(rows, model, ChapterMemory()))
        self.assertEqual(result[0], dict(rows[0], character_id="editor name"))
        self.assertEqual(result[1:], rows[1:])
        self.assertEqual(len(model.prompts), 1)
        self.assertEqual(model.prompts[0]["previous_rows"], [])

    def test_cli_restores_book_snapshots_from_disk(self) -> None:
        """A fresh CLI process reads scoped memory and closes the model."""
        module = ModuleType("llama_cpp")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            source, output, memory = (path / name for name in ("book.jsonl", "out.jsonl", "cast.json"))
            memory.write_text('{"aliases":{"2":{"The Mask":"Mara"}}}', encoding="utf-8")
            (path / "local.gguf").write_bytes(b"model")
            args = ["director", str(source), str(output), "--model", str(path / "local.gguf"),
                    "--memory", str(memory)]
            first = dict(_row("“Away,” said The Mask."), chapter=1)
            second = dict(_row("“Here,” said Mara."), chapter=2)
            with patch.dict(sys.modules, {"llama_cpp": module}), patch.object(sys, "argv", args):
                for rows in ((first, second), (first,)):
                    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
                    model = FakeModel([_EMPTY] * len(rows))
                    with patch.object(module, "Llama", create=True, return_value=model):
                        main()
                    self.assertTrue(model.closed)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["speaker"], "The Mask")
            self.assertEqual(json.loads(memory.read_text(encoding="utf-8"))["chapters"], {
                "1": {"The Mask": "neutral"}, "2": {"Mara": "neutral"},
            })
            self.assertNotIn("Mara", json.dumps(model.prompts))

    def test_legacy_batches_stop_at_scene_boundaries(self) -> None:
        """A larger legacy batch keeps each scene's history within that scene."""
        rows = [dict(_row("“Away.”"), pause_after_ms=2000), _row("“Here.”")]
        model = FakeModel([_EMPTY, _EMPTY])
        self.assertEqual(list(direct_rows(rows, model, batch_size=8)), rows)
        self.assertEqual([len(prompt["rows"]) for prompt in model.prompts], [1, 1])
        self.assertEqual(model.prompts[1]["previous_rows"], [])

    def test_rules_cli_uses_reviewed_baseline_for_unlocked_identified_dialogue(self) -> None:
        """The CPU path preserves explicit cues and edits without importing llama_cpp."""
        rows = [
            dict(_row("“Away,” said The Mask."), chapter=1),
            dict(_row("“Here,” said The Mask."), chapter=2),
            dict(_row("“Wake up,” shouted Mara."), chapter=2, style="projected"),
            dict(_row("“Stay,” said Mara."), chapter=2, style="tense"),
            dict(_row("“Locked,” said Mara."), chapter=2, locked=True),
            dict(_row("“Wait,” she said."), chapter=2),
        ]
        data = {
            "chapters": {"1": {"The Mask": "tense"}},
            "aliases": {"2": {"The Mask": "Mara"}},
            "preferences": {"2": {"Mara": "soft"}},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            source, output, memory = (path / name for name in ("source", "out", "memory"))
            source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            memory.write_text(json.dumps(data), encoding="utf-8")
            args = ["director", str(source), str(output), "--rules", "--memory", str(memory)]
            with patch.dict(sys.modules, {"llama_cpp": None}), patch.object(sys, "argv", args):
                main()
            directed = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            saved = json.loads(memory.read_text(encoding="utf-8"))
        self.assertEqual(directed, [
            dict(rows[0], speaker="The Mask", character_id="the mask"),
            dict(rows[1], speaker="The Mask", character_id="mara", style="soft"),
            dict(rows[2], speaker="Mara", character_id="mara"),
            dict(rows[3], speaker="Mara", character_id="mara"),
            *rows[4:],
        ])
        self.assertEqual(saved["preferences"], data["preferences"])
        self.assertEqual(saved["aliases"], data["aliases"])

    def test_refuses_unanchored_or_invalid_memory(self) -> None:
        """A flat memory of unknown age cannot enter a chapter prompt."""
        model = FakeModel([])
        with self.assertRaisesRegex(ValueError, "ChapterMemory"):
            list(direct_rows([dict(_row("Hello."), chapter=1)], model, {"Mara": "tense"}))
        with self.assertRaisesRegex(ValueError, "positive chapter"):
            list(direct_rows([dict(_row("Hello."), chapter=True)], model))
        with self.assertRaisesRegex(ValueError, "circular alias"):
            ChapterMemory(aliases={1: {"A": "B", "B": "A"}}).before(1)
        for scopes in (
            {"2:other-chapter": ["Spoiler"]},
            {"chapter": [""]},
            {"chapter": ["x" * 241]},
            {"chapter": ["text"] * 5},
        ):
            with self.subTest(scopes=scopes), self.assertRaisesRegex(ValueError, "story note"):
                ChapterMemory.from_dict({"notes": {"1": scopes}})
        self.assertEqual(model.prompts, [])

    def test_sentence_openers_are_not_part_of_a_name(self) -> None:
        for text, expected in [
            ("Then Alice said, “Go.”", "Alice"),
            ("When Tom said, “Go.”", "Tom"),
            ("Finally Margaret said, “Go.”", "Margaret"),
            ("Yet Margaret said, “Go.”", "Margaret"),
            ("And then Alice said, “Go.”", "Alice"),
            ("Then she said, “Go.”", None),
            ("Then He said, “Go.”", None),
        ]:
            with self.subTest(text=text):
                self.assertEqual(infer_speaker(text), expected)

    def test_titles_and_known_the_names_are_attributed(self) -> None:
        for text, expected in [
            ("“Go,” Mr. Hale said.", "Mr. Hale"),
            ("Mrs. Dalloway said, “Go.”", "Mrs. Dalloway"),
            ("“Go,” said Dr. Ray.", "Dr. Ray"),
            ("“Go,” the Captain said.", None),
        ]:
            with self.subTest(text=text):
                self.assertEqual(infer_speaker(text), expected)
        self.assertEqual(infer_speaker("“Go,” the Captain said.", {"captain"}), "Captain")
        self.assertEqual(infer_speaker("“Go,” said the Captain.", {"the captain"}), "the Captain")
        rows = [dict(_row("“Go,” the Captain said."), chapter=1)]
        memory = ChapterMemory(aliases={1: {"the Captain": "Ahab"}})
        self.assertEqual(list(direct_rows(rows, None, memory))[0]["character_id"], "ahab")
        legacy = list(direct_rows([_row("“Go,” the Captain said.")], None, {"Captain": "soft"}))
        self.assertEqual(legacy[0]["speaker"], "Captain")

    def test_locked_rows_are_left_untouched(self) -> None:
        rows = [
            dict(_row("“Go.”"), chapter=1, locked=True, character_id="ahab"),
            dict(_row("“Go.”"), chapter=1, locked=True, speaker="Rosa", character_id="manual"),
            dict(_row("“Go.”"), chapter=1, locked=True, speaker="Rosa"),
        ]
        self.assertEqual(list(direct_rows(rows, None, ChapterMemory())), rows)


class SeriesMemoryTests(unittest.TestCase):
    """One JSON file carries characters from earlier volumes to later ones."""

    def _run(self, path: Path, rows: list[dict[str, object]], *extra: str,
             model: FakeModel | None = None) -> list[dict[str, object]]:
        source, output = path / "book.jsonl", path / "out.jsonl"
        source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        (path / "local.gguf").write_bytes(b"model")
        mode = ["--rules"] if model is None else ["--model", str(path / "local.gguf")]
        module = ModuleType("llama_cpp")
        with patch.dict(sys.modules, {"llama_cpp": module}), \
                patch.object(module, "Llama", create=True, return_value=model), \
                patch.object(sys, "argv", ["director", str(source), str(output), *mode, *extra]), \
                redirect_stderr(io.StringIO()):
            main()
        return [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

    def test_later_volumes_never_leak_and_are_preserved(self) -> None:
        earlier = {
            "aliases": {"3": {"The Mask": "Mara"}}, "preferences": {"3": {"Mara": "soft"}},
            "chapters": {"2": {"Ivo": "tense"}}, "notes": {"1": {"chapter": ["Old note."]}},
        }
        later = {
            "aliases": {"1": {"The Mask": "Queen"}}, "preferences": {"1": {"Queen": "angry"}},
            "chapters": {"1": {"Zed": "tense"}}, "notes": {"1": {"chapter": ["Spoiler note."]}},
        }
        rows = [dict(_row("“Away,” said The Mask."), chapter=1), dict(_row("“Go,” said Ivo."), chapter=1)]
        results = []
        for volumes in ({"1": earlier, "3": later}, {"1": earlier}):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory)
                series = path / "series.json"
                series.write_text(json.dumps({"volumes": volumes}), encoding="utf-8")
                model = FakeModel([_EMPTY])
                directed = self._run(path, rows, "--series", str(series), "--volume", "2", model=model)
                saved = json.loads(series.read_text(encoding="utf-8"))["volumes"]
                results.append((directed, model.prompts, saved["2"]))
                self.assertEqual({key: saved[key] for key in volumes}, volumes)
        self.assertEqual(results[0], results[1])
        directed, prompts, own = results[0]
        self.assertEqual([row["character_id"] for row in directed], ["mara", "ivo"])
        self.assertEqual(directed[0]["style"], "soft")
        self.assertEqual(prompts[0]["speaker_preferences"], {"Mara": "soft"})
        self.assertEqual(prompts[0]["known_speakers"], ["Ivo"])
        self.assertNotIn("note", json.dumps(prompts))
        self.assertEqual(own, {"chapters": {"1": {"The Mask": "soft", "Ivo": "neutral"}}, "aliases": {}})

    def test_alias_keeps_the_character_id_and_own_volume_wins(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            series = path / "series.json"
            flags = ("--series", str(series), "--volume")
            first = self._run(path, [dict(_row("“Go,” said the Captain."), chapter=1)], *flags, "1")
            self.assertNotIn("character_id", first[0])
            data = json.loads(series.read_text(encoding="utf-8"))
            data["volumes"]["1"]["aliases"] = {"1": {"the Captain": "Ada"}}
            data["volumes"]["1"]["preferences"] = {"1": {"Ada": "soft"}}
            series.write_text(json.dumps(data), encoding="utf-8")
            rows = [dict(_row("“Go,” said the Captain."), chapter=1)]
            second = self._run(path, rows, *flags, "2")
            self.assertEqual((second[0]["character_id"], second[0]["style"]), ("ada", "soft"))
            data = json.loads(series.read_text(encoding="utf-8"))
            data["volumes"]["2"].update(aliases={"1": {"The Captain": "Bea"}}, preferences={"1": {"Bea": "tense"}})
            series.write_text(json.dumps(data), encoding="utf-8")
            own = self._run(path, rows, *flags, "2")
            self.assertEqual((own[0]["character_id"], own[0]["style"]), ("bea", "tense"))
            saved = json.loads(series.read_text(encoding="utf-8"))["volumes"]
            self.assertEqual(saved["1"], data["volumes"]["1"])
            self.assertEqual(set(saved["2"]["aliases"]), {"1"})
            self.assertEqual(set(saved["2"]["preferences"]), {"1"})
            self.assertEqual(set(saved["2"]["chapters"]), {"1"})

    def test_a_repointed_alias_leaves_earlier_preferences_with_their_character(self) -> None:
        def volume(name: str, style: str) -> dict[str, object]:
            return {"aliases": {"1": {"the Captain": name}}, "preferences": {"1": {"the Captain": style}}}

        data = {"volumes": {"1": volume("Ada", "soft"), "2": volume("Bea", "tense")}}
        preferences, aliases = series_memory(data, 3).before(1)
        self.assertEqual(preferences, {"Ada": "soft", "Bea": "tense"})
        self.assertEqual(aliases["the captain"], "Bea")

    def test_circular_aliases_across_volumes_are_refused(self) -> None:
        data = {"volumes": {"1": {"aliases": {"1": {"A": "B"}}}, "2": {"aliases": {"1": {"B": "A"}}}}}
        with self.assertRaisesRegex(ValueError, "circular alias"):
            series_memory(data, 2).before(1)

    def test_refuses_invalid_series_files_and_options(self) -> None:
        rows = [dict(_row("“Go,” said Rosa."), chapter=1)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            series = path / "series.json"
            flags = ["--series", str(series), "--volume", "1"]
            for content in (
                "not json", "[]", "{}", '{"volumes":[]}', '{"volumes":{},"extra":1}',
                '{"volumes":{"0":{}}}', '{"volumes":{"01":{}}}', '{"volumes":{"1":[]}}',
                '{"volumes":{"9":{"notes":[]}}}', '{"volumes":{"9":{"chapters":{"1":{"A":"loud"}}}}}',
            ):
                series.write_text(content, encoding="utf-8")
                with self.subTest(content=content), self.assertRaises(SystemExit):
                    self._run(path, rows, *flags)
                self.assertEqual(series.read_text(encoding="utf-8"), content)
            series.unlink()
            for extra in (
                flags[:2], flags[2:], [*flags[:3], "0"], [*flags, "--memory", str(path / "cast.json")],
                ["--series", str(path / "book.jsonl"), "--volume", "1"],
            ):
                with self.subTest(extra=extra), self.assertRaises(SystemExit):
                    self._run(path, rows, *extra)
            with self.assertRaises(SystemExit):
                self._run(path, [_row("“Go,” said Rosa.")], *flags)
            self.assertFalse(series.exists())


if __name__ == "__main__":
    unittest.main()
