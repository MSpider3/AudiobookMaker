from __future__ import annotations

import io
import json
import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

from audiobook_factory.narration_delivery import current_directions, qwen_instructions
from audiobook_factory.narration_plan import plan_file
from audiobook_factory.narration_render import read_script, render


class NarrationRenderTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "book.txt"
        self.source.write_text("Saoirse opened the door.\n\nWind rushed in.", encoding="utf-8")
        self.script = self.root / "script.jsonl"
        self.work = self.root / "work"
        self.calls = []
        self.directions = []

    def write_script(self, rows):
        self.script.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )

    def synth(self, text, config):
        self.calls.append((text, config))
        self.directions.extend(qwen_instructions([text], "Default direction."))
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            audio.writeframes(len(self.calls).to_bytes(2, "little") * 160)
        return buffer.getvalue()

    def inspect(self, path):
        with wave.open(str(path), "rb") as audio:
            self.assertEqual(audio.getnframes(), 160)
        return {"flags": ["review"]}

    def render_rows(self, rows, *, palette=None):
        return render(rows, {}, self.work, palette=palette, synth=self.synth, inspect=self.inspect)

    def test_script_accepts_performance_edits_and_preserves_source(self):
        rows = plan_file(self.source)
        edits = dict(
            style="soft", pause_after_ms=950, speaker="Narrator",
            spoken_text="Seer-sha opened the door.", takes=2, take=2,
        )
        self.write_script([dict(rows[0], **edits), rows[1]])

        edited = read_script(self.source, self.script)

        self.assertEqual([row["text"] for row in edited], [row["text"] for row in rows])
        self.assertEqual({name: edited[0][name] for name in edits}, edits)
        self.render_rows(edited)
        self.assertCountEqual(
            [text for text, _ in self.calls], [edits["spoken_text"]] * 2 + [rows[1]["text"]]
        )

    def test_stress_is_passed_on_only_to_an_engine_that_has_it(self):
        row = dict(plan_file(self.source)[0], emphasis=[[15, 18]])
        directed = {"dialogue_delivery": "directed"}
        qwen = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
        for number, (engine, model, options, expected) in enumerate((
            ("fish", "", directed, ("neutral", ["the"])), ("fish", "", {}, "neutral"),
            ("qwen", qwen, directed, "neutral"),
        )):
            seen = []

            def synth(text, config):
                seen.append(current_directions())
                return self.synth(text, config)

            settings = {"tts_provider_name": engine, "tts_model_name": model, "tts_options": options}
            render([row], settings, self.work / str(number), synth=synth, inspect=self.inspect)
            self.assertEqual(seen, [expected], engine)

    def test_script_rejects_changes_to_source_identity_or_order(self):
        first, second = plan_file(self.source)
        invalid_scripts = [
            [first],
            [second, first],
            [dict(first, id="invented"), second],
            [dict(first, text="A different sentence."), second],
        ]
        for rows in invalid_scripts:
            with self.subTest(rows=rows):
                self.write_script(rows)
                with self.assertRaises(ValueError):
                    read_script(self.source, self.script)

    def test_dictionary_edit_keeps_explicit_pronunciation_and_unaffected_cache(self):
        first, second = plan_file(self.source)
        rows = [first, dict(second, spoken_text="I will lead.")]
        entry = dict(term="Saoirse", rendering="Seer-sha", source="book", locale="en",
                     confidence=1, approved=True, locked=False)
        for spelling in ("Seer-sha", "Sur-sha"):
            entry["rendering"] = spelling
            render(rows, {"narration_dictionary": [entry]}, self.work, synth=self.synth, inspect=self.inspect)
        self.assertEqual([text for text, _ in self.calls], [
            "Seer-sha opened the door.", "I will lead.", "Sur-sha opened the door.",
        ])

    def test_script_rejects_invalid_performance_edits(self):
        first, second = plan_file(self.source)
        invalid_edits = [
            {"style": "unsupported"},
            {"pause_after_ms": -1},
            {"pause_after_ms": 10001},
            {"pause_after_ms": True},
            {"spoken_text": " "},
            {"takes": 0},
            {"takes": 4},
            {"takes": 2, "take": 3},
        ]
        for edits in invalid_edits:
            with self.subTest(edits=edits):
                self.write_script([dict(first, **edits), second])
                with self.assertRaises(ValueError):
                    read_script(self.source, self.script)

    def test_pause_edits_reuse_audio_and_style_edits_rerender_one_row(self):
        first, second = read_script(self.source)
        initial = self.render_rows([first, second])
        self.assertEqual([row["flags"] for row in initial], [["review"], ["review"]])
        for row in initial:
            self.assertTrue(Path(row["path"]).is_file())
        self.calls.clear()

        pause_edit = dict(first, pause_after_ms=900)
        paused = self.render_rows([pause_edit, second])
        self.assertEqual(self.calls, [])
        self.assertEqual([row["path"] for row in paused], [row["path"] for row in initial])

        changed = self.render_rows([dict(pause_edit, style="tense"), second])
        self.assertEqual([text for text, _ in self.calls], [first["text"]])
        self.assertEqual(changed[1]["path"], initial[1]["path"])

    def test_take_selection_reuses_cached_options(self):
        first, second = read_script(self.source)
        take_one = dict(first, takes=3, take=1)
        original = self.render_rows([take_one, second])
        self.assertEqual(len(self.calls), 4)
        original_audio = Path(original[0]["path"]).read_bytes()
        self.calls.clear()

        alternate = self.render_rows([dict(take_one, take=3), second])
        self.assertEqual(self.calls, [])
        self.assertNotEqual(Path(alternate[0]["path"]).read_bytes(), original_audio)
        self.assertEqual(alternate[1]["path"], original[1]["path"])

    def test_fixed_seed_retakes_and_reference_changes(self):
        first, _ = read_script(self.source)
        palette = self.root / "palette"
        palette.mkdir()
        (palette / "neutral.wav").write_bytes(b"reference")
        transcript = palette / "neutral.wav.txt"
        transcript.write_text("Hello")
        for words in ("Hello", "Goodbye"):
            transcript.write_text(words)
            self.calls.clear()
            render([dict(first, takes=2)], {"seed": 19}, self.work, palette=palette,
                   synth=self.synth, inspect=self.inspect)
            self.assertEqual([(config.seed, config.voice_transcript) for _, config in self.calls],
                             [(19, words), (1019, words)])

    def test_missing_style_uses_neutral_palette_reference(self):
        first, _ = read_script(self.source)
        palette = self.root / "palette"
        palette.mkdir()
        neutral_wav = palette / "neutral.wav"
        neutral_wav.write_bytes(self.synth("reference", {}))
        (palette / "neutral.txt").write_text("Reference transcript.", encoding="utf-8")
        self.calls.clear()

        self.render_rows([dict(first, style="soft")], palette=palette)

        (_, config), = self.calls
        self.assertEqual(Path(config.voice_file), neutral_wav)
        self.assertEqual(config.voice_transcript, "Reference transcript.")

    def test_explicit_neutral_overrides_inferred_dialogue_style(self):
        self.source.write_text('“Stay here,” she whispered.', encoding="utf-8")
        inferred, = read_script(self.source)
        self.assertEqual(inferred["style"], "soft")
        self.write_script([dict(inferred, style="neutral")])

        self.render_rows(read_script(self.source, self.script))

        self.assertEqual(self.directions, ["Default direction."])


if __name__ == "__main__":
    unittest.main()
