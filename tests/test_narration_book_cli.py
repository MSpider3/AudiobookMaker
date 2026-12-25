"""Book script commands through the headless CLI without a TTS engine."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cli


class BookScriptCliTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.progress = self.root / "generation_progress.json"
        self.script = self.root / "review.jsonl"
        self.job = {
            "settings": {"output_dir": str(self.root / "out")},
            "chapters": [
                {"num": 0, "title": "Opening Credits", "text": "The book."},
                {
                    "num": 2, "title": "Two", "text": "Go now.",
                    "narration_cues": {"Go now.": ["", [[3, 6]]]},
                },
                {"num": 3, "title": "Three", "text": "Please wait."},
                {"num": 4, "title": "Closing Credits", "text": "This has been The book."},
            ],
        }
        self._save()

    def _save(self):
        self.progress.write_text(json.dumps(self.job), encoding="utf-8")

    def _main(self, *args):
        output = io.StringIO()
        with redirect_stdout(output):
            code = cli.main([str(self.progress), *map(str, args)])
        return code, output.getvalue()

    def test_export_respects_selection_and_preserves_cached_cues(self):
        code, output = self._main("--chapters", "2", "--export-narration-script", self.script)
        self.assertEqual(code, 0, output)
        original = self.script.read_text(encoding="utf-8")
        row = json.loads(original)
        self.assertEqual((row["chapter"], row["text"], row["emphasis"]), (2, "Go now.", [[3, 6]]))
        code, output = self._main("--export-narration-script", self.script)
        self.assertEqual(code, 1, output)
        self.assertEqual(self.script.read_text(encoding="utf-8"), original)
        self.assertFalse((self.root / "out").exists())

    def test_dry_run_accepts_reviewed_script_and_rejects_changed_source(self):
        code, output = self._main("--export-narration-script", self.script)
        self.assertEqual(code, 0, output)
        rows = [json.loads(line) for line in self.script.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([row["chapter"] for row in rows], [2, 3])
        code, output = self._main("--narration-script", self.script, "--chapters", "3", "--dry-run")
        self.assertEqual(code, 0, output)
        self.assertIn("narration_script: 2 rows", output)
        rows[0]["text"] = "Go later."
        self.script.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        code, output = self._main("--narration-script", self.script, "--dry-run")
        self.assertEqual(code, 1, output)
        self.assertFalse((self.root / "out").exists())

    def test_rejects_saved_script_path_and_allows_clearing_it(self):
        self.job["settings"]["narration_script"] = str(self.script)
        self._save()
        code, output = self._main("--dry-run")
        self.assertEqual(code, 1, output)
        self.assertIn("narration_script", output)
        code, output = self._main("--no-narration-script", "--dry-run")
        self.assertEqual(code, 0, output)

    def test_series_and_book_dictionaries_replace_the_saved_one(self):
        entry = dict(term="Auralis", rendering="aw RAL iss", locale="en", source="series",
                     approved=True, locked=False, confidence=1)
        files = [self.root / "series.json", self.root / "book.json"]
        files[0].write_text(json.dumps([entry]), encoding="utf-8")
        files[1].write_text(json.dumps([dict(entry, term="Nyra", source="book")]), encoding="utf-8")
        self.job["settings"]["narration_dictionary"] = [dict(entry, term="Old")]
        self._save()
        args = [part for path in files for part in ("--narration-dictionary", path)]
        gpu_pool = SimpleNamespace(GPUDetector=SimpleNamespace(detect_devices=lambda: ["cpu"]))
        with patch.dict("sys.modules", {"audiobook_factory.gpu_pool": gpu_pool}), \
             patch("cli._check_provider_installed"), patch("cli._generate", return_value=0) as generate:
            code, output = self._main(*args)
        self.assertEqual(code, 0, output)
        self.assertEqual([e["term"] for e in generate.call_args.args[0].narration_dictionary], ["Auralis", "Nyra"])

        files[1].write_text(json.dumps([dict(entry, approved="yes")]), encoding="utf-8")
        code, output = self._main("--dry-run", *args)
        self.assertEqual(code, 1, output)
        self.assertIn("requires a boolean approved", output)
        files[1].write_text("not json", encoding="utf-8")
        code, output = self._main("--dry-run", *args)
        self.assertEqual(code, 1, output)
        self.assertIn("book.json", output)

    def test_reports_invalid_jsonl_line(self):
        self.script.write_text("\n[]\n", encoding="utf-8")
        code, output = self._main("--narration-script", self.script, "--dry-run")
        self.assertEqual(code, 1, output)
        self.assertIn("line 2: expected a JSON object", output)

    def test_clearing_reviewed_script_reaches_pipeline(self):
        self.job["settings"]["narration_script"] = []
        self._save()
        gpu_pool = SimpleNamespace(GPUDetector=SimpleNamespace(detect_devices=lambda: ["cpu"]))
        with patch.dict("sys.modules", {"audiobook_factory.gpu_pool": gpu_pool}), \
             patch("cli._check_provider_installed"), \
             patch("cli._all_outputs_present", return_value=True), \
             patch("cli._generate", return_value=0) as generate:
            code, output = self._main("--no-narration-script")
        self.assertEqual(code, 0, output)
        self.assertIsNone(generate.call_args.args[0].narration_script)
