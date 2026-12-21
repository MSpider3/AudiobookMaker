"""Verify a paired rehearsal isolates delivery and never overwrites an earlier trial."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from audiobook_factory.narration_rehearsal import prepare


class RehearsalTests(unittest.TestCase):
    def test_only_style_differs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "scene.html"
            source.write_text("<p>“Wait,” he whispered.</p><hr><p>He ran.</p>", encoding="utf-8")
            trial = Path(tmp) / "trial"
            prepare(source, trial)
            with self.assertRaises(FileExistsError):
                prepare(source, trial)
            directed, neutral = [
                [json.loads(line) for line in (trial / name).read_text(encoding="utf-8").splitlines()]
                for name in ("directed.jsonl", "neutral.jsonl")
            ]
            self.assertEqual(directed[0]["style"], "soft")
            self.assertEqual(directed[0]["pause_after_ms"], 2000)
            self.assertEqual([dict(row, style="neutral") for row in directed], neutral)
