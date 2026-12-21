"""Exercise the command from HTML to a WAV without a GPU."""
from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from audiobook_factory.narration_render import main, read_script


class SessionTests(unittest.TestCase):
    def test_scene_and_cache(self) -> None:
        try:
            import numpy as np
            import soundfile as sf
        except ImportError:
            self.skipTest("requires numpy and soundfile")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, settings, script, wav = (root / name for name in
                                             ("ch.html", "settings.json", "ch.jsonl", "ch.wav"))
            source.write_text("<p>Take the <em>lead</em>.</p><hr><p>Listen.</p>", encoding="utf-8")
            settings.write_text('{"settings":{"config_version":8}}')
            rows = read_script(source)
            rows[0].update(spoken_text="Take the leed.", takes=2)
            script.write_text("".join(json.dumps(row) + "\n" for row in rows))
            buf = io.BytesIO()
            sf.write(buf, np.full(800, 0.1), 8000, format="WAV")
            args = ["render", str(source), str(settings), str(wav), "--script", str(script)]
            with patch.object(sys, "argv", args), patch(
                "audiobook_factory.narration_render._synthesize", return_value=buf.getvalue()
            ) as synth:
                main()
                main()
                self.assertEqual([call.args[0] for call in synth.call_args_list],
                                 ["Take the leed.", "Take the leed.", "Listen."])
            self.assertEqual(sf.info(wav).frames, 17600)
            report = json.loads((root / "ch.takes" / "report.json").read_text())
            self.assertEqual(len(report[0]["candidates"]), 2)
            self.assertEqual(report[0]["pause_after_ms"], 2000)
