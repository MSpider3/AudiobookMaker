"""Synthetic clip coverage for the narration quality and listening tools."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
import wave
from pathlib import Path

from audiobook_factory.narration_quality import continuity, inspect_clip, make_blind_pair


@unittest.skipUnless(
    importlib.util.find_spec("numpy") and importlib.util.find_spec("soundfile"),
    "numpy and soundfile are required for clip analysis",
)
class ClipAnalysisTests(unittest.TestCase):
    def test_measures_clean_tone(self) -> None:
        import numpy as np
        import soundfile

        rate = 16000
        tone = 0.2 * np.sin(2 * np.pi * 200 * np.arange(rate) / rate)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "clean.wav"
            soundfile.write(path, tone, rate)
            report = inspect_clip(path)
        self.assertEqual(report["flags"], [])
        self.assertEqual(report["duration"], 1)
        self.assertAlmostEqual(report["rms_db"], -17, places=1)
        self.assertAlmostEqual(report["pitch_hz"], 200, delta=3)
        json.dumps(report, allow_nan=False)

    def test_flags_silent_and_clipped_audio(self) -> None:
        import numpy as np
        import soundfile

        rate = 8000
        tone = np.sin(2 * np.pi * 200 * np.arange(rate) / rate)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "clip.wav"
            soundfile.write(path, np.zeros(rate), rate)
            silent = inspect_clip(path)
            soundfile.write(path, np.clip(1.5 * tone, -1, 1), rate)
            clipped = inspect_clip(path)
        self.assertIn("silent", silent["flags"])
        self.assertIsNone(silent["pitch_hz"])
        self.assertIn("clipping", clipped["flags"])

    def test_handles_unreadable_and_nonfinite_audio(self) -> None:
        import numpy as np
        import soundfile

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "clip.wav"
            path.write_bytes(b"unreadable")
            self.assertEqual(inspect_clip(path)["flags"], ["unreadable_audio"])
            soundfile.write(path, np.array([0, np.nan]), 8000, subtype="FLOAT")
            report = inspect_clip(path)
        self.assertEqual(report["flags"], ["nonfinite_audio"])
        json.dumps(report, allow_nan=False)


class ContinuityTests(unittest.TestCase):
    def test_uses_chapter_median_and_preserves_clip_flags(self) -> None:
        reports = [
            {"flags": [], "duration": 1.0, "rms_db": -16.0, "pitch_hz": 195.0},
            {"flags": [], "duration": 1.0, "rms_db": -17.0, "pitch_hz": 205.0},
            {"flags": [], "duration": 1.0, "rms_db": -30.0, "pitch_hz": 90.0},
            {"flags": ["clipping"], "duration": 1.0, "rms_db": -2.0, "pitch_hz": 300.0},
        ]
        for _ in range(2):
            continuity(reports)
        self.assertEqual(
            [report["flags"] for report in reports],
            [[], [], ["level_outlier", "pitch_outlier"], ["clipping"]],
        )

    def test_two_measurements_do_not_establish_a_baseline(self) -> None:
        reports = [
            {"flags": [], "duration": 1.0, "rms_db": -16.0, "pitch_hz": 195.0},
            {"flags": [], "duration": 1.0, "rms_db": -35.0, "pitch_hz": None},
        ]
        continuity(reports)
        self.assertEqual([report["flags"] for report in reports], [[], []])


class BlindPairTests(unittest.TestCase):
    def test_copies_a_and_b_and_records_the_mapping_outside(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first, second = root / "first.wav", root / "second.wav"
            for source, frames in ((first, b"\x00\x00"), (second, b"\x99\x99")):
                with wave.open(str(source), "wb") as stream:
                    stream.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
                    stream.writeframes(frames)

            listening = root / "listening"
            key = root / "key.json"
            make_blind_pair(first, second, listening, key)
            mapping = json.loads(key.read_text())
            self.assertEqual(set(mapping.values()), {str(first), str(second)})
            self.assertEqual(set(path.name for path in listening.iterdir()), {"A.wav", "B.wav"})
            for name, source in mapping.items():
                self.assertEqual((listening / name).read_bytes(), Path(source).read_bytes())


if __name__ == "__main__":
    unittest.main()
