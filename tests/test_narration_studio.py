"""CPU-only coverage for streaming chapter audio assembly."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import numpy as np
    import soundfile as sf
except ImportError:
    np = sf = None

if sf is not None:
    from audiobook_factory.narration_studio import assemble


@unittest.skipUnless(sf is not None, "requires NumPy and soundfile")
class NarrationStudioTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.output = self.root / "chapter.wav"
        self.rate = 8_000

    def clip(self, name: str, data: np.ndarray, rate: int | None = None) -> Path:
        path = self.root / f"{name}.wav"
        sf.write(path, data, rate or self.rate, subtype="FLOAT")
        return path

    def test_credits_both_edges_and_preserves_clips(self) -> None:
        first = np.r_[np.full(800, 0.2), np.zeros(160)]
        second = np.r_[np.zeros(80), np.full(800, -0.2), np.zeros(80)]
        clips = [(self.clip("first", first), 50), (self.clip("second", second), 8)]

        assemble(clips, self.output)

        result, rate = sf.read(self.output)
        self.assertEqual(rate, self.rate)
        np.testing.assert_allclose(result, np.r_[first, np.zeros(160), second])

    def test_room_tone_loops_at_a_low_level_in_stereo_gap(self) -> None:
        spoken = np.full((160, 2), 0.25)
        clip = self.clip("stereo", spoken)
        tone = self.clip("room", np.array([0.4, -0.4, 0.2, -0.2]))
        assemble([(clip, 2), (clip, 0)], self.output, room_tone=tone)

        result, _ = sf.read(self.output)
        gap = result[160:-160, :]
        self.assertEqual(gap.shape, (16, 2))
        self.assertGreater(np.max(np.abs(gap)), 0)
        self.assertLess(np.max(np.abs(gap)), 0.001)
        np.testing.assert_allclose(gap[:, 0], gap[:, 1])
        np.testing.assert_allclose(gap[:4], gap[4:8])
        np.testing.assert_allclose(result[:160], spoken)
        np.testing.assert_allclose(result[-160:], spoken)

    def test_invalid_inputs_preserve_existing_output(self) -> None:
        self.output.write_bytes(b"existing chapter")
        valid = self.clip("valid", np.full(800, 0.25))
        wrong_rate = self.clip("wrong-rate", np.full(800, 0.25), 16_000)
        wrong_channels = self.clip("wrong-channels", np.full((800, 2), 0.25))
        nonfinite = self.clip("nonfinite", np.array([np.nan]))
        empty = self.clip("empty", np.empty(0))
        cases = [[], [(valid, -1)], [(valid, True)], [(valid, 0), (wrong_rate, 0)],
                 [(valid, 0), (wrong_channels, 0)], [(nonfinite, 0)], [(empty, 0)]]
        for clips in cases:
            with self.subTest(clips=clips):
                with self.assertRaises(ValueError):
                    assemble(clips, self.output)
                self.assertEqual(self.output.read_bytes(), b"existing chapter")
        with self.assertRaises(ValueError):
            assemble([(valid, 10)], self.output, room_tone=wrong_rate)
        self.assertEqual(self.output.read_bytes(), b"existing chapter")
        self.assertFalse(list(self.root.glob(".narration-*")))

    def test_failed_master_preserves_existing_output(self) -> None:
        self.output.write_bytes(b"existing chapter")
        clip = self.clip("voice", np.full(800, 0.25))
        with patch("audiobook_factory.narration_studio.subprocess.run",
                   side_effect=subprocess.CalledProcessError(1, "ffmpeg")):
            with self.assertRaises(subprocess.CalledProcessError):
                assemble([(clip, 0)], self.output, master=True)
        self.assertEqual(self.output.read_bytes(), b"existing chapter")
        self.assertFalse(list(self.root.glob(".narration-*")))

    @unittest.skipUnless(shutil.which("ffmpeg"), "requires FFmpeg")
    def test_master_produces_a_playable_wav_at_the_input_sample_rate(self) -> None:
        frames = self.rate * 3
        voice = 0.05 * np.sin(2 * np.pi * 440 * np.arange(frames) / self.rate)
        clip = self.clip("voice", voice)

        assemble([(clip, 0)], self.output, master=True)

        mastered, rate = sf.read(self.output)
        self.assertEqual(rate, self.rate)
        self.assertEqual(len(mastered), frames)
        self.assertGreater(np.max(np.abs(mastered)), np.max(np.abs(voice)))
