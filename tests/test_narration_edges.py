"""Tests for robust silence-edge detection in narration audio."""

import unittest

import numpy as np

from audiobook_factory.narration_edges import edge_padding


class EdgePaddingTests(unittest.TestCase):
    def test_long_silent_start_uses_opposite_edge_as_activity_check(self):
        samples = np.r_[np.zeros(80), np.ones(100)]
        self.assertEqual(edge_padding(samples, 100), (50, 0))

    def test_empty_audio_returns_zero_padding(self):
        self.assertEqual(edge_padding(np.array([], dtype=np.float32), 10), (0, 0))

    def test_all_silent_audio_returns_zero_padding(self):
        samples = np.zeros(20, dtype=np.float32)
        self.assertEqual(edge_padding(samples, 10), (0, 0))

    def test_counts_leading_and_trailing_near_silence(self):
        # Values at the threshold are still near-silent; values above it are active.
        samples = np.array([0, 1e-5, 2e-5, 0.2, -0.4, 1e-5, 0], dtype=np.float32)
        self.assertEqual(edge_padding(samples, 100), (2, 2))

    def test_caps_each_edge_at_half_a_second(self):
        samples = np.concatenate((np.zeros(55), np.ones(100), np.zeros(54)))
        self.assertEqual(edge_padding(samples, 100), (50, 50))

    def test_quiet_breath_above_threshold_is_preserved(self):
        samples = np.array([0, 0, 1e-4, 0, 0], dtype=np.float32)
        self.assertEqual(edge_padding(samples, 100), (2, 2))

    def test_stereo_activity_in_either_channel_ends_padding(self):
        samples = np.zeros((8, 2), dtype=np.float32)
        samples[2, 1] = 0.1
        samples[5, 0] = -0.2
        self.assertEqual(edge_padding(samples, 100), (2, 2))

    def test_nonfinite_audio_returns_zero_padding(self):
        samples = np.array([0, 0.2, np.nan, 0, 0], dtype=np.float32)
        self.assertEqual(edge_padding(samples, 100), (0, 0))

    def test_does_not_mutate_input(self):
        samples = np.array([0, 1e-4, 0.2, 0], dtype=np.float32)
        original = samples.copy()
        edge_padding(samples, 100)
        np.testing.assert_array_equal(samples, original)


if __name__ == "__main__":
    unittest.main()
