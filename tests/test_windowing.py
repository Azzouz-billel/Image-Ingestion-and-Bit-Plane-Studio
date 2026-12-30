"""Focused tests for requantization, windowing, histogram, and entropy."""

import unittest

import numpy as np

from studio.windowing import (
    auto_window,
    entropy,
    histogram,
    requantize,
    window,
)


class WindowingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.image = np.random.default_rng(42).integers(
            0, 256, (64, 64), dtype=np.uint8
        )

    def test_requantize_8_is_lossless(self) -> None:
        np.testing.assert_array_equal(requantize(self.image, 8), self.image)

    def test_requantize_1_is_binary_display(self) -> None:
        result = requantize(self.image, 1)
        self.assertTrue(set(np.unique(result)) <= {0, 255})

    def test_requantize_levels_are_in_range(self) -> None:
        for bits in range(1, 9):
            result = requantize(self.image, bits)
            self.assertEqual(result.dtype, np.uint8)
            self.assertGreaterEqual(int(result.min()), 0)
            self.assertLessEqual(int(result.max()), 255)

    def test_window_clips_and_maps_range(self) -> None:
        source = np.array([[-1000, 0, 40, 80, 3000]], dtype=np.float32)
        result = window(source, 40, 80)
        np.testing.assert_array_equal(result, np.array([[0, 0, 128, 255, 255]], dtype=np.uint8))

    def test_auto_window_constant_image(self) -> None:
        source = np.full((4, 4), 123, dtype=np.uint8)
        np.testing.assert_array_equal(auto_window(source), np.zeros((4, 4), dtype=np.uint8))

    def test_histogram(self) -> None:
        source = np.array([[0, 0, 255]], dtype=np.uint8)
        counts = histogram(source)
        self.assertEqual(counts.shape, (256,))
        self.assertEqual(int(counts[0]), 2)
        self.assertEqual(int(counts[255]), 1)

    def test_constant_entropy_is_zero(self) -> None:
        source = np.full((16, 16), 42, dtype=np.uint8)
        self.assertEqual(entropy(source), 0.0)

    def test_uniform_noise_entropy_is_close_to_8(self) -> None:
        source = np.random.default_rng(42).integers(
            0, 256, (256, 256), dtype=np.uint8
        )
        self.assertGreater(entropy(source), 7.9)

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            requantize(self.image, 9)
        with self.assertRaises(ValueError):
            window(self.image, 128, 0)


if __name__ == "__main__":
    unittest.main()
