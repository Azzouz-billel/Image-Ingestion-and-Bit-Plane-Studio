"""Focused tests for bit-plane and Gray-code operations."""

import unittest

import numpy as np

from studio.bitplanes import (
    extract_planes,
    from_gray_code,
    plane_to_display,
    reconstruct,
    to_gray_code,
)


class BitPlaneTests(unittest.TestCase):
    def setUp(self) -> None:
        self.image = np.random.default_rng(42).integers(
            0, 256, (64, 64), dtype=np.uint8
        )

    def test_lossless_reconstruction(self) -> None:
        result = reconstruct(extract_planes(self.image), 8)
        np.testing.assert_array_equal(result, self.image)

    def test_gray_round_trip(self) -> None:
        gray = to_gray_code(self.image)
        np.testing.assert_array_equal(from_gray_code(gray), self.image)

    def test_top_four_reconstruction(self) -> None:
        result = reconstruct(extract_planes(self.image), 4)
        np.testing.assert_array_equal(result, self.image & np.uint8(0xF0))

    def test_explicit_plane_numbers(self) -> None:
        result = reconstruct(extract_planes(self.image), [7, 6])
        expected = self.image & np.uint8(0xC0)
        np.testing.assert_array_equal(result, expected)

    def test_gray_examples(self) -> None:
        source = np.array([[127, 128, 200]], dtype=np.uint8)
        gray = to_gray_code(source)
        np.testing.assert_array_equal(gray, np.array([[64, 192, 172]], dtype=np.uint8))
        np.testing.assert_array_equal(from_gray_code(gray), source)

    def test_plane_display(self) -> None:
        plane = np.array([[0, 1], [1, 0]], dtype=np.uint8)
        np.testing.assert_array_equal(
            plane_to_display(plane),
            np.array([[0, 255], [255, 0]], dtype=np.uint8),
        )

    def test_float_input_rejected(self) -> None:
        with self.assertRaises(TypeError):
            extract_planes(np.zeros((2, 2), dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
