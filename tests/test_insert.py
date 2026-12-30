"""Focused tests for seam insertion."""

import unittest

import numpy as np

from seam.carve import find_seam
from seam.insert import _insert_one, enlarge


class SeamInsertTests(unittest.TestCase):
    def test_find_seam_supports_both_energy_modes(self) -> None:
        image = np.arange(60, dtype=np.uint8).reshape(6, 10)
        for energy in ("forward", "backward"):
            seam = find_seam(image, energy=energy)
            self.assertEqual(seam.shape, (image.shape[0],))
            self.assertTrue(np.all(np.abs(np.diff(seam)) <= 1))

    def test_zero_seams_unchanged(self) -> None:
        image = np.arange(20, dtype=np.uint8).reshape(4, 5)
        result, result_mask = enlarge(image, 0)
        np.testing.assert_array_equal(result, image)
        self.assertIsNone(result_mask)

    def test_two_dimensional_width(self) -> None:
        rng = np.random.default_rng(42)
        image = rng.integers(0, 256, (20, 30), dtype=np.uint8)
        result, _ = enlarge(image, 50)
        self.assertEqual(result.shape, (20, 80))

    def test_three_dimensional_width(self) -> None:
        rng = np.random.default_rng(42)
        image = rng.integers(0, 256, (12, 20, 3), dtype=np.uint8)
        result, _ = enlarge(image, 10)
        self.assertEqual(result.shape, (12, 30, 3))

    def test_mask_is_enlarged_with_image(self) -> None:
        image = np.arange(120, dtype=np.uint8).reshape(10, 12)
        mask = np.zeros((10, 12), dtype=np.uint8)
        mask[:, 4:8] = 1
        result, result_mask = enlarge(image, 5, mask=mask)
        self.assertEqual(result.shape, (10, 17))
        self.assertIsNotNone(result_mask)
        self.assertEqual(result_mask.shape, (10, 17))
        self.assertEqual(result_mask.dtype, np.uint8)
        self.assertTrue(set(np.unique(result_mask)).issubset({0, 1}))

    def test_insert_one_middle_column(self) -> None:
        image = np.arange(12, dtype=np.uint8).reshape(3, 4)
        seam = np.array([1, 2, 1], dtype=np.int32)
        result = _insert_one(image, seam)
        self.assertEqual(result.shape, (3, 5))

    def test_invalid_arguments(self) -> None:
        image = np.zeros((4, 5), dtype=np.uint8)
        with self.assertRaises(ValueError):
            enlarge(image, -1)
        with self.assertRaises(ValueError):
            enlarge(image, 1, mask=np.zeros((5, 5), dtype=np.uint8))
        with self.assertRaises(ValueError):
            enlarge(image, 1, energy="invalid")


if __name__ == "__main__":
    unittest.main()
