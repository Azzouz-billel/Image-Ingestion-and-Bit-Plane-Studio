"""Focused tests for manuscript text mask generation."""

import time
import unittest

import numpy as np

from studio.mask import make_mask, mask_scores


class MaskTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(42)
        page = np.full((240, 320), 235, dtype=np.uint8)
        page += rng.integers(0, 5, page.shape, dtype=np.uint8)
        for y in range(40, 220, 30):
            page[y : y + 3, 40:280] = rng.integers(20, 60)
        self.page = page

    def test_mask_shape_dtype_and_values(self) -> None:
        mask = make_mask(self.page, dilate_px=4)
        self.assertEqual(mask.shape, self.page.shape)
        self.assertEqual(mask.dtype, np.uint8)
        self.assertTrue(set(np.unique(mask)).issubset({0, 1}))

    def test_sauvola_and_otsu(self) -> None:
        sauvola = make_mask(self.page, method="sauvola", dilate_px=0)
        otsu = make_mask(self.page, method="otsu", dilate_px=0)
        self.assertGreater(int(sauvola.sum()), 0)
        self.assertGreater(int(otsu.sum()), 0)

    def test_dilation_increases_protected_area(self) -> None:
        small = make_mask(self.page, dilate_px=0)
        large = make_mask(self.page, dilate_px=12)
        self.assertGreaterEqual(int(large.sum()), int(small.sum()))

    def test_evaluation_scores(self) -> None:
        ground_truth = np.zeros((3, 3), dtype=np.uint8)
        ground_truth[0:2, 0:2] = 1
        predicted = np.zeros((3, 3), dtype=np.uint8)
        predicted[0:2, 0:2] = 1
        scores = mask_scores(predicted, ground_truth)
        self.assertEqual(scores["precision"], 1.0)
        self.assertEqual(scores["recall"], 1.0)
        self.assertEqual(scores["f1"], 1.0)

    def test_mask_scores_empty_predicted(self) -> None:
        predicted = np.zeros((3, 3), dtype=np.uint8)
        ground_truth = np.ones((3, 3), dtype=np.uint8)
        scores = mask_scores(predicted, ground_truth)
        self.assertEqual(scores["precision"], 0.0)
        self.assertEqual(scores["recall"], 0.0)
        self.assertEqual(scores["f1"], 0.0)

    def test_real_manuscript_runs_fast_enough(self) -> None:
        import cv2

        image = cv2.imread(
            "data/images/manuscript/manuscript_01_iam_line.png",
            cv2.IMREAD_UNCHANGED,
        )
        if image is None:
            self.skipTest("manuscript sample unavailable")
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        started = time.perf_counter()
        mask = make_mask(image, dilate_px=12)
        elapsed = time.perf_counter() - started
        self.assertEqual(mask.shape, image.shape)
        self.assertLess(elapsed, 10.0)


if __name__ == "__main__":
    unittest.main()
