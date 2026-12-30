"""Focused tests for integrated Chadli resampling modules."""

import unittest

import numpy as np

from resample.interp import resize
from resample.metrics import score


class ResampleTests(unittest.TestCase):
    def test_resize_all_methods(self) -> None:
        image = np.arange(256, dtype=np.uint8).reshape(16, 16)
        for method in ("nearest", "bilinear", "bicubic", "lanczos"):
            resized = resize(image, method, 0.5, a=3)
            self.assertEqual(resized.shape, (8, 8))
            self.assertEqual(resized.dtype, np.uint8)

    def test_score_identical_image(self) -> None:
        image = np.arange(256, dtype=np.uint8).reshape(16, 16)
        metrics = score(image, image)
        self.assertEqual(metrics["mse"], 0.0)
        self.assertEqual(metrics["psnr"], float("inf"))
        self.assertEqual(metrics["ssim"], 1.0)


if __name__ == "__main__":
    unittest.main()
