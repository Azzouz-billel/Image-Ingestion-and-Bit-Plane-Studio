"""Focused tests for the image ingestion module."""

from pathlib import Path
import unittest

import numpy as np

from studio.io import load_image, to_uint8


ROOT = Path(__file__).resolve().parents[1]


class IngestionTests(unittest.TestCase):
    def test_missing_file(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_image(ROOT / "data/images/missing.png")

    def test_uint8_image(self) -> None:
        image, metadata = load_image(
            ROOT / "data/images/natural/natural_01_camera.png"
        )
        self.assertEqual(image.dtype, np.uint8)
        self.assertEqual(image.ndim, 2)
        self.assertEqual(metadata["bit_depth"], 8)

    def test_uint16_tiff(self) -> None:
        image, metadata = load_image(
            ROOT / "data/images/telemetry/telemetry_01_0_16bit.tif"
        )
        self.assertEqual(image.dtype, np.uint16)
        self.assertGreater(int(image.max()), 255)
        self.assertEqual(metadata["bit_depth"], 16)

    def test_dicom_rescaling(self) -> None:
        image, metadata = load_image(
            ROOT / "data/images/dicom/dicom_01_CT_small.dcm"
        )
        self.assertEqual(image.dtype, np.float32)
        self.assertEqual(metadata["format"], "dcm")
        self.assertEqual(metadata["shape"], (128, 128))
        self.assertLess(float(image.min()), 0)

    def test_to_uint8(self) -> None:
        source = np.array([[0, 32768, 65535]], dtype=np.uint16)
        result = to_uint8(source)
        self.assertEqual(result.dtype, np.uint8)
        np.testing.assert_array_equal(
            result,
            np.array([[0, 128, 255]], dtype=np.uint8),
        )


if __name__ == "__main__":
    unittest.main()
