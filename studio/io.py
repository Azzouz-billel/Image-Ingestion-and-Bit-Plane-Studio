"""Image ingestion helpers.

Purpose: load images while preserving supported bit depth.
Inputs: supported image or DICOM paths.
Outputs: NumPy image arrays and metadata dictionaries.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def load_image(path: str | Path) -> tuple[np.ndarray, dict]:
    """Load a PNG, JPEG, TIFF, or DICOM image without losing bit depth."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(file_path)

    if file_path.suffix.lower() == ".dcm":
        return _load_dicom(file_path)

    image = cv2.imread(str(file_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Cannot read {file_path}")

    metadata = {
        "format": file_path.suffix.lower().lstrip("."),
        "original_shape": tuple(image.shape),
        "original_dtype": str(image.dtype),
    }

    if image.ndim == 3:
        if image.shape[2] == 4:
            image = image[:, :, :3]
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if image.dtype == np.uint16:
        metadata["bit_depth"] = 16
    elif image.dtype == np.uint8:
        metadata["bit_depth"] = 8
    else:
        metadata["bit_depth"] = int(image.dtype.itemsize * 8)
    metadata["shape"] = tuple(image.shape)
    return image, metadata


def _load_dicom(path: Path) -> tuple[np.ndarray, dict]:
    """Load DICOM pixels and apply rescale and MONOCHROME1 rules."""
    import pydicom

    dataset = pydicom.dcmread(path)
    image = dataset.pixel_array.astype(np.float32)

    slope = float(getattr(dataset, "RescaleSlope", 1.0))
    intercept = float(getattr(dataset, "RescaleIntercept", 0.0))
    image = image * slope + intercept

    if getattr(dataset, "PhotometricInterpretation", "") == "MONOCHROME1":
        image = image.max() - image

    if image.ndim == 3:
        if image.shape[2] in (3, 4):
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    metadata = {
        "format": "dcm",
        "modality": str(getattr(dataset, "Modality", "")),
        "bits_stored": int(getattr(dataset, "BitsStored", 0)),
        "bit_depth": int(getattr(dataset, "BitsStored", 16)),
        "shape": tuple(image.shape),
        "original_dtype": "float32",
        "pixel_spacing": [
            float(value)
            for value in getattr(dataset, "PixelSpacing", [])
        ],
        "rescale_slope": slope,
        "rescale_intercept": intercept,
        "window_center": _first(getattr(dataset, "WindowCenter", None)),
        "window_width": _first(getattr(dataset, "WindowWidth", None)),
    }
    return image.astype(np.float32), metadata


def _first(value: object) -> float | None:
    """Return the first scalar from a DICOM single- or multi-valued field."""
    if value is None:
        return None
    try:
        return float(value[0])
    except (TypeError, IndexError):
        return float(value)


def to_uint8(image: np.ndarray) -> np.ndarray:
    """Convert an image to display uint8 using plain min-max scaling."""
    if image.dtype == np.uint8:
        return image

    if image.size == 0:
        raise ValueError("Cannot convert an empty image")

    low = float(np.min(image))
    high = float(np.max(image))
    if high == low:
        return np.zeros(image.shape, dtype=np.uint8)

    scaled = (image.astype(np.float32) - low) / (high - low)
    return np.round(scaled * 255.0).astype(np.uint8)
