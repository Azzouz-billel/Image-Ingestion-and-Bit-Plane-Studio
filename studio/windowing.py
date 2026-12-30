"""Requantization, windowing, histogram, and entropy functions.

Purpose: convert and analyze image intensity representations.
Inputs: uint8 or window parameters.
Outputs: display images and numerical statistics.
"""

from __future__ import annotations

import numpy as np


def _require_uint8(image: np.ndarray) -> None:
    """Validate inputs for functions operating on 8-bit grayscale pixels."""
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array")
    if image.dtype != np.uint8:
        raise TypeError("image must have dtype uint8")
    if image.size == 0:
        raise ValueError("image must not be empty")


def requantize(image: np.ndarray, bits: int) -> np.ndarray:
    """Reduce an uint8 image to the requested number of bits."""
    _require_uint8(image)
    if not isinstance(bits, int) or not 1 <= bits <= 8:
        raise ValueError("bits must be an integer between 1 and 8")

    levels = 2 ** bits
    quantized = np.floor(
        image.astype(np.float32) / 256.0 * levels
    )
    result = np.round(
        quantized * 255.0 / (levels - 1)
    ).astype(np.uint8)
    return result


def window(image: np.ndarray, center: float, width: float) -> np.ndarray:
    """Map a grayscale or DICOM image through a fixed intensity window."""
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array")
    if image.size == 0:
        raise ValueError("image must not be empty")
    if not isinstance(width, (int, float)) or width <= 0:
        raise ValueError("width must be positive")

    low = float(center) - float(width) / 2.0
    high = float(center) + float(width) / 2.0
    if high == low:
        raise ValueError("window width must produce a non-zero range")

    clipped = np.clip(image.astype(np.float32), low, high)
    result = np.round((clipped - low) / (high - low) * 255.0)
    return np.clip(result, 0, 255).astype(np.uint8)


def auto_window(
    image: np.ndarray,
    p_low: float = 1,
    p_high: float = 99,
) -> np.ndarray:
    """Window an image using percentiles of its intensity distribution."""
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array")
    if image.size == 0:
        raise ValueError("image must not be empty")
    if not 0 <= p_low < p_high <= 100:
        raise ValueError("percentiles must satisfy 0 <= p_low < p_high <= 100")

    low, high = np.percentile(image, [p_low, p_high])
    if high <= low:
        high = low + 1
    return window(image, (float(low) + float(high)) / 2.0, float(high - low))


def histogram(image: np.ndarray) -> np.ndarray:
    """Count the number of pixels at each 8-bit gray level."""
    _require_uint8(image)
    return np.bincount(image.ravel(), minlength=256)


def entropy(image: np.ndarray) -> float:
    """Return Shannon entropy in bits per pixel for an uint8 image."""
    _require_uint8(image)
    probabilities = histogram(image).astype(np.float64)
    probabilities /= probabilities.sum()
    probabilities = probabilities[probabilities > 0]
    if probabilities.size == 1:
        return 0.0
    return float(-(probabilities * np.log2(probabilities)).sum())
