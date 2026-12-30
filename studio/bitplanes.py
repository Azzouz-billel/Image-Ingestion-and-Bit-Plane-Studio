"""Bit-plane and Gray-code operations.

Purpose: extract, reconstruct, and convert 8-bit image planes.
Inputs: uint8 NumPy image arrays.
Outputs: bit-plane lists and reconstructed images.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np


def _require_uint8(image: np.ndarray) -> None:
    """Raise a clear error for operations defined only on 8-bit images."""
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array")
    if image.dtype != np.uint8:
        raise TypeError("bit-plane operations require dtype uint8")


def extract_planes(image: np.ndarray) -> list[np.ndarray]:
    """Return planes 0 through 7; plane 7 is the MSB plane."""
    _require_uint8(image)
    return [((image >> k) & 1).astype(np.uint8) for k in range(8)]


def reconstruct(
    planes: list[np.ndarray],
    keep: int | Iterable[int],
) -> np.ndarray:
    """Reconstruct an uint8 image from selected bit planes."""
    if len(planes) != 8:
        raise ValueError("planes must contain exactly 8 arrays")

    for plane in planes:
        if not isinstance(plane, np.ndarray):
            raise TypeError("each plane must be a NumPy array")
        if plane.dtype != np.uint8:
            raise TypeError("planes must have dtype uint8")
        if plane.shape != planes[0].shape:
            raise ValueError("all planes must have the same shape")

    if isinstance(keep, int):
        if not 0 <= keep <= 8:
            raise ValueError("keep must be between 0 and 8")
        plane_numbers = range(8 - keep, 8)
    else:
        plane_numbers = keep

    output = np.zeros(planes[0].shape, dtype=np.uint16)
    for plane_number in plane_numbers:
        if not isinstance(plane_number, int) or not 0 <= plane_number <= 7:
            raise ValueError("plane numbers must be integers from 0 through 7")
        output += planes[plane_number].astype(np.uint16) << plane_number

    return output.astype(np.uint8)


def to_gray_code(image: np.ndarray) -> np.ndarray:
    """Convert an 8-bit image to Gray code."""
    _require_uint8(image)
    return image ^ (image >> 1)


def from_gray_code(gray: np.ndarray) -> np.ndarray:
    """Invert an 8-bit Gray-code image to binary."""
    _require_uint8(gray)
    decoded = gray.copy()
    decoded ^= decoded >> 1
    decoded ^= decoded >> 2
    decoded ^= decoded >> 4
    return decoded


def plane_to_display(plane: np.ndarray) -> np.ndarray:
    """Convert a 0/1 plane to a 0/255 display image."""
    if not isinstance(plane, np.ndarray):
        raise TypeError("plane must be a NumPy array")
    if plane.dtype != np.uint8:
        raise TypeError("plane must have dtype uint8")
    if not np.all((plane == 0) | (plane == 1)):
        raise ValueError("plane values must be only 0 or 1")
    return (plane * 255).astype(np.uint8)
