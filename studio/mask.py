"""Text-protection mask generation.

Purpose: identify manuscript ink pixels that seam carving must protect.
Inputs: grayscale or 8-bit image arrays and mask parameters.
Outputs: uint8 binary masks and mask quality metrics.
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.filters import threshold_otsu, threshold_sauvola
from skimage.morphology import remove_small_objects

from studio.bitplanes import extract_planes, reconstruct
from studio.io import to_uint8


def make_mask(
    image: np.ndarray,
    method: str = "sauvola",
    top_planes: int = 5,
    window_size: int = 51,
    dilate_px: int = 12,
    min_area: int = 20,
) -> np.ndarray:
    """Create a uint8 text mask; 1 means protect and 0 means free."""
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array")
    if image.size == 0:
        raise ValueError("image must not be empty")
    if method not in {"sauvola", "otsu"}:
        raise ValueError("method must be 'sauvola' or 'otsu'")
    if not isinstance(top_planes, int) or not 1 <= top_planes <= 8:
        raise ValueError("top_planes must be an integer between 1 and 8")
    if not isinstance(window_size, int) or window_size < 3:
        raise ValueError("window_size must be an integer of at least 3")
    if not isinstance(dilate_px, int) or dilate_px < 0:
        raise ValueError("dilate_px must be non-negative")
    if not isinstance(min_area, int) or min_area < 0:
        raise ValueError("min_area must be non-negative")

    gray = to_uint8(image)
    if gray.ndim != 2:
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        else:
            raise ValueError("image must be 2D or 3D")

    if top_planes < 8:
        gray = reconstruct(extract_planes(gray), top_planes)

    sigma = max(gray.shape) / 20.0
    background = cv2.GaussianBlur(gray, (0, 0), sigma).astype(np.float32)
    background = np.maximum(background, 1.0)
    normalized = np.clip(
        gray.astype(np.float32) / background * 255.0,
        0,
        255,
    ).astype(np.uint8)

    if method == "sauvola":
        if window_size % 2 == 0:
            window_size += 1
        threshold = threshold_sauvola(normalized, window_size=window_size)
    else:
        threshold = threshold_otsu(normalized)

    ink = normalized < threshold
    if min_area > 0:
        try:
            ink = remove_small_objects(
                ink,
                max_size=max(0, min_area - 1),
            )
        except TypeError:
            ink = remove_small_objects(ink, min_size=min_area)

    if dilate_px > 0:
        kernel_size = 2 * dilate_px + 1
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (kernel_size, kernel_size),
        )
        ink = cv2.dilate(ink.astype(np.uint8), kernel).astype(bool)

    return ink.astype(np.uint8)


def mask_scores(
    predicted: np.ndarray,
    ground_truth: np.ndarray,
) -> dict[str, float]:
    """Return precision, recall, and F1 for binary masks."""
    if not isinstance(predicted, np.ndarray) or not isinstance(
        ground_truth,
        np.ndarray,
    ):
        raise TypeError("predicted and ground_truth must be NumPy arrays")
    if predicted.shape != ground_truth.shape:
        raise ValueError("predicted and ground_truth must have the same shape")

    predicted_binary = predicted.astype(bool)
    ground_truth_binary = ground_truth.astype(bool)
    true_positive = np.logical_and(
        predicted_binary,
        ground_truth_binary,
    ).sum()
    precision = float(true_positive / max(predicted_binary.sum(), 1))
    recall = float(true_positive / max(ground_truth_binary.sum(), 1))
    f1 = float(
        2 * precision * recall / max(precision + recall, 1e-9)
    )
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
