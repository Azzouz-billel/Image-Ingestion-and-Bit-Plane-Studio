"""Compute the backward energy map of an image for seam carving.

Purpose:
    Assign every pixel an importance score based on local brightness changes,
    optionally protecting masked pixels (e.g., manuscript text) from removal.
Formula:
    e(i, j) = |dI/dx| + |dI/dy|   (computed with 3x3 Sobel filters Gx and Gy)
    e(i, j) = mask_weight         where mask(i, j) == 1
Inputs:
    img: 2D grayscale or 3D color image array of shape (H, W) or (H, W, C).
    mask: Optional binary array of shape (H, W) with 1 = protect, 0 = unprotected.
Outputs:
    energy: 2D float64 array of shape (H, W) with non-negative importance scores.
"""

import cv2 as cv
import numpy as np


def partial_derivatives(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute Sobel partial derivatives (par_x, par_y) of an image."""
    # Convert to float64 grayscale to avoid uint8 overflow/underflow
    gray = img.astype(np.float64).mean(axis=2) if img.ndim == 3 else img.astype(np.float64)

    # Apply 3x3 Sobel filters along x and y with replicated edge borders
    par_x = cv.Sobel(gray, cv.CV_64F, 1, 0, ksize=3, borderType=cv.BORDER_REPLICATE)
    par_y = cv.Sobel(gray, cv.CV_64F, 0, 1, ksize=3, borderType=cv.BORDER_REPLICATE)

    return par_x, par_y


def compute_energy(
    img: np.ndarray,
    mask: np.ndarray | None = None,
    mask_weight: float = 1e9,
) -> np.ndarray:
    """Compute the backward gradient energy map with optional mask protection."""
    # Compute horizontal and vertical Sobel partial derivatives
    par_x, par_y = partial_derivatives(img)

    # Sum absolute gradients to get pixel importance e(i, j) = |Gx| + |Gy|
    energy = np.abs(par_x) + np.abs(par_y)

    # Apply protection mask if provided (1 = protect)
    if mask is not None:
        if mask.shape != energy.shape:
            raise ValueError(f"Mask shape {mask.shape} must match image shape {energy.shape}.")
        energy[mask == 1] = mask_weight

    return energy


