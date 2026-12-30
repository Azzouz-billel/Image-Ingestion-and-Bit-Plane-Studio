"""
Anti-aliasing low-pass pre-filtering module.

Purpose:
    Applies a Gaussian low-pass filter before downsampling to suppress
    high-frequency content above the target Nyquist limit and reduce
    aliasing artifacts.

Formulas:
    G(x, y) = (1 / (2 * pi * sigma^2)) * exp(-(x^2 + y^2) / (2 * sigma^2))
    sigma   = 1 / (2 * scale)   for downsampling (scale < 1)

Inputs:
    image (np.ndarray): Input grayscale (H, W) or RGB (H, W, C) image.
    scale (float): Resizing scale factor (new_size / old_size).
    sigma (float | None): Optional manual Gaussian standard deviation.

Outputs:
    Filtered image as np.ndarray with the same dtype and shape as input.
"""

import numpy as np
from scipy.ndimage import gaussian_filter


def compute_sigma(scale: float) -> float:

    #Return zero when image is kept the same size or enlarged
    if scale >= 1.0:
        return 0.0
    #Compute sigma inversely proportional to the downsampling factor
    return float(1.0 / (2.0 * scale))


def apply_antialias(image: np.ndarray,scale: float,sigma: float | None = None,) -> np.ndarray:
    
    #Reject non-positive scale factors
    if scale <= 0:
        raise ValueError("Scale factor must be positive.")

    #Use automatic sigma if none was manually given
    if sigma is None:
        sigma = compute_sigma(scale)

    #Skip filtering when no blurring is needed
    if sigma <= 0.0:
        return image.copy()

    #Apply Gaussian blur only across spatial axes (never across RGB channels)
    sigma_tuple = (sigma, sigma, 0.0) if image.ndim == 3 else (sigma, sigma)

    #Filter in float64 to preserve precision before casting back
    filtered = gaussian_filter(image.astype(np.float64), sigma=sigma_tuple, mode="reflect")

    #Clip to original integer dtype range when applicable
    if np.issubdtype(image.dtype, np.integer):
        info = np.iinfo(image.dtype)
        filtered = np.clip(filtered, info.min, info.max)

    #Return filtered array with the original dtype
    return filtered.astype(image.dtype)
