"""
Lanczos resampling module.

Purpose:
    Resizes grayscale or RGB images using a separable 2D Lanczos kernel
    (windowed sinc) with pixel-center alignment, weight normalization,
    and automatic kernel stretching (anti-aliasing) when downscaling.

Formulas:
    sinc(x) = sin(pi * x) / (pi * x), with sinc(0) = 1
    L(x)    = sinc(x) * sinc(x / a)  for |x| < a, else 0
    f(x)    = sum_i(f_i * L(x - i)) / sum_i(L(x - i))

Inputs:
    image (np.ndarray): Input grayscale (H, W) or RGB (H, W, C) .
    new_size (tuple[int, int]): Target size as (new_width, new_height).
    a (int): Lanczos window parameter (typically 2, 3, or 4).

Outputs:
    Resized image as np.ndarray with the same dtype as input.
"""

import numpy as np


def lanczos_kernel(x: np.ndarray, a: int = 3) -> np.ndarray:
    """Evaluate the 1D Lanczos kernel of parameter a at positions x."""
    #Compute windowed sinc (np.sinc already computes sin(pi*x)/(pi*x))
    weights = np.sinc(x) * np.sinc(x / a)
    #Zero out all weights outside the support window (-a, a)
    return np.where(np.abs(x) < a, weights, 0.0)


def _resample_1d(image: np.ndarray, new_size: int, axis: int, a: int) -> np.ndarray:
    """Resample an array along a single axis using the 1D Lanczos kernel."""
    #Read original length along the chosen axis
    old_size = image.shape[axis]
    #Return a copy if length does not change
    if new_size == old_size:
        return image.copy()

    #Compute source-to-destination ratio (used to stretch kernel on downscale)
    ratio = old_size / new_size
    #Stretch filter width only when shrinking (built-in anti-aliasing)
    filter_scale = max(1.0, ratio)
    support = a * filter_scale

    #Compute output pixel center positions mapped back to input coordinates
    out_coords = (np.arange(new_size) + 0.5) * ratio - 0.5

    #Prepare output array in float64 for precision
    out_shape = list(image.shape)
    out_shape[axis] = new_size
    out = np.zeros(out_shape, dtype=np.float64)

    #Move the axis being resampled to axis 0 to keep indexing simple
    src = np.moveaxis(image, axis, 0)
    dst = np.moveaxis(out, axis, 0)

    for i, center in enumerate(out_coords):
        #Find integer range of input pixels inside the kernel support
        left = int(np.floor(center - support)) + 1
        right = int(np.ceil(center + support)) - 1

        #Build index array and clamp to valid image borders
        indices = np.arange(left, right + 1)
        clamped_indices = np.clip(indices, 0, old_size - 1)

        #Compute Lanczos weights using stretched distance when downscaling
        distances = (center - indices) / filter_scale
        weights = lanczos_kernel(distances, a=a)

        #Normalize weights so brightness is preserved (sum to 1)
        weight_sum = weights.sum()
        if weight_sum != 0.0:
            weights = weights / weight_sum

        #Reshape weights to broadcast across remaining dimensions (width/channels)
        reshape_dims = (len(weights),) + (1,) * (src.ndim - 1)
        dst[i] = np.sum(src[clamped_indices] * weights.reshape(reshape_dims), axis=0)

    return out


def lanczos_resize(image: np.ndarray, new_size: tuple[int, int], a: int = 3) -> np.ndarray:
    
    #Validate Lanczos parameter a
    if a < 1:
        raise ValueError("Lanczos parameter 'a' must be >= 1.")

    new_w, new_h = new_size
    if new_w < 1 or new_h < 1:
        raise ValueError("Target dimensions must be at least 1x1.")

    #Convert input to float64 before separable filtering
    work = image.astype(np.float64)

    #Pass 1: resample horizontally along width (axis 1)
    work = _resample_1d(work, new_w, axis=1, a=a)

    #Pass 2: resample vertically along height (axis 0)
    work = _resample_1d(work, new_h, axis=0, a=a)

    #Clip to original integer dtype range to prevent wrap-around artifacts
    if np.issubdtype(image.dtype, np.integer):
        info = np.iinfo(image.dtype)
        work = np.clip(work, info.min, info.max)

    #Return resized image in the original dtype
    return work.astype(image.dtype)
