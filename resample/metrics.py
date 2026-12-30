"""
Image quality and information metrics module.

Purpose:
    Provides MSE, PSNR, SSIM, and Shannon entropy for evaluating
    resampling, bit-plane reconstruction, and seam carving outputs.

Formulas:
    MSE     = (1 / (M * N)) * sum((I - J)^2)
    PSNR    = 10 * log10(data_range^2 / MSE)
    SSIM    = ((2*mu_x*mu_y + c1) * (2*sigma_xy + c2)) /
              ((mu_x^2 + mu_y^2 + c1) * (sigma_x^2 + sigma_y^2 + c2))
    Entropy = -sum(p_i * log2(p_i)) for p_i > 0

Inputs:
    reference (np.ndarray): Ground-truth grayscale or RGB image.
    result (np.ndarray): Processed image with the same shape as reference.

Outputs:
    score() returns a dict with keys: 'mse', 'psnr', 'ssim', 'entropy'.
"""

import numpy as np
from skimage.metrics import structural_similarity as skimage_ssim


def mse(reference: np.ndarray, result: np.ndarray)-> float:
    
    diff = reference.astype(float) - result.astype(float)
    return float(np.mean(diff ** 2))


def psnr(reference: np.ndarray, result: np.ndarray, data_range: float=255.0)-> float:
   
    error = mse(reference, result)

    #Avoid division by zero
    if error == 0:
        return float("inf")

    return float(10 * np.log10(data_range ** 2 / error))


def calculate_ssim(reference: np.ndarray, result: np.ndarray, data_range: float=255.0)-> float:

    #Handle grayscale and RGB images
    channel_axis = -1 if reference.ndim == 3 else None

    return float(skimage_ssim(
        reference, result,
        data_range=data_range,
        channel_axis=channel_axis
    ))


def entropy(image: np.ndarray) -> float:
    
    #Build histogram
    max_val = 65536 if image.dtype == np.uint16 else 256
    hist = np.histogram(image, bins=max_val, range=(0, max_val))[0]

    #Calculate probabilities
    p = hist / hist.sum()
    p = p[p > 0]

    return float(-np.sum(p * np.log2(p)))


def score(reference: np.ndarray, result: np.ndarray, data_range: float | None = None
) -> dict[str, float]:
   

    #Check image dimensions
    if reference.shape != result.shape:
        raise ValueError("Images must have the same shape")

    #Automatically determine data range
    if data_range is None:
        data_range = 65535.0 if reference.dtype == np.uint16 else 255.0

    return {
        "mse": mse(reference, result),
        "psnr": psnr(reference, result, data_range),
        "ssim": calculate_ssim(reference, result, data_range),
        "entropy": entropy(result)
    }
