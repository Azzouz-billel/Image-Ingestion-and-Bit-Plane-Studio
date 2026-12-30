"""
Image interpolation and resampling wrapper module.

Purpose:
    Provides Nearest-Neighbor, Bilinear, and Bicubic interpolation,
    with optional Gaussian anti-aliasing before downsampling, and
    routes Lanczos resampling requests to resample/lanczos.py.
    We use the industry standard default for Lanczos: a = 3 (a $6 \times 6$ pixel neighborhood, called Lanczos-3)

Formulas:
    Nearest : f(x, y) = I[round(y), round(x)]
    Bilinear: weighted average of the 2x2 nearest pixels
    Bicubic : weighted average of the 4x4 neighborhood using cubic kernels

Inputs:
    image (np.ndarray): Input grayscale (H, W) or RGB (H, W, C).
    method (str): 'nearest', 'bilinear', 'bicubic', or 'lanczos'.
    scale_or_size (float | tuple[int, int]): Scale factor (e.g., 0.5, 2.0)
        or target size as (new_width, new_height).
    a (int): Lanczos kernel window parameter (used when method='lanczos').
    antialias (bool): Apply Gaussian pre-filter before downscaling.

Outputs:
    Resized image as np.ndarray with the same dtype as input.
"""

import cv2
import numpy as np

try:
    from .antialias import apply_antialias
except ImportError:
    from antialias import apply_antialias


def _resolve_size(height: int,width: int,scale_or_size: float | int | tuple[int, int],) -> tuple[int, int]:
    
    #Treat tuple or list directly as (new_width, new_height)
    if isinstance(scale_or_size, (tuple, list)) and len(scale_or_size) == 2:
        new_w, new_h = int(scale_or_size[0]), int(scale_or_size[1])
    #Treat scalar as a uniform scale factor
    elif isinstance(scale_or_size, (int, float)):
        if scale_or_size <= 0:
            raise ValueError("Scale factor must be positive.")
        new_w = max(1, int(round(width * scale_or_size)))
        new_h = max(1, int(round(height * scale_or_size)))
    else:
        raise ValueError(
            "scale_or_size must be a positive number or a (new_width, new_height) tuple.")

    #Validate final output dimensions
    if new_w < 1 or new_h < 1:
        raise ValueError("Target dimensions must be at least 1x1.")
    return new_w, new_h


def resize(image: np.ndarray,method: str,scale_or_size: float | int | tuple[int, int],a: int = 3,antialias: bool = True,) -> np.ndarray:
    
    #Validate input image shape
    if image.ndim not in (2, 3):
        raise ValueError("Input image must be 2D grayscale or 3D color.")

    #Normalize method name to lowercase
    method_key = method.strip().lower()

    #Resolve target (width, height)
    old_h, old_w = image.shape[:2]
    new_w, new_h = _resolve_size(old_h, old_w, scale_or_size)

    #Return a copy immediately if dimensions are unchanged
    if new_w == old_w and new_h == old_h:
        return image.copy()

    #Route Lanczos to the dedicated module (it has built-in sinc anti-aliasing)
    if method_key == "lanczos":
        try:
            from .lanczos import lanczos_resize
        except ImportError:
            from lanczos import lanczos_resize

        return lanczos_resize(image, (new_w, new_h), a=a)

    #Map baseline method names to OpenCV interpolation flags
    cv_methods = {
        "nearest": cv2.INTER_NEAREST,
        "bilinear": cv2.INTER_LINEAR,
        "bicubic": cv2.INTER_CUBIC,
    }
    if method_key not in cv_methods:
        raise ValueError(
            f"Unknown method '{method}'. Choose from: nearest, bilinear, bicubic, lanczos."
        )

    #Compute effective scale factor for anti-aliasing
    scale = min(new_w / old_w, new_h / old_h)

    #Apply Gaussian anti-aliasing before downscaling when enabled
    work_img = apply_antialias(image, scale) if (antialias and scale < 1.0) else image

    #Perform resizing using OpenCV (expects (width, height))
    return cv2.resize(work_img, (new_w, new_h), interpolation=cv_methods[method_key])
