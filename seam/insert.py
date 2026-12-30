"""Content-aware seam insertion.

Purpose: enlarge 2D and 3D images by tracking and inserting selected seams.
Inputs: image arrays, requested seam count, optional mask, and energy method.
Outputs: enlarged images and corresponding enlarged masks.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def _insert_one(
    arr: np.ndarray,
    seam: np.ndarray,
    average: bool = True,
) -> np.ndarray:
    """Insert one column to the right of a seam."""
    if arr.ndim not in (2, 3):
        raise ValueError("arr must be a 2D or 3D array")

    height, width = arr.shape[:2]
    if seam.shape != (height,) or np.any(seam < 0) or np.any(seam >= width):
        raise ValueError("seam must contain one valid column index per row")

    output = np.empty(
        (height, width + 1) + arr.shape[2:],
        dtype=arr.dtype,
    )
    for row in range(height):
        column = int(seam[row])
        right = min(column + 1, width - 1)
        if average:
            new_pixel = (
                arr[row, column].astype(np.float32)
                + arr[row, right].astype(np.float32)
            ) / 2.0
            new_pixel = np.round(new_pixel).astype(arr.dtype)
        else:
            new_pixel = arr[row, column].copy()

        output[row, : column + 1] = arr[row, : column + 1]
        output[row, column + 1] = new_pixel
        output[row, column + 2:] = arr[row, column + 1:]
    return output


def _get_seam_functions() -> tuple[Callable[..., np.ndarray], Callable[..., np.ndarray]]:
    """Load Raid's seam functions; they are intentionally an external dependency."""
    try:
        from seam.carve import find_seam, remove_seam
    except ImportError as exc:
        raise ImportError(
            "seam/carve.py is not available yet; seam insertion requires "
            "Raid's find_seam(image, mask=None, energy='forward') and "
            "remove_seam(arr, seam)"
        ) from exc
    return find_seam, remove_seam


def _enlarge_once(
    image: np.ndarray,
    n_seams: int,
    mask: np.ndarray | None,
    energy: str,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Find and track seams, then insert them into the original image."""
    find_seam, remove_seam = _get_seam_functions()
    height, width = image.shape[:2]
    if n_seams > width:
        raise ValueError("n_seams cannot exceed the current image width")

    work = image.copy()
    work_mask = None if mask is None else mask.copy()
    original_columns = np.tile(np.arange(width), (height, 1))
    seams: list[np.ndarray] = []

    for _ in range(n_seams):
        seam = find_seam(work, work_mask, energy)
        if seam.shape != (height,) or np.any(seam < 0) or np.any(seam >= work.shape[1]):
            raise ValueError("find_seam returned invalid seam coordinates")
        seams.append(original_columns[np.arange(height), seam].copy())
        work = remove_seam(work, seam)
        original_columns = remove_seam(original_columns, seam)
        if work_mask is not None:
            work_mask = remove_seam(work_mask, seam)

    output = image.copy()
    output_mask = None if mask is None else mask.copy()
    for i, seam in enumerate(seams):
        output = _insert_one(output, seam, average=True)
        if output_mask is not None:
            output_mask = _insert_one(output_mask, seam, average=False)
        for later in range(i + 1, len(seams)):
            seams[later] = seams[later] + (seams[later] > seam)

    return output, output_mask


def enlarge(
    image: np.ndarray,
    n_seams: int,
    mask: np.ndarray | None = None,
    energy: str = "forward",
    max_ratio: float = 0.5,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Enlarge an image by inserting the requested number of seams."""
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array")
    if image.ndim not in (2, 3):
        raise ValueError("image must be 2D or 3D")
    if not isinstance(n_seams, int) or n_seams < 0:
        raise ValueError("n_seams must be a non-negative integer")
    if mask is not None:
        if not isinstance(mask, np.ndarray):
            raise TypeError("mask must be a NumPy array")
        if mask.shape != image.shape[:2]:
            raise ValueError("mask must have the same height and width as image")
        if mask.dtype != np.uint8:
            raise TypeError("mask must have dtype uint8")
    if not isinstance(max_ratio, (int, float)) or not 0 < max_ratio <= 1:
        raise ValueError("max_ratio must be in the interval (0, 1]")
    if energy not in {"forward", "backward"}:
        raise ValueError("energy must be 'forward' or 'backward'")
    if n_seams == 0:
        return image.copy(), None if mask is None else mask.copy()

    output = image
    output_mask = mask
    remaining = n_seams
    while remaining > 0:
        step = min(
            remaining,
            max(1, int(max_ratio * output.shape[1])),
        )
        output, output_mask = _enlarge_once(
            output,
            step,
            output_mask,
            energy,
        )
        remaining -= step

    return output, output_mask
