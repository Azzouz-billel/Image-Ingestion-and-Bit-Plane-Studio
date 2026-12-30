"""Seam carving core: backward DP, seam removal, and public carve() API.

Purpose:
    Find vertical seams using either backward gradient energy (seam/energy.py)
    or forward energy (seam/forward.py), remove them from the image and
    optional protection mask, and repeat n_seams times.
Formula:
    Backward DP: M(i, j) = e(i, j) + min(M(i-1, j-1), M(i-1, j), M(i-1, j+1))
Inputs:
    image: 2D grayscale or 3D color image array of shape (H, W) or (H, W, C).
    n_seams: Number of vertical seams to remove (0 <= n_seams < W).
    mask: Optional binary array of shape (H, W) with 1 = protect, 0 = unprotected.
    energy: Energy mode, either "forward" (default) or "backward".
Outputs:
    carved: Resized image array of shape (H, W - n_seams) or (H, W - n_seams, C).
"""

import numpy as np

try:
    from seam.energy import compute_energy
    from seam.forward import cheapest_seam
except ImportError:
    from energy import compute_energy
    from forward import cheapest_seam


def table_M_back_energy(
    img: np.ndarray,
    mask: np.ndarray | None = None,
    mask_weight: float = 1e9,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the backward-energy DP table M and backtrack table (-1, 0, +1)."""
    # Compute the backward gradient energy map (already applies mask protection)
    e = compute_energy(img, mask=mask, mask_weight=mask_weight)
    h, w = e.shape

    # Initialize DP cost table M and backtrack pointer table (-1=left, 0=up, +1=right)
    M = np.zeros((h, w), dtype=np.float64)
    backtrack = np.zeros((h, w), dtype=np.int8)
    M[0, :] = e[0, :]

    # Fill M row by row, vectorized across all W columns at once
    cols = np.arange(w)
    for i in range(1, h):
        # Shift previous row with +inf at edges so seams cannot step out of bounds
        prev_left = np.concatenate(([np.inf], M[i - 1, :-1]))
        prev_up = M[i - 1, :]
        prev_right = np.concatenate((M[i - 1, 1:], [np.inf]))

        # Stack the 3 candidate parents: 0=top-left, 1=top-center, 2=top-right
        choices = np.vstack((prev_left, prev_up, prev_right))

        # Pick the cheapest parent for every column in row i and add pixel energy
        best = np.argmin(choices, axis=0)
        M[i, :] = choices[best, cols] + e[i, :]
        backtrack[i, :] = best - 1

    return M, backtrack


def cheapest_seam_back_energy(
    img: np.ndarray,
    mask: np.ndarray | None = None,
    mask_weight: float = 1e9,
) -> np.ndarray:
    """Return the cheapest backward-energy vertical seam (column index per row)."""
    # Compute the backward-energy DP table and backtrack pointers
    M, backtrack = table_M_back_energy(img, mask=mask, mask_weight=mask_weight)
    h = M.shape[0]

    # Start at the minimum-cost pixel in the bottom row
    seam = np.zeros(h, dtype=np.int64)
    j = int(np.argmin(M[-1]))

    # Backtrack upward from bottom row (h - 1) to top row (0)
    for i in range(h - 1, -1, -1):
        seam[i] = j
        j += int(backtrack[i, j])

    return seam


def find_seam(
    image: np.ndarray,
    mask: np.ndarray | None = None,
    energy: str = "forward",
) -> np.ndarray:
    """Find one vertical seam using the selected energy model."""
    if energy == "forward":
        return cheapest_seam(image, mask=mask)
    if energy == "backward":
        return cheapest_seam_back_energy(image, mask=mask)
    raise ValueError(f"energy must be 'forward' or 'backward', got '{energy}'.")


def remove_seam(array: np.ndarray, seam: np.ndarray) -> np.ndarray:
    """Delete one vertical seam (one pixel per row) from a 2D or 3D array."""
    # Build a boolean mask that keeps every pixel except (i, seam[i])
    h, w = array.shape[:2]
    keep = np.ones((h, w), dtype=bool)
    keep[np.arange(h), seam] = False

    # Keep unmasked pixels and reshape back to (h, w - 1) or (h, w - 1, C)
    return array[keep].reshape((h, w - 1) + array.shape[2:])


def carve(
    image: np.ndarray,
    n_seams: int,
    mask: np.ndarray | None = None,
    energy: str = "forward",
) -> np.ndarray:
    """Remove n_seams vertical seams from image using forward or backward energy."""
    # Validate inputs before carving
    h, w = image.shape[:2]
    if energy not in ("forward", "backward"):
        raise ValueError(f"energy must be 'forward' or 'backward', got '{energy}'.")
    if not (0 <= n_seams < w):
        raise ValueError(f"n_seams must satisfy 0 <= n_seams < {w}, got {n_seams}.")
    if mask is not None and mask.shape != (h, w):
        raise ValueError(f"Mask shape {mask.shape} must match image shape {(h, w)}.")

    # Copy inputs so the caller's original arrays are never modified
    current_img = image.copy()
    current_mask = mask.copy() if mask is not None else None

    # Iteratively find the cheapest seam and delete it from image and mask
    for _ in range(n_seams):
        if energy == "forward":
            seam = cheapest_seam(current_img, mask=current_mask)
        else:
            seam = cheapest_seam_back_energy(current_img, mask=current_mask)

        # Remove the selected seam from the working image
        current_img = remove_seam(current_img, seam)

        # Keep the protection mask aligned with the shrinking image
        if current_mask is not None:
            current_mask = remove_seam(current_mask, seam)

    return current_img