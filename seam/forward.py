"""Forward-energy dynamic programming and seam selection for seam carving.

Purpose:
    Build the Rubinstein et al. (2008) forward-energy cumulative cost table M
    and backtrack pointers (-1, 0, +1) to find the cheapest vertical seam.
Formulas:
    c_U(i, j) = |I(i, j+1) - I(i, j-1)|
    c_L(i, j) = c_U(i, j) + |I(i-1, j) - I(i, j-1)|
    c_R(i, j) = c_U(i, j) + |I(i-1, j) - I(i, j+1)|
    M(i, j)   = mask_penalty(i, j) + min(
                    M(i-1, j-1) + c_L(i, j),
                    M(i-1, j)   + c_U(i, j),
                    M(i-1, j+1) + c_R(i, j),
                )
Inputs:
    img: 2D grayscale or 3D color image array of shape (H, W) or (H, W, C).
    mask: Optional binary array of shape (H, W) with 1 = protect, 0 = unprotected.
Outputs:
    table_M(...)       -> (M, backtrack): float64 cost table and int8 pointer table.
    cheapest_seam(...) -> seam: 1D int64 array of length H (column index per row).
"""

import numpy as np


def table_M(
    img: np.ndarray,
    mask: np.ndarray | None = None,
    mask_weight: float = 1e9,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the forward-energy DP table M and backtrack table (-1, 0, +1)."""
    # Convert image to float64 grayscale to prevent uint8 subtraction wrap-around
    gray = img.astype(np.float64).mean(axis=2) if img.ndim == 3 else img.astype(np.float64)
    h, w = gray.shape

    # Build shifted neighbor views (replicated at borders) for I(i, j-1), I(i, j+1), I(i-1, j)
    left = np.hstack([gray[:, :1], gray[:, :-1]])
    right = np.hstack([gray[:, 1:], gray[:, -1:]])
    up = np.vstack([gray[:1, :], gray[:-1, :]])

    # Compute the three forward-energy transition costs for every pixel
    cu = np.abs(right - left)
    cl = cu + np.abs(up - left)
    cr = cu + np.abs(up - right)

    # Create the protection mask penalty map (1 = protect)
    penalty = np.zeros((h, w), dtype=np.float64)
    if mask is not None:
        if mask.shape != (h, w):
            raise ValueError(f"Mask shape {mask.shape} must match image shape {(h, w)}.")
        penalty[mask == 1] = mask_weight

    # Initialize DP cost table M and backtrack pointer table (-1=left, 0=up, +1=right)
    M = np.zeros((h, w), dtype=np.float64)
    backtrack = np.zeros((h, w), dtype=np.int8)
    M[0, :] = cu[0, :] + penalty[0, :]

    # Fill M row by row, vectorized across all W columns at once
    cols = np.arange(w)
    for i in range(1, h):
        # Shift previous row with +inf at edges so seams cannot step out of bounds
        prev_left = np.concatenate(([np.inf], M[i - 1, :-1]))
        prev_up = M[i - 1, :]
        prev_right = np.concatenate((M[i - 1, 1:], [np.inf]))

        # Stack the 3 candidate total costs: 0=top-left, 1=top-center, 2=top-right
        choices = np.vstack((prev_left + cl[i], prev_up + cu[i], prev_right + cr[i]))

        # Pick the cheapest parent for every column in row i
        best = np.argmin(choices, axis=0)
        M[i, :] = choices[best, cols] + penalty[i, :]
        backtrack[i, :] = best - 1

    return M, backtrack


def cheapest_seam(
    img: np.ndarray,
    mask: np.ndarray | None = None,
    mask_weight: float = 1e9,
) -> np.ndarray:
    """Return the cheapest vertical seam as a 1D array of column indices (length H)."""
    # Compute the forward-energy DP table and backtrack pointers
    M, backtrack = table_M(img, mask=mask, mask_weight=mask_weight)
    h = M.shape[0]

    # Start at the minimum-cost pixel in the bottom row
    seam = np.zeros(h, dtype=np.int64)
    j = int(np.argmin(M[-1]))

    # Backtrack upward from bottom row (h - 1) to top row (0)
    for i in range(h - 1, -1, -1):
        seam[i] = j
        j += int(backtrack[i, j])

    return seam