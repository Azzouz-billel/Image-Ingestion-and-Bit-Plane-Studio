"""Experiment C_03: Protection mask effect on archival manuscripts and text pages.

Purpose:
    Compare forward-energy seam carving WITH vs. WITHOUT a binary protection mask
    (1 = protect, 0 = unprotected) on manuscript and text images, measuring exact
    protected-text pixel survival and visualizing seam paths.
Formulas:
    M_masked(i, j) = M(i, j) + 1e9 * mask(i, j)
    text_survival_pct = 100 * (surviving_protected_pixels / orig_protected_pixels)
Inputs:
    Images from data/images/{manuscript,text}/ (with offline skimage fallback)
    and binary mask from studio.mask.make_mask (with illumination-corrected Otsu fallback).
Outputs:
    results/C_03_mask_effect/metrics.csv
    results/C_03_mask_effect/figure_01_mask_comparison.png (300 dpi)
    results/C_03_mask_effect/figure_02_text_survival_chart.png (300 dpi)
"""

import csv
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
from skimage import data as skdata

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Anchor all paths relative to the BitPlaneStudio/ project root
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from seam.carve import remove_seam
from seam.forward import cheapest_seam

try:
    from studio.io import load_image as studio_load_image
except ImportError:
    studio_load_image = None

try:
    from studio.mask import make_mask as studio_make_mask
except ImportError:
    studio_make_mask = None

DATA_DIR = ROOT / "data" / "images"
RESULTS_DIR = ROOT / "results" / "C_03_mask_effect"
TEST_RATIOS = [0.20, 0.35]
MAX_WIDTH = 320


def to_uint8(img: np.ndarray) -> np.ndarray:
    """Convert any image array safely to uint8 in [0, 255]."""
    # Return copy directly if already uint8
    if img.dtype == np.uint8:
        return img.copy()

    # Linearly rescale to [0, 255]
    arr = img.astype(np.float64)
    lo, hi = float(arr.min()), float(arr.max())
    if hi > lo:
        arr = 255.0 * (arr - lo) / (hi - lo)
    return np.clip(arr, 0, 255).astype(np.uint8)


def to_gray_u8(img: np.ndarray) -> np.ndarray:
    """Convert a 2D or 3D image to 2D uint8 grayscale."""
    # Average channels for color images
    u8 = to_uint8(img)
    return u8.mean(axis=2).astype(np.uint8) if u8.ndim == 3 else u8


def resize_to_max_width(img: np.ndarray, max_width: int = MAX_WIDTH) -> np.ndarray:
    """Resize large images while preserving aspect ratio."""
    # Keep original size if already within max_width
    h, w = img.shape[:2]
    if w <= max_width:
        return img

    # Scale height proportionally using area interpolation
    scale = max_width / w
    return cv2.resize(img, (max_width, max(16, int(round(h * scale)))), interpolation=cv2.INTER_AREA)


def load_category_image(category: str) -> tuple[np.ndarray, str]:
    """Load real image from data/images/<category>/ or offline skimage fallback."""
    # Look for standard image files in the category folder
    folder = DATA_DIR / category
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    candidates = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts) if folder.exists() else []

    if candidates:
        path = candidates[0]
        if studio_load_image is not None:
            img, _ = studio_load_image(str(path))
            img = to_uint8(img)
        else:
            raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if raw is None:
                raise RuntimeError(f"Failed to read image: {path}")
            if raw.ndim == 3 and raw.shape[2] == 3:
                raw = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
            elif raw.ndim == 3 and raw.shape[2] == 4:
                raw = cv2.cvtColor(raw, cv2.COLOR_BGRA2RGB)
            img = to_uint8(raw)
        return resize_to_max_width(img), path.name

    # Offline fallbacks from scikit-image
    if category == "text":
        return resize_to_max_width(to_uint8(skdata.text())), "skimage_text (fallback)"
    return resize_to_max_width(to_uint8(skdata.page())), "skimage_page (fallback)"


def build_text_mask(img: np.ndarray) -> np.ndarray:
    """Build binary text protection mask (1 = protect) via studio.mask or Otsu fallback."""
    # Prefer Student A's studio.mask.make_mask when merged
    if studio_make_mask is not None:
        m = np.asarray(studio_make_mask(img))
        return (m > 0).astype(np.uint8)

    # Estimate uneven paper background illumination via wide Gaussian blur
    gray = to_gray_u8(img)
    background = cv2.GaussianBlur(gray, (31, 31), 0)

    # Isolate dark ink strokes against the local background and apply Otsu threshold
    ink_signal = np.clip(background.astype(np.int16) - gray.astype(np.int16), 0, 255).astype(np.uint8)
    _, binary = cv2.threshold(ink_signal, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Dilate slightly (3x3) so seams keep a 1-pixel safety margin around letter edges
    kernel = np.ones((3, 3), dtype=np.uint8)
    dilated = cv2.dilate(binary, kernel, iterations=1)
    return (dilated > 0).astype(np.uint8)


def carve_and_track(
    img: np.ndarray,
    ref_mask: np.ndarray,
    n_seams: int,
    use_mask: bool,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Carve n_seams while tracking exact seam coordinates and surviving mask pixels."""
    # Prepare working copies of image, reference mask, and original column-index map
    h, w = img.shape[:2]
    curr_img = img.copy()
    tracked_ref = ref_mask.copy()
    active_mask = ref_mask.copy() if use_mask else None
    col_map = np.tile(np.arange(w, dtype=np.int64), (h, 1))
    seam_overlay_hits = np.zeros((h, w), dtype=bool)
    rows_idx = np.arange(h)

    # Time the carving loop and record every carved pixel in original coordinates
    start = time.perf_counter()
    for _ in range(n_seams):
        seam = cheapest_seam(curr_img, mask=active_mask)
        seam_overlay_hits[rows_idx, col_map[rows_idx, seam]] = True

        curr_img = remove_seam(curr_img, seam)
        tracked_ref = remove_seam(tracked_ref, seam)
        col_map = remove_seam(col_map, seam)
        if active_mask is not None:
            active_mask = remove_seam(active_mask, seam)
    elapsed_sec = time.perf_counter() - start

    # Build RGB visualization with carved seams highlighted in red
    base_rgb = np.stack([img, img, img], axis=-1) if img.ndim == 2 else img.copy()
    base_rgb[seam_overlay_hits] = [235, 45, 45]

    return curr_img, base_rgb, int(tracked_ref.sum()), elapsed_sec


def overlay_mask_green(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Tint protected mask pixels (mask == 1) green over the original image."""
    # Convert grayscale to RGB for colored overlay
    vis = np.stack([img, img, img], axis=-1) if img.ndim == 2 else img.copy()
    vis = vis.astype(np.float64)
    vis[mask == 1] = 0.55 * vis[mask == 1] + 0.45 * np.array([30.0, 210.0, 80.0])
    return np.clip(vis, 0, 255).astype(np.uint8)


def main() -> None:
    """Run Experiment C_03 and save figures (300 dpi) and metrics.csv."""
    # Fix random seed and create output folder
    np.random.seed(42)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    categories = ["manuscript", "text"]
    datasets: dict[str, tuple[np.ndarray, np.ndarray, str]] = {}
    for cat in categories:
        img, src = load_category_image(cat)
        datasets[cat] = (img, build_text_mask(img), src)

    rows: list[dict[str, Any]] = []
    vis_35: dict[str, dict[str, np.ndarray]] = {cat: {} for cat in categories}

    # Test without mask vs with mask at 20% and 35% width removal
    for cat, (img, ref_mask, src) in datasets.items():
        h, w = img.shape[:2]
        orig_text_px = max(1, int(ref_mask.sum()))

        for ratio in TEST_RATIOS:
            n_seams = max(1, min(w - 1, int(round(w * ratio))))
            for use_mask in (False, True):
                mode = "with_mask" if use_mask else "no_mask"
                carved, seam_vis, surviving_px, elapsed_sec = carve_and_track(img, ref_mask, n_seams, use_mask)

                if ratio == 0.35:
                    vis_35[cat][f"{mode}_seams"] = seam_vis
                    vis_35[cat][f"{mode}_carved"] = carved

                cut_px = orig_text_px - surviving_px
                survival_pct = 100.0 * surviving_px / orig_text_px

                rows.append({
                    "image_type": cat,
                    "source": src,
                    "height": h,
                    "orig_width": w,
                    "n_seams": n_seams,
                    "percent_removed": int(round(ratio * 100)),
                    "mode": mode,
                    "mask_coverage_pct": round(100.0 * orig_text_px / (h * w), 2),
                    "orig_text_pixels": orig_text_px,
                    "surviving_text_pixels": surviving_px,
                    "text_pixels_cut": cut_px,
                    "text_survival_pct": round(survival_pct, 2),
                    "elapsed_sec": round(elapsed_sec, 4),
                })

    # Write results/C_03_mask_effect/metrics.csv
    csv_path = RESULTS_DIR / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Figure 1: Visual comparison of mask, seam paths, and carved outputs at 35%
    fig, axes = plt.subplots(len(categories), 5, figsize=(16, 6.8))
    for r_idx, cat in enumerate(categories):
        img, ref_mask, _ = datasets[cat]
        cmap = "gray" if img.ndim == 2 else None

        axes[r_idx, 0].imshow(overlay_mask_green(img, ref_mask))
        axes[r_idx, 0].set_title(f"{cat}\nProtection Mask (Green)", fontsize=9)
        axes[r_idx, 1].imshow(vis_35[cat]["no_mask_seams"])
        axes[r_idx, 1].set_title("No Mask: Seams Cut", fontsize=9)
        axes[r_idx, 2].imshow(vis_35[cat]["no_mask_carved"], cmap=cmap)
        axes[r_idx, 2].set_title("No Mask Result (-35%)", fontsize=9)
        axes[r_idx, 3].imshow(vis_35[cat]["with_mask_seams"])
        axes[r_idx, 3].set_title("With Mask: Seams Cut", fontsize=9)
        axes[r_idx, 4].imshow(vis_35[cat]["with_mask_carved"], cmap=cmap)
        axes[r_idx, 4].set_title("With Mask Result (-35%)", fontsize=9)
        for c_idx in range(5):
            axes[r_idx, c_idx].axis("off")

    fig.suptitle("C_03 Protection Mask Effect: Seam Routing & Text Preservation (-35% Width)", fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "figure_01_mask_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Quantitative text survival comparison chart
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(TEST_RATIOS))
    bar_w = 0.35
    labels = [f"-{int(round(r * 100))}%" for r in TEST_RATIOS]

    for idx, cat in enumerate(categories):
        no_m = [r["text_survival_pct"] for r in rows if r["image_type"] == cat and r["mode"] == "no_mask"]
        wi_m = [r["text_survival_pct"] for r in rows if r["image_type"] == cat and r["mode"] == "with_mask"]
        axes[idx].bar(x - bar_w / 2, no_m, bar_w, label="No Mask", color="#d95f5f")
        axes[idx].bar(x + bar_w / 2, wi_m, bar_w, label="With Mask (1=protect)", color="#3b9a59")
        axes[idx].set(
            title=f"{cat.capitalize()}: Protected Text Survival",
            xlabel="Width Removed",
            ylabel="Text Pixels Preserved (%)",
            xticks=x,
            xticklabels=labels,
            ylim=(0, 108),
        )
        axes[idx].grid(True, axis="y", linestyle="--", alpha=0.4)
        axes[idx].legend()

    fig.suptitle("C_03 Exact Protected-Text Pixel Survival (Without vs. With Mask)", fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "figure_02_text_survival_chart.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"C_03 complete! Saved metrics and 2 figures (300 dpi) to {RESULTS_DIR}")


if __name__ == "__main__":
    main()