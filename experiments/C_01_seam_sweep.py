"""Experiment C_01: Seam removal sweep (10%, 20%, 30%, 50% of width).

Purpose:
    Evaluate how removing 10%, 20%, 30%, and 50% of image width via forward-energy
    seam carving affects content concentration, text/ink survival, distortion, and
    runtime across natural, text, and archival manuscript images.
Formulas:
    n_seams = round(W * ratio),  ratio in {0.10, 0.20, 0.30, 0.50}
    H(I)    = -sum(p_k * log2(p_k))               (Shannon entropy)
    mean_e  = mean(|dI/dx| + |dI/dy|)             (mean gradient energy density)
    ink_ret = 100 * (dark_pixels_carved / dark_pixels_orig)
Inputs:
    Images from data/images/{natural,text,manuscript}/ (with offline skimage fallback).
Outputs:
    results/C_01_seam_sweep/metrics.csv
    results/C_01_seam_sweep/figure_01_seam_sweep_grid.png (300 dpi)
    results/C_01_seam_sweep/figure_02_seam_sweep_metrics.png (300 dpi)
"""

import csv
import sys
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
from skimage import data as skdata
from skimage.metrics import structural_similarity as skimage_ssim

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Anchor all paths relative to the BitPlaneStudio/ project root
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from seam.benchmark import time_function
from seam.carve import carve
from seam.energy import compute_energy

try:
    from studio.io import load_image as studio_load_image
except ImportError:
    studio_load_image = None

try:
    from resample.metrics import score as resample_score
except ImportError:
    resample_score = None

DATA_DIR = ROOT / "data" / "images"
RESULTS_DIR = ROOT / "results" / "C_01_seam_sweep"
SEAM_RATIOS = [0.10, 0.20, 0.30, 0.50]
MAX_WIDTH = 320


def to_uint8(img: np.ndarray) -> np.ndarray:
    """Convert any image array safely to uint8 in [0, 255]."""
    # Return copy immediately if already uint8
    if img.dtype == np.uint8:
        return img.copy()

    # Rescale floating-point or 16-bit arrays into [0, 255]
    arr = img.astype(np.float64)
    lo, hi = float(arr.min()), float(arr.max())
    if hi > lo:
        arr = 255.0 * (arr - lo) / (hi - lo)
    return np.clip(arr, 0, 255).astype(np.uint8)


def to_gray_u8(img: np.ndarray) -> np.ndarray:
    """Convert a 2D or 3D image to 2D uint8 grayscale."""
    # Average channels when color, otherwise convert directly
    u8 = to_uint8(img)
    return u8.mean(axis=2).astype(np.uint8) if u8.ndim == 3 else u8


def resize_to_max_width(img: np.ndarray, max_width: int = MAX_WIDTH) -> np.ndarray:
    """Downscale overly large images while keeping aspect ratio for fast sweeps."""
    # Leave image untouched if it already fits within max_width
    h, w = img.shape[:2]
    if w <= max_width:
        return img

    # Scale height proportionally using area interpolation
    scale = max_width / w
    new_size = (max_width, max(16, int(round(h * scale))))
    return cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)


def load_category_image(category: str) -> tuple[np.ndarray, str]:
    """Load the first image in data/images/<category>/ or an offline skimage fallback."""
    # Search data/images/<category>/ for supported image files
    folder = DATA_DIR / category
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    candidates = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts) if folder.exists() else []

    if candidates:
        path = candidates[0]
        # Prefer Student A's studio.io.load_image when available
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

    # Fall back to offline-bundled scikit-image datasets if data/images/ is empty
    if category == "natural":
        return resize_to_max_width(to_uint8(skdata.camera())), "skimage_camera (fallback)"
    if category == "text":
        return resize_to_max_width(to_uint8(skdata.text())), "skimage_text (fallback)"
    return resize_to_max_width(to_uint8(skdata.page())), "skimage_page (fallback)"


def shannon_entropy(img: np.ndarray) -> float:
    """Compute Shannon entropy in bits for a grayscale representation of img."""
    # Build normalized 256-bin histogram over pixel intensities
    gray = to_gray_u8(img)
    counts = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    probs = counts / counts.sum()
    probs = probs[probs > 0]

    # Evaluate H = -sum(p * log2(p))
    return float(-np.sum(probs * np.log2(probs)))


def count_ink_pixels(img: np.ndarray) -> int:
    """Estimate foreground ink/text pixel count via Otsu thresholding."""
    # Apply Otsu threshold and count dark foreground pixels below threshold
    gray = to_gray_u8(img)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return int(np.count_nonzero(binary))


def compute_ssim_vs_uniform(orig: np.ndarray, carved: np.ndarray) -> float:
    """Compare carved result against uniformly resized baseline at the same output size."""
    # Resize original uniformly to carved dimensions for same-shape SSIM comparison
    h_new, w_new = carved.shape[:2]
    uniform = cv2.resize(orig, (w_new, h_new), interpolation=cv2.INTER_AREA)

    # Prefer Student B's resample.metrics.score when available
    if resample_score is not None:
        return float(resample_score(uniform, carved)["ssim"])

    # Compute SSIM directly via scikit-image
    if carved.ndim == 3:
        return float(skimage_ssim(uniform, carved, data_range=255, channel_axis=-1))
    return float(skimage_ssim(uniform, carved, data_range=255))


def main() -> None:
    """Run Experiment C_01 and save figures (300 dpi) and metrics.csv."""
    # Fix random seed and ensure output directory exists
    np.random.seed(42)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load one representative image per category
    categories = ["natural", "text", "manuscript"]
    images: dict[str, tuple[np.ndarray, str]] = {cat: load_category_image(cat) for cat in categories}

    rows: list[dict[str, Any]] = []
    carved_store: dict[str, dict[float, np.ndarray]] = {cat: {} for cat in categories}

    # Sweep 10%, 20%, 30%, 50% width removal using forward energy
    for cat, (img, source_name) in images.items():
        h, w = img.shape[:2]
        orig_energy = float(compute_energy(img).mean())
        orig_entropy = shannon_entropy(img)
        orig_ink = max(1, count_ink_pixels(img))

        for ratio in SEAM_RATIOS:
            # Compute seam count and time seam carving
            n_seams = max(1, min(w - 1, int(round(w * ratio))))
            carved, elapsed_sec = time_function(carve, img, n_seams, mask=None, energy="forward")
            carved_store[cat][ratio] = carved

            # Measure energy concentration, entropy, ink retention, and SSIM vs uniform resize
            carved_energy = float(compute_energy(carved).mean())
            carved_entropy = shannon_entropy(carved)
            ink_retention = 100.0 * count_ink_pixels(carved) / orig_ink
            ssim_uniform = compute_ssim_vs_uniform(img, carved)

            rows.append({
                "image_type": cat,
                "source": source_name,
                "height": h,
                "orig_width": w,
                "carved_width": carved.shape[1],
                "n_seams": n_seams,
                "percent_removed": int(round(ratio * 100)),
                "elapsed_sec": round(elapsed_sec, 4),
                "ms_per_seam": round(1000.0 * elapsed_sec / n_seams, 3),
                "orig_mean_energy": round(orig_energy, 3),
                "carved_mean_energy": round(carved_energy, 3),
                "energy_ratio": round(carved_energy / max(orig_energy, 1e-9), 4),
                "orig_entropy": round(orig_entropy, 4),
                "carved_entropy": round(carved_entropy, 4),
                "ink_retention_pct": round(ink_retention, 2),
                "ssim_vs_uniform": round(ssim_uniform, 4),
            })

    # Write all measurements to results/C_01_seam_sweep/metrics.csv
    csv_path = RESULTS_DIR / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Figure 1: Visual comparison grid across categories and seam percentages
    fig, axes = plt.subplots(len(categories), len(SEAM_RATIOS) + 1, figsize=(15, 8.5))
    for r_idx, cat in enumerate(categories):
        orig_img, src = images[cat]
        cmap = "gray" if orig_img.ndim == 2 else None
        axes[r_idx, 0].imshow(orig_img, cmap=cmap)
        axes[r_idx, 0].set_title(f"{cat}\nOriginal ({orig_img.shape[1]}px)", fontsize=9)
        axes[r_idx, 0].axis("off")

        for c_idx, ratio in enumerate(SEAM_RATIOS, start=1):
            c_img = carved_store[cat][ratio]
            axes[r_idx, c_idx].imshow(c_img, cmap=cmap)
            pct = int(round(ratio * 100))
            axes[r_idx, c_idx].set_title(f"-{pct}% ({c_img.shape[1]}px)", fontsize=9)
            axes[r_idx, c_idx].axis("off")

    fig.suptitle("C_01 Seam Sweep: Forward-Energy Carving (10%, 20%, 30%, 50% Width Removed)", fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "figure_01_seam_sweep_grid.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Quantitative trends (runtime, energy concentration, ink retention)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    pcts = [int(round(r * 100)) for r in SEAM_RATIOS]

    for cat in categories:
        cat_rows = [row for row in rows if row["image_type"] == cat]
        axes[0].plot(pcts, [r["elapsed_sec"] for r in cat_rows], marker="o", label=cat)
        axes[1].plot(pcts, [r["energy_ratio"] for r in cat_rows], marker="s", label=cat)
        axes[2].plot(pcts, [r["ink_retention_pct"] for r in cat_rows], marker="^", label=cat)

    axes[0].set(title="Runtime vs. Seams Removed", xlabel="Width Removed (%)", ylabel="Time (s)")
    axes[1].set(title="Mean Energy Concentration", xlabel="Width Removed (%)", ylabel="Carved / Orig Mean Energy")
    axes[2].set(title="Foreground Ink Survival", xlabel="Width Removed (%)", ylabel="Ink Retained (%)")
    for ax in axes:
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()

    fig.suptitle("C_01 Quantitative Seam Sweep Metrics (Forward Energy)", fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "figure_02_seam_sweep_metrics.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"C_01 complete! Saved metrics and 2 figures (300 dpi) to {RESULTS_DIR}")


if __name__ == "__main__":
    main()