"""Experiment C_05: Runtime scaling against image size and number of seams.

Purpose:
    Benchmark seam carving execution time using seam/benchmark.py across varying
    image resolutions (H x W) and seam counts (K) for both backward and forward
    energy, verifying theoretical O(K * H * W) computational complexity.
Formulas:
    Exact work across K seams: W_ops = sum_{k=0}^{K-1} H * (W - k)
                                     = H * (K * W - K * (K - 1) / 2) = O(K * H * W)
    ms_per_seam = 1000 * elapsed_sec / K
Inputs:
    Base image from data/images/natural/ (with offline skimage.data.camera() fallback),
    resized to target benchmark resolutions.
Outputs:
    results/C_05_runtime/metrics.csv
    results/C_05_runtime/figure_01_runtime_vs_size.png (300 dpi)
    results/C_05_runtime/figure_02_runtime_vs_seams.png (300 dpi)
"""

import csv
import sys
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

from seam.benchmark import run_batch_benchmark

try:
    from studio.io import load_image as studio_load_image
except ImportError:
    studio_load_image = None

DATA_DIR = ROOT / "data" / "images"
RESULTS_DIR = ROOT / "results" / "C_05_runtime"
IMAGE_SIZES = [128, 192, 256, 320, 384]
SEAM_RATIOS = [0.10, 0.20, 0.30, 0.40, 0.50]


def load_base_image() -> np.ndarray:
    """Load a base natural image from data/images/natural/ or skimage.data.camera()."""
    # Check data/images/natural/ first for real project images
    folder = DATA_DIR / "natural"
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    candidates = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts) if folder.exists() else []

    if candidates:
        path = candidates[0]
        if studio_load_image is not None:
            img, _ = studio_load_image(str(path))
            return np.asarray(img, dtype=np.uint8)
        raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if raw is not None:
            return raw

    # Fall back to offline skimage cameraman image
    return skdata.camera().astype(np.uint8)


def exact_ops(height: int, width: int, n_seams: int) -> int:
    """Compute exact DP cell updates across K shrinking seams: sum H*(W-k)."""
    # Evaluate closed-form sum for k = 0 .. K-1
    return int(height * (n_seams * width - n_seams * (n_seams - 1) // 2))


def main() -> None:
    """Run size and seam-count runtime sweeps via seam/benchmark.py."""
    # Fix random seed and create output folder
    np.random.seed(42)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    base = load_base_image()

    # Sweep A: Vary image size (128^2 .. 384^2) at a fixed 20% width reduction
    size_images = {
        f"{s}x{s}": cv2.resize(base, (s, s), interpolation=cv2.INTER_AREA)
        for s in IMAGE_SIZES
    }
    size_rows = run_batch_benchmark(
        images=size_images,
        seam_ratios=[0.20],
        energies=("backward", "forward"),
        repeats=1,
    )
    for row in size_rows:
        row["sweep_type"] = "size_sweep"
        row["dp_cell_updates"] = exact_ops(row["height"], row["width"], row["n_seams"])

    # Sweep B: Vary seam ratio (10% .. 50%) on a fixed 256x256 image
    fixed_img = {"256x256": cv2.resize(base, (256, 256), interpolation=cv2.INTER_AREA)}
    seam_rows = run_batch_benchmark(
        images=fixed_img,
        seam_ratios=SEAM_RATIOS,
        energies=("backward", "forward"),
        repeats=1,
    )
    for row in seam_rows:
        row["sweep_type"] = "seam_sweep"
        row["dp_cell_updates"] = exact_ops(row["height"], row["width"], row["n_seams"])

    # Save combined benchmark table to results/C_05_runtime/metrics.csv
    all_rows: list[dict[str, Any]] = size_rows + seam_rows
    csv_path = RESULTS_DIR / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    # Figure 1: Runtime vs. Image Size (with fitted O(K * H * W) theoretical curve)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for mode, marker in (("backward", "o"), ("forward", "s")):
        m_rows = [r for r in size_rows if r["energy"] == mode]
        sizes = [r["width"] for r in m_rows]
        times = [r["elapsed_sec"] for r in m_rows]
        ms_seam = [r["ms_per_seam"] for r in m_rows]
        axes[0].plot(sizes, times, marker=marker, label=f"{mode.capitalize()} (measured)")
        axes[1].plot(sizes, ms_seam, marker=marker, label=f"{mode.capitalize()}")

    # Overlay theoretical O(N^3) scaling curve anchored to the 384x384 forward timing
    fwd_size = [r for r in size_rows if r["energy"] == "forward"]
    ops_arr = np.array([r["dp_cell_updates"] for r in fwd_size], dtype=np.float64)
    scale_c = fwd_size[-1]["elapsed_sec"] / ops_arr[-1]
    axes[0].plot(IMAGE_SIZES, ops_arr * scale_c, linestyle="--", color="gray", label="Theoretical O(K*H*W)")

    axes[0].set(title="Total Runtime vs. Image Size (20% Seams)", xlabel="Image Side N (N x N px)", ylabel="Elapsed Time (s)")
    axes[1].set(title="Cost per Seam vs. Image Size", xlabel="Image Side N (N x N px)", ylabel="Time per Seam (ms)")
    for ax in axes:
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()

    fig.suptitle("C_05 Runtime Scaling with Image Resolution (Backward vs. Forward Energy)", fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "figure_01_runtime_vs_size.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Runtime vs. Number of Seams on 256x256
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for mode, marker in (("backward", "o"), ("forward", "s")):
        m_rows = [r for r in seam_rows if r["energy"] == mode]
        seams = [r["n_seams"] for r in m_rows]
        times = [r["elapsed_sec"] for r in m_rows]
        ms_seam = [r["ms_per_seam"] for r in m_rows]
        axes[0].plot(seams, times, marker=marker, label=f"{mode.capitalize()}")
        axes[1].plot(seams, ms_seam, marker=marker, label=f"{mode.capitalize()}")

    axes[0].set(title="Total Runtime vs. Seams Removed (256x256)", xlabel="Number of Seams Removed (K)", ylabel="Elapsed Time (s)")
    axes[1].set(title="Average ms/Seam (Drops as Width Shrinks)", xlabel="Number of Seams Removed (K)", ylabel="Time per Seam (ms)")
    for ax in axes:
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()

    fig.suptitle("C_05 Runtime Scaling with Number of Seams (10% to 50% of Width)", fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "figure_02_runtime_vs_seams.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"C_05 complete! Saved metrics and 2 figures (300 dpi) to {RESULTS_DIR}")


if __name__ == "__main__":
    main()