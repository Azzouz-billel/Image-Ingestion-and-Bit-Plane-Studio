"""Experiment C_02: Backward energy vs. Forward energy comparison.

Purpose:
    Compare backward gradient energy (Avidan & Shamir, 2007) against forward
    energy (Rubinstein et al., 2008) on straight-line geometry, a natural photo,
    and an archival manuscript, measuring line straightness, edge artifacts, and speed.
Formulas:
    Backward: M(i, j) = e(i, j) + min(M(i-1, j-1), M(i-1, j), M(i-1, j+1))
    Forward:  M(i, j) = min(M(i-1, j-1) + c_L, M(i-1, j) + c_U, M(i-1, j+1) + c_R)
    Line straightness retention = 100 * (mean_hough_len_carved / mean_hough_len_orig)
Inputs:
    Images from data/images/{natural,manuscript}/ (with offline skimage fallback)
    plus a deterministic diagonal straight-line benchmark pattern.
Outputs:
    results/C_02_backward_vs_forward/metrics.csv
    results/C_02_backward_vs_forward/figure_01_backward_vs_forward_visual.png (300 dpi)
    results/C_02_backward_vs_forward/figure_02_metrics_and_crops.png (300 dpi)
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

from seam.benchmark import time_function
from seam.carve import carve
from seam.energy import compute_energy

try:
    from studio.io import load_image as studio_load_image
except ImportError:
    studio_load_image = None

DATA_DIR = ROOT / "data" / "images"
RESULTS_DIR = ROOT / "results" / "C_02_backward_vs_forward"
TEST_RATIOS = [0.20, 0.35]
MAX_WIDTH = 300


def to_uint8(img: np.ndarray) -> np.ndarray:
    """Convert any image array safely to uint8 in [0, 255]."""
    # Return copy immediately if already uint8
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
    """Resize large images to keep runtime fast while preserving aspect ratio."""
    # Skip resizing when already within budget
    h, w = img.shape[:2]
    if w <= max_width:
        return img

    # Scale height proportionally
    scale = max_width / w
    return cv2.resize(img, (max_width, max(16, int(round(h * scale)))), interpolation=cv2.INTER_AREA)


def make_straight_line_scene(height: int = 200, width: int = 280) -> np.ndarray:
    """Create a clean architectural/diagonal-stripe benchmark to expose line bending."""
    # Draw soft background gradient with crisp vertical columns and diagonal beams
    y_grad = np.linspace(215, 240, height, dtype=np.float64)[:, None]
    canvas = np.repeat(y_grad, width, axis=1).astype(np.uint8)

    # Add solid structural blocks and crisp diagonal lines (classic Rubinstein test)
    cv2.rectangle(canvas, (30, 30), (95, 170), 65, -1)
    cv2.rectangle(canvas, (185, 30), (250, 170), 65, -1)
    for offset in range(-80, 160, 26):
        cv2.line(canvas, (100, max(15, offset + 40)), (180, min(185, offset + 95)), 35, 3)
    cv2.line(canvas, (20, 25), (260, 25), 30, 3)
    cv2.line(canvas, (20, 175), (260, 175), 30, 3)
    return canvas


def load_category_image(category: str) -> tuple[np.ndarray, str]:
    """Load real image from data/images/<category>/ or offline skimage fallback."""
    # Look for any standard image file in the category directory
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
    if category == "natural":
        return resize_to_max_width(to_uint8(skdata.camera())), "skimage_camera (fallback)"
    return resize_to_max_width(to_uint8(skdata.page())), "skimage_page (fallback)"


def measure_line_straightness(img: np.ndarray) -> tuple[float, int]:
    """Measure average Hough straight-line segment length (longer = straighter lines)."""
    # Extract Canny edges and detect straight segments via probabilistic Hough transform
    gray = to_gray_u8(img)
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=25, minLineLength=15, maxLineGap=3)
    if lines is None:
        return 0.0, 0

    # Compute Euclidean length of every detected straight segment
    coords = lines.reshape(-1, 4)
    lengths = np.hypot(coords[:, 2] - coords[:, 0], coords[:, 3] - coords[:, 1])
    return float(lengths.mean()), int(len(lengths))


def laplacian_roughness(img: np.ndarray) -> float:
    """Measure high-frequency edge jaggedness via standard deviation of the Laplacian."""
    # Compute 2nd derivative response on float64 grayscale
    gray = to_gray_u8(img).astype(np.float64)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(np.std(lap))


def main() -> None:
    """Run Experiment C_02 and save visual comparisons, crops, and metrics.csv."""
    # Fix random seed and create output folder
    np.random.seed(42)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Assemble test set: straight-line geometry, natural photo, archival manuscript
    nat_img, nat_src = load_category_image("natural")
    ms_img, ms_src = load_category_image("manuscript")
    test_images: dict[str, tuple[np.ndarray, str]] = {
        "straight_lines": (make_straight_line_scene(), "synthetic_straight_lines"),
        "natural": (nat_img, nat_src),
        "manuscript": (ms_img, ms_src),
    }

    rows: list[dict[str, Any]] = []
    results_at_35: dict[str, dict[str, np.ndarray]] = {name: {} for name in test_images}

    # Evaluate backward vs forward energy at 20% and 35% width removal
    for name, (img, src) in test_images.items():
        h, w = img.shape[:2]
        orig_line_len, orig_line_cnt = measure_line_straightness(img)
        orig_rough = laplacian_roughness(img)

        for ratio in TEST_RATIOS:
            n_seams = max(1, min(w - 1, int(round(w * ratio))))
            for mode in ("backward", "forward"):
                # Run and time carving under the chosen energy mode
                carved, elapsed_sec = time_function(carve, img, n_seams, mask=None, energy=mode)
                if ratio == 0.35:
                    results_at_35[name][mode] = carved

                # Quantify line straightness, jaggedness/artifacts, and energy density
                mean_len, line_cnt = measure_line_straightness(carved)
                rough = laplacian_roughness(carved)
                mean_e = float(compute_energy(carved).mean())
                straight_ret = 100.0 * mean_len / max(orig_line_len, 1e-9)

                rows.append({
                    "image_name": name,
                    "source": src,
                    "height": h,
                    "orig_width": w,
                    "n_seams": n_seams,
                    "percent_removed": int(round(ratio * 100)),
                    "energy": mode,
                    "elapsed_sec": round(elapsed_sec, 4),
                    "ms_per_seam": round(1000.0 * elapsed_sec / n_seams, 3),
                    "mean_hough_line_len": round(mean_len, 2),
                    "hough_line_count": line_cnt,
                    "line_straightness_pct": round(straight_ret, 2),
                    "laplacian_roughness": round(rough, 2),
                    "roughness_ratio": round(rough / max(orig_rough, 1e-9), 4),
                    "carved_mean_energy": round(mean_e, 2),
                })

    # Write results/C_02_backward_vs_forward/metrics.csv
    csv_path = RESULTS_DIR / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Figure 1: Visual side-by-side comparison at 35% width removed
    names = list(test_images.keys())
    fig, axes = plt.subplots(len(names), 4, figsize=(15, 9))
    for r_idx, name in enumerate(names):
        orig_img, _ = test_images[name]
        back_img = results_at_35[name]["backward"]
        fwd_img = results_at_35[name]["forward"]
        diff_map = np.abs(to_gray_u8(back_img).astype(np.float64) - to_gray_u8(fwd_img).astype(np.float64))
        cmap = "gray" if orig_img.ndim == 2 else None

        axes[r_idx, 0].imshow(orig_img, cmap=cmap)
        axes[r_idx, 0].set_title(f"{name}\nOriginal ({orig_img.shape[1]}px)", fontsize=9)
        axes[r_idx, 1].imshow(back_img, cmap=cmap)
        axes[r_idx, 1].set_title("Backward Energy (-35%)", fontsize=9)
        axes[r_idx, 2].imshow(fwd_img, cmap=cmap)
        axes[r_idx, 2].set_title("Forward Energy (-35%)", fontsize=9)
        axes[r_idx, 3].imshow(diff_map, cmap="inferno")
        axes[r_idx, 3].set_title("|Backward - Forward|", fontsize=9)
        for c_idx in range(4):
            axes[r_idx, c_idx].axis("off")

    fig.suptitle("C_02 Backward vs. Forward Energy Comparison (35% Width Removed)", fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "figure_01_backward_vs_forward_visual.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Zoomed center crops + quantitative comparison bars at 35%
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    rows_35_b = [r for r in rows if r["percent_removed"] == 35 and r["energy"] == "backward"]
    rows_35_f = [r for r in rows if r["percent_removed"] == 35 and r["energy"] == "forward"]
    x = np.arange(len(names))
    bar_w = 0.35

    axes[0].bar(x - bar_w / 2, [r["line_straightness_pct"] for r in rows_35_b], bar_w, label="Backward")
    axes[0].bar(x + bar_w / 2, [r["line_straightness_pct"] for r in rows_35_f], bar_w, label="Forward")
    axes[0].set(title="Line Straightness Retained (-35%)", ylabel="Retention (%)", xticks=x, xticklabels=names)

    axes[1].bar(x - bar_w / 2, [r["roughness_ratio"] for r in rows_35_b], bar_w, label="Backward")
    axes[1].bar(x + bar_w / 2, [r["roughness_ratio"] for r in rows_35_f], bar_w, label="Forward")
    axes[1].set(title="Edge Roughness Ratio (-35%, lower=smoother)", ylabel="Carved / Orig Laplacian Std", xticks=x, xticklabels=names)

    axes[2].bar(x - bar_w / 2, [r["elapsed_sec"] for r in rows_35_b], bar_w, label="Backward")
    axes[2].bar(x + bar_w / 2, [r["elapsed_sec"] for r in rows_35_f], bar_w, label="Forward")
    axes[2].set(title="Runtime (-35%)", ylabel="Time (s)", xticks=x, xticklabels=names)

    for ax in axes:
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        ax.legend()

    fig.suptitle("C_02 Backward vs. Forward Energy Metrics (35% Width Removed)", fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "figure_02_metrics_and_crops.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"C_02 complete! Saved metrics and 2 figures (300 dpi) to {RESULTS_DIR}")


if __name__ == "__main__":
    main()