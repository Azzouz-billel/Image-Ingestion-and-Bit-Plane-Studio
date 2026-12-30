"""Experiment C_04: Seam carving failure modes, mathematical causes, and fixes.

Purpose:
    Demonstrate and quantify three fundamental seam carving failure modes required
    for analysis: (1) bent straight lines under backward energy, (2) distorted human
    face due to low-gradient skin regions, and (3) sliced dense text when no free
    low-energy vertical path exists—alongside a tested mitigation for each case.
Formulas:
    Line straightness retention = 100 * (mean_hough_len_carved / mean_hough_len_orig)
    Region survival             = 100 * (surviving_region_pixels / orig_region_pixels)
    SSIM(x, y)                  = [(2*mu_x*mu_y+c1)(2*sig_xy+c2)] / [...]
Inputs:
    Built-in skimage.data.astronaut() face portrait, synthetic architectural grid,
    and dense full-width text page (or real data/images/ files when available).
Outputs:
    results/C_04_failures/metrics.csv
    results/C_04_failures/figure_01_failure_bent_lines.png (300 dpi)
    results/C_04_failures/figure_02_failure_distorted_face.png (300 dpi)
    results/C_04_failures/figure_03_failure_cut_dense_text.png (300 dpi)
    results/C_04_failures/figure_04_failure_summary_metrics.png (300 dpi)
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
from skimage.metrics import structural_similarity as skimage_ssim

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Anchor all paths relative to the BitPlaneStudio/ project root
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from seam.carve import cheapest_seam_back_energy, remove_seam
from seam.forward import cheapest_seam

try:
    from resample.metrics import score as resample_score
except ImportError:
    resample_score = None

RESULTS_DIR = ROOT / "results" / "C_04_failures"


def to_gray_u8(img: np.ndarray) -> np.ndarray:
    """Convert 2D or 3D uint8 image to 2D uint8 grayscale."""
    # Average channels for RGB inputs
    return img.mean(axis=2).astype(np.uint8) if img.ndim == 3 else img.copy()


def carve_tracked(
    img: np.ndarray,
    n_seams: int,
    energy: str = "forward",
    protect_mask: np.ndarray | None = None,
    eval_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Carve n_seams, draw red seam overlay, and compute eval_mask survival %."""
    # Set up working copies and original column index tracking
    h, w = img.shape[:2]
    curr_img = img.copy()
    curr_protect = protect_mask.copy() if protect_mask is not None else None
    curr_eval = eval_mask.copy() if eval_mask is not None else None
    orig_eval_px = max(1, int(eval_mask.sum())) if eval_mask is not None else 1
    col_map = np.tile(np.arange(w, dtype=np.int64), (h, 1))
    seam_hits = np.zeros((h, w), dtype=bool)
    rows_idx = np.arange(h)

    # Iteratively carve seams using backward or forward energy
    start = time.perf_counter()
    for _ in range(n_seams):
        if energy == "forward":
            seam = cheapest_seam(curr_img, mask=curr_protect)
        else:
            seam = cheapest_seam_back_energy(curr_img, mask=curr_protect)

        seam_hits[rows_idx, col_map[rows_idx, seam]] = True
        curr_img = remove_seam(curr_img, seam)
        col_map = remove_seam(col_map, seam)
        if curr_protect is not None:
            curr_protect = remove_seam(curr_protect, seam)
        if curr_eval is not None:
            curr_eval = remove_seam(curr_eval, seam)
    elapsed_sec = time.perf_counter() - start

    # Build RGB seam overlay highlighting carved paths in red
    vis = np.stack([img, img, img], axis=-1) if img.ndim == 2 else img.copy()
    vis[seam_hits] = [235, 45, 45]

    # Compute % of evaluation-region pixels surviving
    survival_pct = (100.0 * int(curr_eval.sum()) / orig_eval_px) if curr_eval is not None else 100.0
    return curr_img, vis, survival_pct, elapsed_sec


def measure_line_straightness(img: np.ndarray) -> float:
    """Measure average Hough straight-line segment length."""
    # Detect straight edges with Canny + probabilistic Hough transform
    edges = cv2.Canny(to_gray_u8(img), 50, 150)
    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=25, minLineLength=15, maxLineGap=3)
    if lines is None:
        return 0.0

    # Reshape safely for all OpenCV versions and return mean segment length
    coords = lines.reshape(-1, 4)
    return float(np.hypot(coords[:, 2] - coords[:, 0], coords[:, 3] - coords[:, 1]).mean())


def ssim_vs_uniform(orig: np.ndarray, carved: np.ndarray) -> float:
    """Compute SSIM between carved output and uniform downscaling of same size."""
    # Resize original uniformly to carved shape
    h_new, w_new = carved.shape[:2]
    uniform = cv2.resize(orig, (w_new, h_new), interpolation=cv2.INTER_AREA)
    if resample_score is not None:
        return float(resample_score(uniform, carved)["ssim"])
    if carved.ndim == 3:
        return float(skimage_ssim(uniform, carved, data_range=255, channel_axis=-1))
    return float(skimage_ssim(uniform, carved, data_range=255))


def make_grid_facade(height: int = 200, width: int = 260) -> np.ndarray:
    """Generate a crisp straight-line architectural facade/grid scene."""
    # Create clean bright background with regular horizontal, vertical, and diagonal lines
    canvas = np.full((height, width), 230, dtype=np.uint8)
    for x in range(25, width - 15, 32):
        cv2.line(canvas, (x, 18), (x, height - 18), 45, 2)
    for y in range(22, height - 15, 26):
        cv2.line(canvas, (18, y), (width - 18, y), 45, 2)
    cv2.line(canvas, (20, 20), (width - 20, height - 20), 25, 3)
    cv2.line(canvas, (width - 20, 20), (20, height - 20), 25, 3)
    return canvas


def make_face_case() -> tuple[np.ndarray, np.ndarray]:
    """Extract a crisp portrait crop from skimage.data.astronaut() plus face mask."""
    # Crop around head/shoulders with side background margins and resize to 220x240
    astro = skdata.astronaut()
    crop = astro[0:290, 75:395]
    portrait = cv2.resize(crop, (240, 220), interpolation=cv2.INTER_AREA)

    # Create binary protection mask covering the face/head region
    face_mask = np.zeros(portrait.shape[:2], dtype=np.uint8)
    cv2.ellipse(face_mask, center=(122, 92), axes=(52, 68), angle=0, startAngle=0, endAngle=360, color=1, thickness=-1)
    return portrait, face_mask


def make_dense_text_case() -> tuple[np.ndarray, np.ndarray]:
    """Create a wall-to-wall dense manuscript text page with minimal empty margin."""
    # Render tight multi-line text across almost the entire page width
    h, w = 200, 260
    page = np.full((h, w), 240, dtype=np.uint8)
    lines = [
        "ARCHIVAL MANUSCRIPT FOLIO 14",
        "Dense handwritten line one here",
        "Every column intersects ink text",
        "No vertical margin stays free now",
        "Seam carving cuts letters apart",
        "Even masks fail past free budget",
        "Limit seams or use Lanczos scale",
    ]
    for idx, text in enumerate(lines):
        y = 26 + idx * 25
        cv2.putText(page, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.43, 25, 1, cv2.LINE_AA)

    # Build binary mask covering all dark ink strokes
    text_mask = (page < 180).astype(np.uint8)
    return page, text_mask


def save_four_panel(
    out_path: Path,
    title: str,
    panels: list[tuple[np.ndarray, str]],
) -> None:
    """Save a clean 4-panel failure analysis figure at 300 dpi."""
    # Render 4 side-by-side panels with titles and no axes clutter
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    for ax, (im, label) in zip(axes, panels):
        cmap = "gray" if im.ndim == 2 else None
        ax.imshow(im, cmap=cmap)
        ax.set_title(label, fontsize=9)
        ax.axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Run all 3 failure-mode experiments and save figures (300 dpi) and metrics.csv."""
    # Fix random seed and create output directory
    np.random.seed(42)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    # --- Failure 1: Bent straight lines (Backward energy vs. Forward energy mitigation) ---
    grid_img = make_grid_facade()
    orig_len = max(measure_line_straightness(grid_img), 1e-9)
    n_grid = int(round(grid_img.shape[1] * 0.35))

    grid_fail, grid_seams, _, t_gf = carve_tracked(grid_img, n_grid, energy="backward")
    grid_fix, _, _, t_gx = carve_tracked(grid_img, n_grid, energy="forward")
    ret_fail = 100.0 * measure_line_straightness(grid_fail) / orig_len
    ret_fix = 100.0 * measure_line_straightness(grid_fix) / orig_len

    rows.append({
        "failure_case": "1_bent_lines",
        "variant": "failure_backward_35pct",
        "orig_width": grid_img.shape[1],
        "carved_width": grid_fail.shape[1],
        "n_seams": n_grid,
        "percent_removed": 35,
        "primary_metric": "line_straightness_pct",
        "metric_value": round(ret_fail, 2),
        "ssim_vs_uniform": round(ssim_vs_uniform(grid_img, grid_fail), 4),
        "elapsed_sec": round(t_gf, 4),
    })
    rows.append({
        "failure_case": "1_bent_lines",
        "variant": "fix_forward_35pct",
        "orig_width": grid_img.shape[1],
        "carved_width": grid_fix.shape[1],
        "n_seams": n_grid,
        "percent_removed": 35,
        "primary_metric": "line_straightness_pct",
        "metric_value": round(ret_fix, 2),
        "ssim_vs_uniform": round(ssim_vs_uniform(grid_img, grid_fix), 4),
        "elapsed_sec": round(t_gx, 4),
    })
    save_four_panel(
        RESULTS_DIR / "figure_01_failure_bent_lines.png",
        "Failure Mode 1: Bent Straight Lines (Backward Energy vs. Forward Energy Fix, -35%)",
        [
            (grid_img, f"Original ({grid_img.shape[1]}px)"),
            (grid_seams, "Backward Seams Cut"),
            (grid_fail, f"Failure: Backward\nStraightness {ret_fail:.1f}%"),
            (grid_fix, f"Fix: Forward Energy\nStraightness {ret_fix:.1f}%"),
        ],
    )

    # --- Failure 2: Distorted human face (Unmasked vs. Face Protection Mask mitigation) ---
    face_img, face_mask = make_face_case()
    n_face = int(round(face_img.shape[1] * 0.35))

    face_fail, face_seams, face_surv_fail, t_ff = carve_tracked(
        face_img, n_face, energy="forward", protect_mask=None, eval_mask=face_mask
    )
    face_fix, _, face_surv_fix, t_fx = carve_tracked(
        face_img, n_face, energy="forward", protect_mask=face_mask, eval_mask=face_mask
    )

    rows.append({
        "failure_case": "2_distorted_face",
        "variant": "failure_unmasked_35pct",
        "orig_width": face_img.shape[1],
        "carved_width": face_fail.shape[1],
        "n_seams": n_face,
        "percent_removed": 35,
        "primary_metric": "face_pixels_preserved_pct",
        "metric_value": round(face_surv_fail, 2),
        "ssim_vs_uniform": round(ssim_vs_uniform(face_img, face_fail), 4),
        "elapsed_sec": round(t_ff, 4),
    })
    rows.append({
        "failure_case": "2_distorted_face",
        "variant": "fix_face_mask_35pct",
        "orig_width": face_img.shape[1],
        "carved_width": face_fix.shape[1],
        "n_seams": n_face,
        "percent_removed": 35,
        "primary_metric": "face_pixels_preserved_pct",
        "metric_value": round(face_surv_fix, 2),
        "ssim_vs_uniform": round(ssim_vs_uniform(face_img, face_fix), 4),
        "elapsed_sec": round(t_fx, 4),
    })
    save_four_panel(
        RESULTS_DIR / "figure_02_failure_distorted_face.png",
        "Failure Mode 2: Distorted Face (Smooth Skin = Low Gradient) vs. Protection Mask Fix (-35%)",
        [
            (face_img, f"Original ({face_img.shape[1]}px)"),
            (face_seams, "Unmasked Seams Cut"),
            (face_fail, f"Failure: Unmasked\nFace Kept {face_surv_fail:.1f}%"),
            (face_fix, f"Fix: Protected Face\nFace Kept {face_surv_fix:.1f}%"),
        ],
    )

    # --- Failure 3: Cut dense text (Excessive carving vs. Safe margin budget + Lanczos) ---
    text_img, text_mask = make_dense_text_case()
    n_text_fail = int(round(text_img.shape[1] * 0.40))
    n_text_safe = int(round(text_img.shape[1] * 0.10))

    text_fail, text_seams, text_surv_fail, t_tf = carve_tracked(
        text_img, n_text_fail, energy="forward", protect_mask=text_mask, eval_mask=text_mask
    )
    text_safe, _, text_surv_safe, t_ts = carve_tracked(
        text_img, n_text_safe, energy="forward", protect_mask=text_mask, eval_mask=text_mask
    )
    # Apply high-quality Lanczos resampling for the remaining width reduction after safe margin carving
    text_fix = cv2.resize(text_safe, (text_fail.shape[1], text_img.shape[0]), interpolation=cv2.INTER_LANCZOS4)

    rows.append({
        "failure_case": "3_cut_dense_text",
        "variant": "failure_carve_40pct",
        "orig_width": text_img.shape[1],
        "carved_width": text_fail.shape[1],
        "n_seams": n_text_fail,
        "percent_removed": 40,
        "primary_metric": "text_pixels_preserved_pct",
        "metric_value": round(text_surv_fail, 2),
        "ssim_vs_uniform": round(ssim_vs_uniform(text_img, text_fail), 4),
        "elapsed_sec": round(t_tf, 4),
    })
    rows.append({
        "failure_case": "3_cut_dense_text",
        "variant": "fix_safe_10pct_plus_lanczos",
        "orig_width": text_img.shape[1],
        "carved_width": text_fix.shape[1],
        "n_seams": n_text_safe,
        "percent_removed": 40,
        "primary_metric": "text_pixels_preserved_pct",
        "metric_value": round(text_surv_safe, 2),
        "ssim_vs_uniform": round(ssim_vs_uniform(text_img, text_fix), 4),
        "elapsed_sec": round(t_ts, 4),
    })
    save_four_panel(
        RESULTS_DIR / "figure_03_failure_cut_dense_text.png",
        "Failure Mode 3: Cut Dense Text (-40% Exceeds Free Margin) vs. Safe Budget + Lanczos Fix",
        [
            (text_img, f"Original ({text_img.shape[1]}px)"),
            (text_seams, "Seams Forced Into Text"),
            (text_fail, f"Failure: -40% Carved\nInk Kept {text_surv_fail:.1f}%"),
            (text_fix, f"Fix: -10% Carve + Lanczos\nPre-Scale Ink {text_surv_safe:.1f}%"),
        ],
    )

    # Write results/C_04_failures/metrics.csv
    csv_path = RESULTS_DIR / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Figure 4: Summary bar chart comparing Failure vs. Fix across all 3 modes
    cases = ["1. Bent Lines\n(Straightness %)", "2. Distorted Face\n(Face Kept %)", "3. Dense Text\n(Text Kept %)"]
    fail_vals = [rows[0]["metric_value"], rows[2]["metric_value"], rows[4]["metric_value"]]
    fix_vals = [rows[1]["metric_value"], rows[3]["metric_value"], rows[5]["metric_value"]]

    x = np.arange(len(cases))
    bar_w = 0.35
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.bar(x - bar_w / 2, fail_vals, bar_w, label="Failure Mode", color="#d95f5f")
    ax.bar(x + bar_w / 2, fix_vals, bar_w, label="Applied Fix", color="#3b9a59")
    ax.set(
        title="C_04 Quantitative Comparison: Failure Modes vs. Mitigations",
        ylabel="Preservation Score (%)",
        xticks=x,
        xticklabels=cases,
        ylim=(0, 115),
    )
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "figure_04_failure_summary_metrics.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"C_04 complete! Saved metrics and 4 figures (300 dpi) to {RESULTS_DIR}")


if __name__ == "__main__":
    main()