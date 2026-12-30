"""Experiment A_04: manuscript text-mask evaluation."""

import csv
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import matplotlib.pyplot as plt
import numpy as np

from studio.mask import make_mask, mask_scores


np.random.seed(42)
rng = np.random.default_rng(42)

DATA_ROOT = PROJECT_ROOT / "data" / "images"
OUTPUT_ROOT = PROJECT_ROOT / "results" / "A_04_masks"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)


def resize_for_experiment(
    image: np.ndarray,
    ground_truth: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    height, width = image.shape[:2]
    scale = min(1.0, 1500 / max(height, width))
    if scale >= 1:
        return image, ground_truth
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    image = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA,
    )
    if ground_truth is not None:
        ground_truth = cv2.resize(
            ground_truth,
            (new_width, new_height),
            interpolation=cv2.INTER_NEAREST,
        )
    return image, ground_truth


def overlay_mask(
    image: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    if image.ndim == 3:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    overlay = rgb.copy()
    overlay[mask.astype(bool)] = (
        0.55 * overlay[mask.astype(bool)]
        + 0.45 * np.array([255, 0, 0])
    ).astype(np.uint8)
    return overlay


def main() -> None:
    pairs = []
    manuscript_root = DATA_ROOT / "manuscript"
    for ground_truth_path in sorted(manuscript_root.glob("*_gt.png"))[:3]:
        image_path = Path(str(ground_truth_path).replace("_gt.png", ".png"))
        if image_path.exists():
            pairs.append((image_path, ground_truth_path))
    if not pairs:
        for ground_truth_path in sorted(manuscript_root.glob("*_iam_line_gt.png"))[:3]:
            image_path = Path(str(ground_truth_path).replace("_gt.png", ".png"))
            if image_path.exists():
                pairs.append((image_path, ground_truth_path))

    rows = []
    f1_by_method_plane = {
        method: {plane: [] for plane in (8, 6, 5, 4)}
        for method in ("sauvola", "otsu")
    }
    pair_results = {}

    for image_path, gt_path in pairs:
        image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        ground_truth = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
        if image is None or ground_truth is None:
            continue
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        image, ground_truth = resize_for_experiment(image, ground_truth)

        for method in ("sauvola", "otsu"):
            for top_planes in (8, 6, 5, 4):
                predicted = make_mask(
                    image,
                    method=method,
                    top_planes=top_planes,
                    dilate_px=0,
                    min_area=20,
                )
                metrics = mask_scores(predicted, ground_truth)
                rows.append([
                    image_path.name,
                    method,
                    top_planes,
                    0,
                    metrics["precision"],
                    metrics["recall"],
                    metrics["f1"],
                ])
                f1_by_method_plane[method][top_planes].append(metrics["f1"])

                for sigma in (10, 25):
                    noisy = np.clip(
                        image.astype(np.float32)
                        + rng.normal(0, sigma, image.shape),
                        0,
                        255,
                    ).astype(np.uint8)
                    predicted = make_mask(
                        noisy,
                        method=method,
                        top_planes=top_planes,
                        dilate_px=0,
                        min_area=20,
                    )
                    metrics = mask_scores(predicted, ground_truth)
                    rows.append([
                        image_path.name,
                        method,
                        top_planes,
                        sigma,
                        metrics["precision"],
                        metrics["recall"],
                        metrics["f1"],
                    ])

        baseline = make_mask(
            image,
            method="sauvola",
            top_planes=5,
            dilate_px=0,
        )
        pair_results[image_path.name] = mask_scores(baseline, ground_truth)["f1"]

        dilated = make_mask(
            image,
            method="sauvola",
            top_planes=5,
            dilate_px=12,
        )
        cv2.imwrite(
            str(OUTPUT_ROOT / f"mask_{image_path.stem}.png"),
            dilated * 255,
        )

    fig, axis = plt.subplots(figsize=(8, 5))
    for method in ("sauvola", "otsu"):
        averages = [
            float(np.mean(f1_by_method_plane[method][plane]))
            for plane in (8, 6, 5, 4)
        ]
        axis.plot(
            [8, 6, 5, 4],
            averages,
            marker="o",
            label=method,
        )
    axis.set_title("Mask F1 against top bit planes")
    axis.set_xlabel("Top planes retained")
    axis.set_ylabel("F1")
    axis.grid(alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(
        OUTPUT_ROOT / "f1_vs_top_planes.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    if pair_results:
        success_name = max(pair_results, key=pair_results.get)
        failure_name = min(pair_results, key=pair_results.get)
        for label, selected_name in (
            ("success", success_name),
            ("failure", failure_name),
        ):
            selected_pair = next(
                (pair for pair in pairs if pair[0].name == selected_name),
                None,
            )
            if selected_pair is None:
                continue
            image_path, gt_path = selected_pair
            image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
            ground_truth = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
            if image.ndim == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            image, ground_truth = resize_for_experiment(image, ground_truth)
            mask = make_mask(
                image,
                method="sauvola",
                top_planes=5,
                dilate_px=0,
            )
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            axes[0].imshow(image, cmap="gray")
            axes[0].set_title("Manuscript")
            axes[1].imshow(mask, cmap="gray")
            axes[1].set_title("Predicted mask")
            axes[2].imshow(overlay_mask(image, ground_truth), cmap="gray")
            axes[2].set_title("Ground-truth overlay")
            for axis in axes:
                axis.set_xlabel("Column (pixels)")
                axis.set_ylabel("Row (pixels)")
            fig.suptitle(f"{label.capitalize()}: {selected_name}")
            fig.tight_layout()
            fig.savefig(
                OUTPUT_ROOT / f"{label}_case.png",
                dpi=300,
                bbox_inches="tight",
            )
            plt.close(fig)

    csv_path = OUTPUT_ROOT / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "image",
            "method",
            "top_planes",
            "noise_sigma",
            "precision",
            "recall",
            "f1",
        ])
        writer.writerows(rows)

    print("A_04: mask metrics, F1 curves, noise tests, and dilated masks were written")


if __name__ == "__main__":
    main()
