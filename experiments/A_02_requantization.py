"""Experiment A_02: requantization and false-contour analysis."""

import csv
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np

from studio.io import load_image, to_uint8
from studio.windowing import entropy, requantize, window

from resample.metrics import score


np.random.seed(42)
rng = np.random.default_rng(42)

DATA_ROOT = PROJECT_ROOT / "data" / "images"
OUTPUT_ROOT = PROJECT_ROOT / "results" / "A_02_requantization"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)


def load_sample(path: Path, kind: str) -> np.ndarray:
    image, _ = load_image(path)
    if kind == "dicom":
        return window(image, center=40, width=80)
    return to_uint8(image)


def resize_for_experiment(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(1.0, 1500 / max(height, width))
    if scale >= 1:
        return image
    import cv2
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    return cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA,
    )


def main() -> None:
    natural = sorted((DATA_ROOT / "natural").glob("*.png"))[0]
    text = sorted((DATA_ROOT / "text").glob("*.png"))[0]
    manuscript = sorted((DATA_ROOT / "manuscript").glob("*_iam_line.png"))[0]
    dicom = sorted((DATA_ROOT / "dicom").glob("*CT_small.dcm"))
    dicom = dicom[0] if dicom else sorted((DATA_ROOT / "dicom").glob("*.dcm"))[0]

    samples = [
        ("natural", "natural", natural),
        ("text", "text", text),
        ("manuscript", "manuscript", manuscript),
        ("dicom", "dicom", dicom),
    ]
    rows = []
    curves = {}

    for name, kind, path in samples:
        original = resize_for_experiment(load_sample(path, kind))
        psnr_values = []
        entropy_values = []
        images = []

        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        for index, bits in enumerate(range(8, 0, -1)):
            result = requantize(original, bits)
            metrics = score(original, result)
            rows.append([
                name,
                kind,
                bits,
                metrics["psnr"],
                metrics["ssim"],
                entropy(result),
            ])
            psnr_values.append((bits, metrics["psnr"]))
            entropy_values.append((bits, entropy(result)))
            images.append(result)
            axis = axes.ravel()[index]
            axis.imshow(result, cmap="gray", vmin=0, vmax=255)
            axis.set_title(f"{bits} bit")
            axis.set_xlabel("Column (pixels)")
            axis.set_ylabel("Row (pixels)")
            axis.set_xticks([])
            axis.set_yticks([])
        fig.suptitle(f"Requantization montage: {name}")
        fig.tight_layout()
        fig.savefig(
            OUTPUT_ROOT / f"{name}_montage.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)
        curves[name] = (psnr_values, entropy_values)

    fig, axis = plt.subplots(figsize=(8, 5))
    for name, (psnr_values, _) in curves.items():
        psnr_values = sorted(psnr_values)
        axis.plot(
            [bits for bits, _ in psnr_values],
            [value for _, value in psnr_values],
            marker="o",
            label=name,
        )
    axis.set_title("PSNR against requantization bits")
    axis.set_xlabel("Bits per pixel")
    axis.set_ylabel("PSNR (dB)")
    axis.set_xticks(range(1, 9))
    axis.grid(alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_ROOT / "psnr_vs_bits.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 5))
    for name, (_, entropy_values) in curves.items():
        entropy_values = sorted(entropy_values)
        axis.plot(
            [bits for bits, _ in entropy_values],
            [value for _, value in entropy_values],
            marker="s",
            label=name,
        )
    axis.set_title("Entropy against requantization bits")
    axis.set_xlabel("Bits per pixel")
    axis.set_ylabel("Entropy (bits/pixel)")
    axis.set_xticks(range(1, 9))
    axis.grid(alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_ROOT / "entropy_vs_bits.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    smooth = resize_for_experiment(load_sample(natural, "natural"))
    height, width = smooth.shape
    y0 = max(0, height // 3)
    y1 = min(height, height * 2 // 3)
    x0 = max(0, width // 3)
    x1 = min(width, width * 2 // 3)
    crop = smooth[y0:y1, x0:x1]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(crop, cmap="gray")
    axes[0].set_title("Original crop")
    axes[1].imshow(requantize(crop, 4), cmap="gray")
    axes[1].set_title("4-bit crop")
    axes[2].imshow(requantize(crop, 3), cmap="gray")
    axes[2].set_title("3-bit crop")
    for axis in axes:
        axis.set_xlabel("Column (pixels)")
        axis.set_ylabel("Row (pixels)")
    fig.suptitle("False-contour crop zoom")
    fig.tight_layout()
    fig.savefig(
        OUTPUT_ROOT / "false_contours_crop.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    csv_path = OUTPUT_ROOT / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "type", "bits", "psnr", "ssim", "entropy"])
        writer.writerows(rows)

    print("A_02: requantization montages and curves were written")


if __name__ == "__main__":
    main()
