"""Experiment A_01: bit-plane and Gray-code information analysis."""

import csv
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np

from studio.bitplanes import (
    extract_planes,
    from_gray_code,
    reconstruct,
    to_gray_code,
)
from studio.io import load_image, to_uint8
from studio.windowing import window

from resample.metrics import score


np.random.seed(42)
rng = np.random.default_rng(42)

DATA_ROOT = PROJECT_ROOT / "data" / "images"
OUTPUT_ROOT = PROJECT_ROOT / "results" / "A_01_bitplanes"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)


def displayed_original(path: Path, kind: str) -> np.ndarray:
    image, _ = load_image(path)
    if kind == "dicom":
        image = window(image, center=40, width=80)
    else:
        image = to_uint8(image)
    if image.ndim == 3:
        image = to_uint8(image.mean(axis=2).astype(np.float32))
    return image.astype(np.uint8)


def save_plane_grid(original: np.ndarray, name: str) -> None:
    planes = extract_planes(original)
    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    axes[0, 0].imshow(original, cmap="gray")
    axes[0, 0].set_title("Original")
    for k, plane in enumerate(planes):
        row, col = divmod(k + 1, 3)
        axes[row, col].imshow(plane * 255, cmap="gray", vmin=0, vmax=255)
        axes[row, col].set_title(f"Bit plane {k}")
    for axis in axes.ravel():
        axis.set_xlabel("Column (pixels)")
        axis.set_ylabel("Row (pixels)")
        axis.set_xticks([])
        axis.set_yticks([])
    fig.suptitle(f"Bit planes: {name}")
    fig.tight_layout()
    fig.savefig(OUTPUT_ROOT / f"{name}_planes.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    natural_files = sorted((DATA_ROOT / "natural").glob("*.png"))
    text_files = sorted((DATA_ROOT / "text").glob("*.png"))
    manuscript_files = sorted((DATA_ROOT / "manuscript").glob("*_iam_line.png"))
    dicom_files = sorted((DATA_ROOT / "dicom").glob("*CT_small.dcm"))
    if not dicom_files:
        dicom_files = sorted((DATA_ROOT / "dicom").glob("*.dcm"))

    samples = [
        ("natural_camera", "natural", natural_files[0]),
        ("text_page", "text", text_files[0]),
        ("manuscript", "manuscript", manuscript_files[0]),
        ("dicom_ct", "dicom", dicom_files[0]),
    ]

    coding_rows = []
    noise_rows = []

    for name, kind, path in samples:
        original = displayed_original(path, kind)
        save_plane_grid(original, name)

        binary_planes = extract_planes(original)
        gray_planes = extract_planes(to_gray_code(original))
        binary_values = {}
        gray_values = {}

        for m in range(1, 9):
            binary_result = reconstruct(binary_planes, m)
            metrics = score(original, binary_result)
            binary_values[m] = metrics["psnr"]
            coding_rows.append([
                name, kind, "binary", m, metrics["mse"],
                metrics["psnr"], metrics["ssim"],
            ])

            gray_result = from_gray_code(reconstruct(gray_planes, m))
            metrics = score(original, gray_result)
            gray_values[m] = metrics["psnr"]
            coding_rows.append([
                name, kind, "gray", m, metrics["mse"],
                metrics["psnr"], metrics["ssim"],
            ])

        fig, axis = plt.subplots(figsize=(8, 5))
        axis.plot(
            range(1, 9),
            [min(binary_values[m], 100) for m in range(1, 9)],
            marker="o",
            label="Binary",
        )
        axis.plot(
            range(1, 9),
            [min(gray_values[m], 100) for m in range(1, 9)],
            marker="s",
            label="Gray",
        )
        axis.set_title(f"PSNR by retained planes: {name}")
        axis.set_xlabel("Top planes retained (m)")
        axis.set_ylabel("PSNR (dB)")
        axis.set_xticks(range(1, 9))
        axis.grid(alpha=0.3)
        axis.legend()
        fig.tight_layout()
        fig.savefig(
            OUTPUT_ROOT / f"{name}_psnr.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)

        noises = [
            ("gaussian", 5),
            ("gaussian", 15),
            ("gaussian", 30),
            ("salt_pepper", 1),
            ("salt_pepper", 5),
            ("salt_pepper", 10),
        ]
        for noise_type, level in noises:
            if noise_type == "gaussian":
                noisy = np.clip(
                    original.astype(np.float32)
                    + rng.normal(0, level, original.shape),
                    0,
                    255,
                )
                noisy = np.round(noisy).astype(np.uint8)
            else:
                probability = level / 100.0
                noisy = original.copy()
                random_values = rng.random(original.shape)
                noisy[random_values < probability / 2] = 0
                noisy[random_values > 1 - probability / 2] = 255

            noisy_planes = extract_planes(noisy)
            for k, plane in enumerate(noisy_planes):
                changed = np.mean(plane != binary_planes[k])
                noise_rows.append([name, noise_type, level, k, float(changed)])

    noise_plot, axis = plt.subplots(figsize=(8, 5))
    for name in dict.fromkeys(row[0] for row in noise_rows):
        for noise_type in ("gaussian", "salt_pepper"):
            levels = sorted({
                row[2] for row in noise_rows
                if row[0] == name and row[1] == noise_type
            })
            for level in levels:
                fractions = [
                    row[4] for row in noise_rows
                    if row[0] == name
                    and row[1] == noise_type
                    and row[2] == level
                ]
                axis.plot(
                    range(8),
                    fractions,
                    marker=".",
                    label=f"{name} {noise_type} {level}",
                )
    axis.set_title("Bit-plane sensitivity to noise")
    axis.set_xlabel("Bit plane k")
    axis.set_ylabel("Fraction of flipped bits")
    axis.set_xticks(range(8))
    axis.grid(alpha=0.3)
    noise_plot.tight_layout()
    noise_plot.savefig(
        OUTPUT_ROOT / "noise_bit_flips.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(noise_plot)

    csv_path = OUTPUT_ROOT / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "type", "coding", "m", "mse", "psnr", "ssim"])
        writer.writerows(coding_rows)
        writer.writerow([])
        writer.writerow(["image", "noise_type", "noise_level", "plane", "bit_flip_fraction"])
        writer.writerows(noise_rows)

    print(
        "A_01: binary and Gray-plane reconstructions "
        "and noise sensitivity were written"
    )


if __name__ == "__main__":
    main()
