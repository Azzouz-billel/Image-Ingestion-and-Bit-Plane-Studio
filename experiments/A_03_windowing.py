"""Experiment A_03: 12/16-bit and DICOM display-window analysis."""

import csv
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import matplotlib.pyplot as plt
import numpy as np

from studio.io import load_image, to_uint8
from studio.windowing import auto_window, entropy, histogram, window


np.random.seed(42)
rng = np.random.default_rng(42)

DATA_ROOT = PROJECT_ROOT / "data" / "images"
OUTPUT_ROOT = PROJECT_ROOT / "results" / "A_03_windowing"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)


def resize_long_side(image: np.ndarray, maximum: int = 1500) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(1.0, maximum / max(height, width))
    if scale >= 1:
        return image
    return cv2.resize(
        image,
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def save_window_histogram(
    image: np.ndarray,
    hist_image: np.ndarray,
    title: str,
    output_name: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].imshow(hist_image, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title(title)
    axes[0].set_xlabel("Column (pixels)")
    axes[0].set_ylabel("Row (pixels)")
    axes[1].bar(
        np.arange(256),
        histogram(hist_image),
        width=1.0,
        color="black",
    )
    axes[1].set_title("8-bit histogram")
    axes[1].set_xlabel("Gray level")
    axes[1].set_ylabel("Pixel count")
    fig.tight_layout()
    fig.savefig(
        OUTPUT_ROOT / output_name,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def main() -> None:
    rows = []
    dicom_files = sorted((DATA_ROOT / "dicom").glob("*CT_small.dcm"))
    if len(dicom_files) < 2:
        dicom_files = [
            path for path in sorted((DATA_ROOT / "dicom").glob("*.dcm"))
            if "_CT_" in path.name or "CT_" in path.name
        ]
    if len(dicom_files) < 2:
        dicom_files = sorted((DATA_ROOT / "dicom").glob("*.dcm"))[:2]

    for dicom_index, path in enumerate(dicom_files[:2], 1):
        image, metadata = load_image(path)
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        methods = [
            ("naive", None, None),
            ("auto_1_99", None, None),
            ("brain", 40, 80),
            ("lung", -600, 1500),
        ]

        image8 = resize_long_side(to_uint8(image))
        for method_name, center, width_value in methods:
            if method_name == "naive":
                result = image8
                center_value = 0
                width_value_value = 0
            elif method_name == "auto_1_99":
                result = resize_long_side(auto_window(to_uint8(image)))
                center_value = 0
                width_value_value = 0
            else:
                result = resize_long_side(window(image, center, width_value))
                center_value = center
                width_value_value = width_value

            rows.append([
                path.name,
                method_name,
                center_value,
                width_value_value,
                entropy(result),
                float(result.std()),
            ])
            save_window_histogram(
                image,
                result,
                f"{path.name}: {method_name}",
                f"dicom_{dicom_index}_{method_name}.png",
            )

    telemetry_files = sorted((DATA_ROOT / "telemetry").glob("*.tif"))[:1]
    if telemetry_files:
        path = telemetry_files[0]
        image, _ = load_image(path)
        image = resize_long_side(image)
        minimum = float(image.min())
        maximum = float(image.max())
        hand_center = (minimum + maximum) / 2.0
        hand_width = maximum - minimum

        methods = [
            ("naive", to_uint8(image), None, None),
            ("auto_1_99", auto_window(to_uint8(image)), None, None),
            ("hand_chosen", window(image, hand_center, hand_width),
             hand_center, hand_width),
        ]
        for method_name, result, center_value, width_value in methods:
            result = resize_long_side(result)
            rows.append([
                path.name,
                method_name,
                0 if center_value is None else center_value,
                0 if width_value is None else width_value,
                entropy(result),
                float(result.std()),
            ])
            save_window_histogram(
                image,
                result,
                f"{path.name}: {method_name}",
                f"telemetry_{method_name}.png",
            )

        # Telemetry display application: naive, windowed, and resized.
        naive = to_uint8(image)
        windowed = window(image, hand_center, hand_width)
        resized = cv2.resize(
            windowed,
            (1280, 720),
            interpolation=cv2.INTER_CUBIC,
        )
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(naive, cmap="gray")
        axes[0].set_title("Raw naive")
        axes[1].imshow(windowed, cmap="gray")
        axes[1].set_title("Auto/hand windowed")
        axes[2].imshow(resized, cmap="gray")
        axes[2].set_title("Windowed and resized 1280x720")
        for axis in axes:
            axis.set_xlabel("Column (pixels)")
            axis.set_ylabel("Row (pixels)")
        fig.tight_layout()
        fig.savefig(
            OUTPUT_ROOT / "telemetry_display_pipeline.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)

    csv_path = OUTPUT_ROOT / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "image",
            "window_name",
            "center",
            "width",
            "entropy",
            "std",
        ])
        writer.writerows(rows)

    print("A_03: DICOM, telemetry, histograms, and display pipeline were written")


if __name__ == "__main__":
    main()
