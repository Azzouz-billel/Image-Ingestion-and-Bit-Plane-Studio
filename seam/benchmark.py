"""Runtime measurement and batch benchmarking utility for BitPlaneStudio.

Purpose:
    Measure execution time of any project function and run batch seam-carving
    benchmarks across image sizes, seam counts, and energy modes, with CSV export.
Formulas:
    elapsed_sec = (1 / repeats) * sum(t_end - t_start)
    ms_per_seam = 1000 * elapsed_sec / n_seams
    theoretical_ops = n_seams * height * width   [O(K * H * W)]
Inputs:
    func / images: Callable to time, or dict mapping image names to np.ndarray images.
    seam_ratios: List of width fractions to carve (e.g., [0.1, 0.2, 0.3, 0.5]).
    energies: Tuple of energy modes to test ("backward", "forward").
    output_csv: Optional relative path to save benchmark rows as a CSV file.
Outputs:
    dict or list[dict]: Timing statistics (dimensions, n_seams, energy, elapsed_sec, ms_per_seam).
"""

import csv
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

try:
    from seam.carve import carve
except ImportError:
    from carve import carve


def time_function(
    func: Callable[..., Any],
    *args: Any,
    repeats: int = 1,
    **kwargs: Any,
) -> tuple[Any, float]:
    """Measure average runtime (in seconds) of any callable."""
    # Validate repeat count
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}.")

    # Run the function repeats times using the high-resolution perf_counter clock
    result = None
    total_sec = 0.0
    for _ in range(repeats):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        total_sec += time.perf_counter() - start

    # Return the last output alongside the mean elapsed time in seconds
    return result, total_sec / repeats


def benchmark_carve(
    image: np.ndarray,
    n_seams: int,
    mask: np.ndarray | None = None,
    energy: str = "forward",
    repeats: int = 1,
) -> dict[str, Any]:
    """Time seam carving on one image and return a structured metrics dictionary."""
    # Extract image dimensions
    h, w = image.shape[:2]

    # Time carve() using the shared high-resolution timer
    _, elapsed_sec = time_function(
        carve,
        image,
        n_seams,
        mask=mask,
        energy=energy,
        repeats=repeats,
    )

    # Compute average milliseconds per removed seam (guard against n_seams == 0)
    ms_per_seam = (1000.0 * elapsed_sec / n_seams) if n_seams > 0 else 0.0

    # Return a flat record ready for CSV logging or plotting
    return {
        "height": h,
        "width": w,
        "pixels": h * w,
        "n_seams": n_seams,
        "seam_ratio": round(n_seams / w, 4),
        "energy": energy,
        "elapsed_sec": round(elapsed_sec, 6),
        "ms_per_seam": round(ms_per_seam, 4),
    }


def run_batch_benchmark(
    images: dict[str, np.ndarray],
    seam_ratios: list[float],
    energies: tuple[str, ...] = ("backward", "forward"),
    masks: dict[str, np.ndarray] | None = None,
    repeats: int = 1,
    output_csv: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Run seam carving across multiple images, seam ratios, and energy modes."""
    # Collect one result dictionary per (image, ratio, energy) combination
    rows: list[dict[str, Any]] = []
    for name, img in images.items():
        w = img.shape[1]
        img_mask = masks.get(name) if masks is not None else None

        for ratio in seam_ratios:
            # Convert percentage of width into an integer seam count (at least 1, < w)
            n_seams = max(1, min(w - 1, int(round(w * ratio))))

            for energy in energies:
                # Benchmark this configuration and tag it with the image name
                record = benchmark_carve(
                    img,
                    n_seams=n_seams,
                    mask=img_mask,
                    energy=energy,
                    repeats=repeats,
                )
                rows.append({"image_name": name, **record})

    # Optionally write all benchmark rows to a CSV file
    if output_csv is not None and rows:
        csv_path = Path(output_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    return rows