# Image Resampling Module & Validation Suite (Part B)

A modular Python implementation of **custom separable Lanczos resampling** paired with a unified wrapper for OpenCV baselines (`nearest`, `bilinear`, `bicubic`), configurable Gaussian anti-aliasing, and a 5-experiment empirical validation suite (**B_01–B_05**).

---

## Project Structure

```
resample/
├── antialias.py          # Gaussian low-pass pre-filter for downscaling
├── lanczos.py            # Custom separable 1D Lanczos kernel (pixel-center aligned)
├── interp.py             # Unified resize() wrapper routing to OpenCV or custom Lanczos
├── metrics.py            # MSE, PSNR, SSIM, and Shannon Entropy
├── B_01_roundtrip.py     # Downscale -> upscale reconstruction quality
├── B_02_antialias.py     # Downscaling with vs. without Gaussian anti-aliasing
├── B_03_upscale.py       # Upscaling sharpness & entropy (2x, 4x)
├── B_04_runtime.py       # Execution time benchmark across resolutions
├── B_05_ringing.py       # Gibbs ringing (overshoot/undershoot) on a step edge
├── README_B.md           # Project documentation & results summary
└── results/              # Generated CSV tables and comparison figures



## How to Run

Run the experiment scripts directly from inside `resample/` (or as modules from its parent folder):

```
cd resample
python B_01_roundtrip.py
python B_02_antialias.py
python B_03_upscale.py
python B_04_runtime.py
python B_05_ringing.py
```

Or from the parent directory containing `resample/`:

```
python -m resample.B_01_roundtrip
python -m resample.B_02_antialias
python -m resample.B_03_upscale
python -m resample.B_04_runtime
python -m resample.B_05_ringing
```

Each script writes its metrics to `resample/results/*.csv` and its plots (where applicable) to `resample/results/*.png`

## Module Overview

- **`lanczos.py`**: Implements separable 1D horizontal and vertical resampling with pixel-center alignment, automatic kernel stretching (`filter_scale = max(1.0, ratio)`) for built-in anti-aliasing during downscaling, and weight normalization to prevent brightness drift.

- **`antialias.py`**: Applies Gaussian low-pass pre-filtering before downscaling to suppress frequencies above the new Nyquist limit.

- **`interp.py`**: Exposes a single `resize(image, method, scale, a=3, antialias=...)` interface. It routes `nearest`, `bilinear`, and `bicubic` to OpenCV (with optional `antialias`) and routes `lanczos` to the custom NumPy implementation. `a=3` (**Lanczos-3**, a 6×6 neighborhood) is the default; it is ignored by non-Lanczos methods.

- **`metrics.py`**: Computes **MSE**, **PSNR**, **SSIM**, and **Entropy** for quantitative evaluation.
