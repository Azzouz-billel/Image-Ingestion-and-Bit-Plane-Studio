# README_C — Student C (RAID): Seam Carving Core & Benchmarks

**Project:** Image Ingestion & Bit-Plane Studio (`BitPlaneStudio`)  
**Student:** RAID (Student C)  
**Module:** Content-Aware Image Resizing — Seam Carving (Backward Energy, Forward Energy, Protection Masks, Benchmarking)  
**Application:** Archival Manuscripts (consuming Student A's text protection masks)

---

## 1. Files Included

### Core Module (`seam/`)
- `seam/energy.py` — Computes 3×3 Sobel partial derivatives (`partial_derivatives`) and the backward gradient energy map `e(i, j) = |dI/dx| + |dI/dy|` with optional protection mask penalty (`compute_energy`, where `mask == 1` sets energy to `1e9`).
- `seam/forward.py` — Implements Rubinstein et al. (2008) forward-energy dynamic programming (`table_M`) using transition costs `c_L`, `c_U`, `c_R` (vectorized across columns per row) and backtracking (`cheapest_seam`).
- `seam/carve.py` — Implements backward-energy DP (`table_M_back_energy`, `cheapest_seam_back_energy`), vectorized 2D/3D seam deletion (`remove_seam`), and the team-standard public API:
  ```python
  carve(image, n_seams, mask=None, energy="forward") -> image
  ```
  Automatically keeps the protection mask aligned with the image across every seam removal iteration.
- `seam/benchmark.py` — Shared runtime measurement and batch benchmarking utility (`time_function`, `benchmark_carve`, `run_batch_benchmark`) with CSV export.

### Experiment Scripts (`experiments/`)
- `experiments/C_01_seam_sweep.py` — Width reduction sweep (10%, 20%, 30%, 50%) across natural, text, and manuscript images.
- `experiments/C_02_backward_vs_forward.py` — Head-to-head comparison of backward vs. forward energy at 20% and 35% width removal.
- `experiments/C_03_mask_effect.py` — Comparison of seam carving with vs. without a binary text protection mask (`1 = protect`) on archival manuscripts and text pages.
- `experiments/C_04_failures.py` — Analysis of 3 failure modes (bent straight lines, distorted face, cut dense text) and tested mitigations.
- `experiments/C_05_runtime.py` — Runtime scaling benchmarks against image resolution (`128×128` to `384×384`) and seam count (`10%` to `50%`) compared against theoretical `O(K * H * W)`.

---

## 2. How to Run

**Requirements:** Python 3.10+ with packages from `requirements.txt` (`numpy`, `scipy`, `opencv-python`, `scikit-image`, `matplotlib`, `pydicom`).

Run every experiment from the `BitPlaneStudio/` root directory with **no arguments**:

```bash
python experiments/C_01_seam_sweep.py
python experiments/C_02_backward_vs_forward.py
python experiments/C_03_mask_effect.py
python experiments/C_04_failures.py
python experiments/C_05_runtime.py
```

**Team integration note:** All scripts automatically use `data/images/`, `studio/io.py`, `studio/mask.py`, and `resample/metrics.py` when present in the merged project folder, and fall back cleanly to offline `scikit-image` datasets and OpenCV/Otsu equivalents when run standalone.

---

## 3. What Each Result File Shows (`results/`)

### `results/C_01_seam_sweep/`
- `metrics.csv` — Runtime, ms/seam, mean gradient energy density, Shannon entropy, ink retention (%), and SSIM vs. uniform scaling for 10%, 20%, 30%, and 50% width removal.
- `figure_01_seam_sweep_grid.png` — Visual grid comparing original vs. carved natural, text, and manuscript images from 10% to 50% reduction.
- `figure_02_seam_sweep_metrics.png` — Plots of runtime, energy concentration ratio, and foreground ink survival vs. percentage of width removed.

### `results/C_02_backward_vs_forward/`
- `metrics.csv` — Line straightness retention (Hough segment length), Laplacian roughness ratio, mean energy, and runtime for backward vs. forward energy at 20% and 35%.
- `figure_01_backward_vs_forward_visual.png` — Side-by-side Original, Backward (-35%), Forward (-35%), and `|Backward - Forward|` difference maps on straight-line, natural, and manuscript scenes.
- `figure_02_metrics_and_crops.png` — Grouped bar charts comparing line straightness retention, edge roughness, and runtime between backward and forward energy.

### `results/C_03_mask_effect/`
- `metrics.csv` — Exact counts and percentages of protected text pixels surviving vs. cut, with and without the protection mask at 20% and 35% removal.
- `figure_01_mask_comparison.png` — Green protection mask overlay alongside red seam-path visualizations and final carved outputs (unmasked vs. masked at -35%).
- `figure_02_text_survival_chart.png` — Grouped bar chart showing exact protected text pixel survival (%) without vs. with the protection mask.

### `results/C_04_failures/`
- `metrics.csv` — Preservation scores, SSIM vs. uniform downscaling, and runtime for all 3 failure modes and their mitigations.
- `figure_01_failure_bent_lines.png` — Failure 1: straight architectural/grid lines bent by backward energy (-35%) vs. forward-energy fix.
- `figure_02_failure_distorted_face.png` — Failure 2: human face distorted because smooth skin has low gradient energy (-35%) vs. face protection mask fix.
- `figure_03_failure_cut_dense_text.png` — Failure 3: dense full-width text sliced when carving (-40%) exceeds free vertical margin vs. safe carving budget (-10%) + Lanczos resizing fix.
- `figure_04_failure_summary_metrics.png` — Summary bar chart comparing preservation scores before and after each mitigation across all 3 failure modes.

### `results/C_05_runtime/`
- `metrics.csv` — Batch benchmark timings (`elapsed_sec`, `ms_per_seam`, exact DP cell updates `sum H*(W-k)`) across image resolutions and seam fractions.
- `figure_01_runtime_vs_size.png` — Total runtime and ms/seam vs. image side `N` (`128` to `384`) for backward and forward energy, overlaid with theoretical `O(K * H * W)` scaling.
- `figure_02_runtime_vs_seams.png` — Total runtime and average ms/seam vs. number of removed seams `K` on a `256×256` image (showing decreasing per-seam cost as width shrinks).