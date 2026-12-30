# BitPlaneStudio

Image Ingestion & Bit-Plane Studio

This project explores bit-depth preservation, bit-planes, Gray code, requantization,
windowing, text-protection masks, seam carving, and seam insertion.

The project is organized by contributor: `studio/` and experiments A_01–A_04
(Student A), `resample/` (Student B), and `seam/` with experiments C_01–C_05
(Raid / Student C). Module-specific documentation is in
[`resample/README_B.md`](resample/README_B.md) and
[`seam/README_C.md`](seam/README_C.md).

## Setup

```bash
pip install -r requirements.txt
```

Run all scripts from the `BitPlaneStudio/` directory.

## Run the interface

```bash
.venv/bin/python -m streamlit run studio/app.py
```

The Streamlit studio provides bit-plane, quantization, windowing,
resampling, and seam panels.

## Run experiments

```bash
python experiments/A_01_bitplanes.py
python experiments/A_02_requantization.py
python experiments/A_03_windowing.py
python experiments/A_04_masks.py
python experiments/C_01_seam_sweep.py
python experiments/C_02_backward_vs_forward.py
python experiments/C_03_mask_effect.py
python experiments/C_04_failures.py
python experiments/C_05_runtime.py
```

Experiment outputs are written to `results/A_*/` and `results/C_*/`.
