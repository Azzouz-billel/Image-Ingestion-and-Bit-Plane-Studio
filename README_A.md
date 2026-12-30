# Student A Work Guide

This file will list all Student A modules and commands as they are implemented.

## Task 3: Image ingestion

- Module: `studio/io.py`
- Functions:
  - `load_image(path)` loads PNG, JPEG, TIFF, and DICOM files.
  - `to_uint8(image)` performs plain min-max display conversion.
- Run ingestion tests:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

## Task 4: Bit-planes and Gray code

- Module: `studio/bitplanes.py`
- Functions:
  - `extract_planes(image)`
  - `reconstruct(planes, keep)`
  - `to_gray_code(image)`
  - `from_gray_code(gray)`
  - `plane_to_display(plane)`
- Reconstructs `uint8` images from bit planes 0 through 7.

## Task 5: Quantization, windowing, histogram, and entropy

- Module: `studio/windowing.py`
- Functions:
  - `requantize(image, bits)`
  - `window(image, center, width)`
  - `auto_window(image, p_low=1, p_high=99)`
  - `histogram(image)`
  - `entropy(image)`

  ## Task 6: Text-protection mask

  - Module: `studio/mask.py`
  - Functions:
    - `make_mask(image, method="sauvola", top_planes=5, window_size=51, dilate_px=12, min_area=20)`
    - `mask_scores(predicted, ground_truth)`

## Task 7: Seam insertion

- Module: `seam/insert.py`
- Functions:
    - `_insert_one(arr, seam, average=True)`
    - `_enlarge_once(image, n_seams, mask, energy)`
    - `enlarge(image, n_seams, mask=None, energy="forward", max_ratio=0.5)`
- Supports 2D and 3D NumPy arrays.

    ## Task 8: Experiments

    - `python experiments/A_01_bitplanes.py`
    - `python experiments/A_02_requantization.py`
    - `python experiments/A_03_windowing.py`
    - `python experiments/A_04_masks.py`
    - Each experiment writes 300-DPI PNG figures and `metrics.csv` under `results/A_0X_*/`.

    ## Task 9: Streamlit Studio and Chadli integration

    - Interface: `studio/app.py`
    - Run:
      ```bash
      .venv/bin/python -m streamlit run studio/app.py
      ```
    - Integrated modules:
      - `resample/interp.py`
      - `resample/lanczos.py`
      - `resample/antialias.py`
      - `resample/metrics.py`
    - Temporary metrics module usage has been removed; experiments use `resample.metrics.score`.
