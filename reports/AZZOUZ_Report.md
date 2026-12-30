# Image Ingestion and Bit-Plane Studio

## Implementation, Experiments, and Raid Integration Report

**Author:** Azzouz Billel — Student A  
**Project role:** Data and Studio  
**Integrated contributors:** Student A (studio and dataset), Student B (resampling), Raid / Student C (seam carving)  
**Date:** 29 December 2026  
**Report format:** Markdown technical report

---

## Abstract

This report documents the implementation of the BitPlaneStudio project and the
integration of Raid's seam-carving contribution into the main project folder.
The project studies how image information is represented and transformed:
preserving image bit depth during loading, decomposing 8-bit images into
bit-planes, quantizing intensities, displaying high-bit-depth and DICOM data,
protecting manuscript text with masks, resizing with interpolation, and
content-aware resizing by seam removal or insertion.

The work is organized into three contributor areas. Student A's code provides
image ingestion, bit-plane and Gray-code operations, windowing, entropy,
manuscript masks, four experiments, and the Streamlit interface. Student B's
resampling package provides interpolation, custom Lanczos filtering,
anti-aliasing, and quality metrics. Raid's contribution provides backward- and
forward-energy seam carving, protection-mask support, benchmarking, five
experiments, and generated results.

The merge copied Raid's code, experiment scripts, documentation, and results
into the agreed locations under `BitPlaneStudio/`, preserving the separate
`RAID_Code/` source folder. The agreed `find_seam` interface was added to the
seam core so the existing seam-insertion implementation could call Raid's
algorithm. The Streamlit seam panel was then connected to both carving and
enlargement. Validation included the complete 36-test unit suite, import checks
for all five C experiments, and Python compilation. The report also records
limitations visible in the saved metrics, including the use of rough
automatically generated manuscript ground truth and the fact that the C_04
dense-text pixel-retention score does not measure text-shape preservation.

## 1. Introduction

### 1.1 Project problem

An image is not just a grid of visible gray levels. Its stored samples can have
different bit depths, signed or rescaled values, metadata, and information
distributed among individual binary planes. Displaying an image with a basic
conversion can hide information. Reducing the number of intensity levels can
create false contours. Resizing can remove meaningful content, particularly
when the image contains text, faces, or straight structural lines.

BitPlaneStudio addresses these connected problems:

1. **Inspecting image data:** load image formats while retaining supported
   precision and metadata, then study bit-planes and quantization.
2. **Displaying and resizing appropriately:** use windowing for images with
   high or medically meaningful intensity ranges, and compare conventional
   interpolation with custom Lanczos resampling.
3. **Preserving important content:** create protection masks for text and use
   those masks when finding seams to remove or insert.

The project is especially relevant to archival pages and telemetry. A manuscript
may contain low-contrast strokes that are important even though their local
gradient is small. A telemetry image may use a 16-bit range even though a
standard monitor displays only 8-bit values. In both cases, a suitable
representation and transformation policy matters.

### 1.2 Scope of this report

This report follows the task structure in
[`AZZOUZ_Part_Guide.md`](../../AZZOUZ_Part_Guide.md), then documents the
integration work performed on 29 December 2026. It summarizes the code and
metrics currently present in the merged project. The saved CSVs and figures are
treated as the evidence for experiment outcomes; this report does not imply
that every experiment was rerun during the merge.

## 2. Dataset and project organization

### 2.1 Dataset

The project contains 20 source images in each of six categories: natural,
printed text, manuscript, DICOM, telemetry, and satellite. Three of the
manuscript entries have adjacent binary `_gt.png` files for mask evaluation.
The dataset inventory in [`data/README.md`](../data/README.md) records each
file's source, stated licence or usage terms, bit depth, dimensions, and role.
Original dataset files remain under `data/images/`.

The dataset combines several kinds of material:

- Natural and text samples drawn from scikit-image's bundled datasets.
- IAM-line manuscript crops and three rough binary ink references.
- DICOM test files distributed with pydicom, including CT, MR, and other
  samples.
- Locally generated 16-bit synthetic telemetry images.
- EuroSAT satellite image samples and FUNSD form images.

Dataset terms are not interchangeable. The inventory flags research-use or
dataset-specific terms for IAM, FUNSD, and EuroSAT; those terms must be checked
before redistribution or publication. The pydicom test samples are identified
as educational data and not for clinical use.

The dataset collection utility is [`data/collect_dataset.py`](../data/collect_dataset.py).
It includes operations that clear and repopulate category folders. It should
therefore only be run when intentionally rebuilding the dataset, not as a
routine report or experiment command.

### 2.2 Main folder layout

```text
BitPlaneStudio/
├── data/                 # Image set and dataset inventory
├── studio/               # Loading, bit-planes, windowing, masks, UI
├── resample/             # Student B's interpolation and metrics
├── seam/                 # Seam carving, seam insertion, benchmarks
├── experiments/          # A_01–A_04 and C_01–C_05
├── results/              # Saved metrics and figures
├── tests/                # Unit tests for project functionality
├── reports/              # This report
└── lessons/              # Presentation-material folder
```

The project-level instructions are in [`README.md`](../README.md).
Student A's module overview is in [`README_A.md`](../README_A.md), Student B's
resampling documentation is in [`resample/README_B.md`](../resample/README_B.md),
and Raid's seam-carving documentation is in [`seam/README_C.md`](../seam/README_C.md).

## 3. Methods and implementation

### 3.1 Image ingestion and display conversion

[`studio/io.py`](../studio/io.py) implements `load_image(path)` and
`to_uint8(image)`.

For regular image files, loading uses OpenCV's unchanged-read mode. This avoids
the common mistake of silently turning a 16-bit image into 8-bit data.
Three-channel and four-channel color inputs are reduced to grayscale, and
metadata records the format, original shape and dtype, final shape, and
estimated bit depth. For DICOM, the loader uses pydicom, converts pixel samples
to `float32`, applies the DICOM rescale slope and intercept, handles
MONOCHROME1 inversion, and returns metadata such as modality, stored bit
depth, pixel spacing, and available window center and width.

`to_uint8` is a plain min-max display conversion. It is intentionally distinct
from clinical windowing: it is useful as a simple baseline but does not choose
a tissue-specific range.

### 3.2 Bit-planes and Gray code

[`studio/bitplanes.py`](../studio/bitplanes.py) accepts `uint8` arrays and
provides:

- `extract_planes(image)`, returning planes 0 through 7, with plane 7 as the
  most significant bit.
- `reconstruct(planes, keep)`, rebuilding an image from the top `keep` planes
  or selected plane indices.
- `to_gray_code` and `from_gray_code`, converting between binary and Gray
  representations.
- `plane_to_display`, scaling a binary plane from values 0/1 to 0/255.

For pixel value \(f\), plane \(k\) is
\[
B_k = \left\lfloor \frac{f}{2^k} \right\rfloor \bmod 2,
\]
and a reconstruction from a selected set \(K\) is
\[
\hat f = \sum_{k\in K} B_k 2^k.
\]

Gray conversion uses \(g=f\oplus(f\gg1)\). It reduces the number of bit changes
between adjacent integer values such as 127 and 128. It is reversible when
decoded with `from_gray_code`; the experiment compares reconstructions from
truncated Gray planes with ordinary binary-plane reconstructions.

### 3.3 Quantization, windowing, histograms, and entropy

[`studio/windowing.py`](../studio/windowing.py) provides:

- `requantize(image, bits)` to map an 8-bit image to \(2^{bits}\) intensity
  levels and rescale those levels for display.
- `window(image, center, width)` to clip an intensity interval and map it to
  0–255.
- `auto_window(image, p_low, p_high)` to form a window from selected
  percentiles.
- `histogram(image)` and `entropy(image)` for 256-bin intensity counts and
  Shannon entropy.

For a window centered at \(C\) with width \(W\), the interval
\([C-W/2,C+W/2]\) is mapped to the display range, with values outside it
clipped. Entropy is
\[
H=-\sum_i p_i\log_2(p_i), \quad p_i>0.
\]
It describes the distribution of displayed gray levels; it is not, on its own,
a measure of visual quality or semantic information.

### 3.4 Text-protection mask

[`studio/mask.py`](../studio/mask.py) implements
`make_mask(image, method, top_planes, window_size, dilate_px, min_area)`.
The output is a `uint8` array with 1 meaning protected and 0 meaning free.
The processing stages are:

1. Convert to grayscale and 8-bit display intensity.
2. Optionally reconstruct from the top bit-planes to suppress some low-plane
   variation.
3. Estimate smooth background illumination with a large Gaussian blur and
   normalize the page against it.
4. Threshold the normalized page using Sauvola or Otsu.
5. Remove small foreground components.
6. Optionally dilate the foreground so the protection region includes a safety
   margin around ink strokes.

`mask_scores` computes precision, recall, and F1. The A_04 evaluation uses
`dilate_px=0`, in line with the guide's requirement not to evaluate a
dilated protection region as though it were a pixel-accurate ink prediction.
Dilated masks are instead written as visualization/protection artifacts for
later seam experiments.

### 3.5 Resampling module

Student B's package in [`resample/`](../resample/) contains an interpolation
wrapper, Gaussian anti-aliasing, custom separable Lanczos resampling, and
quality metrics:

- `resize` in `interp.py` routes nearest-neighbor, bilinear, and bicubic
  methods to OpenCV and Lanczos requests to the custom implementation.
- `apply_antialias` in `antialias.py` applies a Gaussian low-pass filter before
  downscaling when requested.
- `lanczos_resize` in `lanczos.py` performs horizontal and vertical
  windowed-sinc passes with pixel-center alignment, normalized weights, and
  a stretched support while downsampling.
- `score` in `metrics.py` returns MSE, PSNR, SSIM, and entropy.

The resampler is used by the A experiments for quality scoring and is
available to the Streamlit resize panel. The current merged tree contains
these resampling modules and documentation, but does **not** contain the
B_01–B_05 experiment scripts listed in `README_B.md`; this report therefore
does not claim results for those five experiments.

### 3.6 Seam carving and seam insertion

Raid's seam code is in [`seam/`](../seam/):

- `energy.py` computes Sobel derivatives and backward gradient energy, with a
  large penalty for protected mask pixels.
- `forward.py` computes forward transition costs and finds a low-cost seam
  using dynamic programming and backtracking.
- `carve.py` implements backward-energy dynamic programming, seam deletion,
  mask tracking, and the public `carve(image, n_seams, mask, energy)` routine.
- `benchmark.py` measures execution time and exports batch benchmark rows.
- `insert.py` finds multiple seams on a shrinking working copy, tracks their
  original column positions, and inserts interpolated pixels into the original
  image. It can also enlarge the associated mask.

A vertical seam is one column position per image row. Dynamic programming
accumulates the cost of each possible path from the top row to the bottom row.
Backward energy scores what is present at a pixel; forward energy estimates
the discontinuity that removing the pixel would create between its neighbors.
Seam insertion uses removal to identify multiple distinct low-cost paths
before inserting them, instead of repeatedly duplicating one seam.

## 4. Experiments and recorded findings

All A and C experiment scripts are under [`experiments/`](../experiments/).
Their generated figures and CSVs are under [`results/`](../results/). The
reported values below are taken from the saved CSVs and figures.

### 4.1 A_01 — Bit-plane information and noise sensitivity

[`A_01_bitplanes.py`](../experiments/A_01_bitplanes.py) examines one natural
image, one text image, one manuscript, and one windowed CT image. It saves
original/plane grids, compares PSNR and SSIM for 1–8 retained planes under
binary and Gray coding, and measures bit flips after Gaussian and
salt-and-pepper noise.

With all eight planes, each reconstruction is exact: MSE is zero, SSIM is 1,
and PSNR is infinite. At four binary planes, recorded PSNR is about 29.2 dB
for the natural image, 29.3 dB for text, 29.2 dB for the manuscript, and
29.6 dB for the windowed CT. Gray coding is not uniformly better: its
four-plane PSNR is higher for the CT (34.6 dB) and slightly higher for the
natural image (29.4 dB), but lower for the text (28.6 dB) and manuscript
(29.6 dB). This is why the comparison is reported by image and metric rather
than treating Gray coding as an automatic improvement.

The Gaussian-noise bit-flip records generally show high flip fractions in the
least significant planes and lower fractions in the most significant planes,
especially for mild noise. Salt-and-pepper replacement changes individual
pixel values to extremes, so its per-plane flip fractions are closer to the
fraction of pixels replaced and are more similar across planes. See
[`A_01 metrics`](../results/A_01_bitplanes/metrics.csv) and the associated
plane and noise figures in the same folder.

### 4.2 A_02 — Requantization and false contours

[`A_02_requantization.py`](../experiments/A_02_requantization.py) compares
8 through 1 bits on the same four image types. It records PSNR, SSIM, and
entropy, creates image montages and trend plots, and zooms a smooth region to
show contouring.

Eight-bit reconstruction is lossless in the recorded metrics. Reducing to one
bit lowers PSNR to 11.0 dB for the natural image and 7.1 dB for text. For the
natural image, four-bit quantization gives 31.4 dB PSNR and 0.884 SSIM; for
text, it gives 33.9 dB and 0.880 SSIM. Entropy generally decreases as the
number of representable levels shrinks. The one-bit manuscript result has
higher SSIM than the one-bit natural or text examples, which illustrates that
these scalar scores depend on the image's structure and should be read
together with the saved montages.

The principal visual consequence is loss of gradual intensity transitions:
large ranges of values collapse to the same level, producing visible bands
("false contours") in smooth areas. Results are in
[`A_02_requantization/`](../results/A_02_requantization/).

### 4.3 A_03 — DICOM and telemetry windowing

[`A_03_windowing.py`](../experiments/A_03_windowing.py) compares naive
conversion, percentile-based windowing, and selected windows on two DICOM
samples. It also examines one 16-bit telemetry TIFF and creates a 1280×720
display pipeline figure. Each saved result has a histogram and the CSV records
entropy and standard deviation.

For the CT file, the naive conversion has a standard deviation of about 46.9,
while the brain window (center 40, width 80) has a standard deviation of
107.3. That increase reflects stronger display contrast in the selected
intensity range, not additional information in the source. The lung window
produces a different contrast profile, as expected from its different center
and width.

The second DICOM is an MR sample, not a CT slice. Applying the CT brain window
to it yields a constant image in the saved result (entropy and standard
deviation both zero); the lung window is nearly constant as well. This is a
useful warning: modality-appropriate ranges matter, and example CT windows
must not be treated as universal DICOM settings.

The telemetry sample is locally generated synthetic 16-bit data. Its selected
hand window spans the observed minimum and maximum, so its entropy and standard
deviation match the naive baseline in the metrics. The experiment demonstrates
the display steps, but this particular hand-selected interval does not show a
contrast advantage over min-max conversion. The results are in
[`A_03_windowing/`](../results/A_03_windowing/).

### 4.4 A_04 — Mask quality and noise

[`A_04_masks.py`](../experiments/A_04_masks.py) evaluates Sauvola and Otsu
thresholding for 8, 6, 5, and 4 retained top planes on three manuscript images.
It evaluates undilated predictions, repeats the predictions after adding
Gaussian noise at sigma 10 and 25, saves success/failure visualizations, and
exports dilated masks for seam-protection use.

The mean clean-image F1 in the saved CSV is approximately 0.924 for Sauvola
and 0.922 for Otsu. At noise sigma 25, those means fall to approximately
0.918 and 0.915, respectively. Within these three samples, changing the
number of retained top planes has only a small effect on the F1 results.
Therefore the data does not show a large, consistent F1 advantage from
bit-plane reduction alone.

The `_gt.png` references are described in the dataset inventory as rough
automatic Otsu thresholds, not manually verified ground-truth annotations.
The mask scores are thus useful as a controlled comparison against those
references, but they should not be presented as definitive annotation
accuracy. Results are in
[`A_04_masks/metrics.csv`](../results/A_04_masks/metrics.csv).

### 4.5 C_01 — Seam-width sweep

[`C_01_seam_sweep.py`](../experiments/C_01_seam_sweep.py) removes 10%, 20%,
30%, and 50% of width from representative natural, text, and manuscript
images using forward energy. At 50% removal, the saved ink-retention
estimates are 42.14% for natural, 55.64% for text, and 49.10% for manuscript;
SSIM against uniform resizing is 0.362, 0.288, and 0.493 respectively.
Larger reductions generally increase runtime and reduce preservation
measures. The ink statistic is an Otsu-based dark-pixel count, so it is an
estimate rather than a tracked correspondence of original ink pixels.

### 4.6 C_02 — Backward versus forward energy

[`C_02_backward_vs_forward.py`](../experiments/C_02_backward_vs_forward.py)
compares energy models at 20% and 35% width reduction on synthetic straight
lines, a natural scene, and a manuscript. At 35%, forward energy takes longer
in all three saved examples. Its measured line-straightness and roughness
results are mixed by image: for example, on the manuscript, forward energy
has a higher Hough-line-length score (134.26% versus 117.54%) and a lower
roughness ratio (1.085 versus 1.149), while on the natural scene the
line-straightness values are close and backward is slightly higher.

The Hough score can exceed 100% because it is a ratio of average detected
segment lengths, not a direct count of preserved original line pixels. The
experiment supports comparing both models, but not a claim that forward
energy improves every metric on every image.

### 4.7 C_03 — Protection-mask effect

[`C_03_mask_effect.py`](../experiments/C_03_mask_effect.py) tracks reference
mask pixels through each deletion and compares carving with and without a
protection mask. At 35% width removal, manuscript mask-pixel survival rises
from 81.07% without protection to 87.01% with protection. On the text sample,
survival rises from 80.38% to 91.13%. At 20%, both samples also show higher
survival with protection.

The mask improves, but does not guarantee, pixel survival at aggressive
reductions. Protected pixels can still be removed if the requested amount
leaves no viable unprotected seam; protection is a high penalty in path
selection, not an unlimited geometric guarantee.

### 4.8 C_04 — Failure modes and mitigations

[`C_04_failures.py`](../experiments/C_04_failures.py) records three cases:

1. **Straight-line deformation:** compares backward and forward energy on a
   synthetic grid. The saved C_04 Hough straightness score is 105.71% for
   backward and 92.26% for forward, while SSIM against uniform resizing is
   0.488 and 0.624 respectively. The selected metric favors different
   outcomes; the forward result is closer to the uniform baseline but does
   not have the higher Hough score in this case.
2. **Face pixels:** a face mask raises measured face-region pixel survival
   from 90.43% to 100.00% for 35% reduction. This verifies the mask's
   protection role for the selected region, but does not by itself prove
   perceptual identity or facial-shape preservation.
3. **Dense text:** 40% seam removal reports 99.87% text-pixel survival; the
   safe-carve-plus-Lanczos variant reports 100%. The visual comparison can
   still show strong changes in spacing and shape. This demonstrates a
   limitation of the metric: counting surviving dark pixels is not equivalent
   to measuring readability or preserving letter geometry.

These are illustrative tests on synthetic or bundled images. The scores should
be interpreted according to their exact definitions rather than used as a
general guarantee about all images.

### 4.9 C_05 — Runtime scaling

[`C_05_runtime.py`](../experiments/C_05_runtime.py) measures runtime for
128×128 through 384×384 images and for 10–50% seam removal on a 256×256
image. At 384×384 with 77 seams, the recorded DP update count is 10,230,528;
backward carving takes about 0.468 s and forward carving about 0.616 s.
Forward energy is slower in these recorded runs. Average time per seam tends
to decrease as the image width shrinks during successive deletions, although
wall-clock results depend on hardware and runtime conditions.

## 5. Application and integration workflow

### 5.1 Streamlit interface

[`studio/app.py`](../studio/app.py) provides panels for bit-planes,
quantization, windowing, resampling, and seam operations. It loads the chosen
image through the ingestion module, displays its metadata, and calls the
project functions rather than implementing the core algorithms inside the UI.

For seam operations, the user can choose the number of seams, forward or
backward energy, whether to protect text, and whether to enlarge or carve.
When text protection is selected, the app generates a mask and displays an
overlay. Carving uses `seam.carve.carve`; enlargement uses `seam.insert.enlarge`.
The seam slider maximum is limited relative to image width.

The documented launch command is:

```bash
.venv/bin/python -m streamlit run studio/app.py
```

The seam panel was integrated in code, but this report does not claim a
browser-based end-to-end UI test.

### 5.2 Raid merge: decisions and steps

The merge followed the target layout in the guide:

1. **Inspected the destination before copying.** `BitPlaneStudio` already
   contained `seam/insert.py`, a seam insertion test, the A experiments, and
   the application panel. There were no existing Raid C scripts or C result
   folders to replace.
2. **Copied rather than moved Raid's deliverables.** The original
   `RAID_Code/` folder was left intact. The four core files (`energy.py`,
   `forward.py`, `carve.py`, and `benchmark.py`) and `README_C.md` were placed
   in `BitPlaneStudio/seam/`. The README sits alongside the seam module, like
   Student B's README in `resample/`.
3. **Placed experiments and outputs at project level.** The five C scripts
   were copied to `BitPlaneStudio/experiments/`, and the five
   `results/C_*/` directories were copied to `BitPlaneStudio/results/`.
   All five copied result folders were checked against their RAID source and
   matched.
4. **Bridged the public API expected by seam insertion.** The guide and
   existing insertion module expect
   `find_seam(image, mask=None, energy="forward") -> seam`. Raid's delivered
   core exposed separate `cheapest_seam` and
   `cheapest_seam_back_energy` functions. A small `find_seam` adapter was
   added to `seam/carve.py`; it selects the existing forward or backward
   implementation and rejects an unknown energy mode. Existing
   `remove_seam` is used directly.
5. **Removed the test-only replacement implementation.** The former
   `tests/test_insert.py` installed a temporary fake `seam.carve` module.
   That stub was removed so the insertion tests now exercise the merged
   production seam functions. A focused test checks both energy modes.
6. **Connected the UI and documentation.** The seam panel now calls the real
   carve or enlargement functions. The root README lists the five C run
   commands and links to the module documentation.
7. **Kept empty or unrelated areas untouched.** Raid's source `data/`,
   `reports/`, and `lessons/` folders contained no deliverable files to merge.
   The project's existing dataset and other contributors' modules were not
   replaced.

The root `requirements.txt` already listed the required scientific, imaging,
and UI packages, so no dependency-manifest change was needed.

## 6. Verification performed

Validation was performed after the merge:

- The project unit suite completed with **36 tests passing**. This includes
  ingestion, masks, bit-planes, windowing, resampling, and seam insertion
  using the integrated seam module.
- All five C experiment modules and the seam core modules imported
  successfully.
- `compileall` completed for `seam`, `experiments`, and `studio`.
- The five copied C result directories were compared with the source
  directories and were identical.

The system Python initially lacked OpenCV, scikit-image, and pydicom. For
validation, an isolated temporary virtual environment was created with the
missing packages (and matplotlib for experiment imports); it was removed after
the checks. The project dependency list itself was not changed.

The experiments were not rerun as part of the merge: doing so would overwrite
the delivered CSVs and figures with new runtime measurements and possibly
different selected input files. The saved results remain the contributors'
recorded outputs.

## 7. Limitations and follow-up

1. **Manuscript ground truth:** the three `_gt.png` references are described
   as rough Otsu-derived masks. They are not independent hand-verified
   annotations, so mask metrics should be presented as preliminary.
2. **Window selection:** the MR example demonstrates that CT windows are not
   universal. The telemetry sample is synthetic, and its hand-selected
   full-range window duplicates the naive min-max result in the current CSV.
3. **Metric scope:** PSNR, SSIM, Hough-line length, ink counts, and mask-pixel
   survival each capture only part of perceived or semantic quality. The C_04
   text example particularly shows that preserving most dark pixels does not
   establish that letters remain readable.
4. **Resampling experiments:** the resampling implementation and metrics are
   present, but the B_01–B_05 experiment scripts named in `README_B.md` are
   absent from the current `resample/` folder.
5. **UI validation:** the code paths are integrated and compile, but a full
   interactive Streamlit session was not launched and tested in a browser.
6. **Formal deliverables:** this file is the requested Markdown report. It is
   not a generated PDF, and it does not replace the separate presentation
   lesson described in the guide.

## 8. Conclusion

The merged project now places the three contributors' available core
implementations into one coherent `BitPlaneStudio/` tree. Student A's
ingestion, bit-plane, windowing, mask, experiment, and interface components
are joined with Student B's resampling package and Raid's seam-carving and
seam-insertion work. The seam insertion API is connected to Raid's real seam
search functions, the Streamlit panel can call both carving and enlargement,
and the delivered C result artifacts are preserved. Tests and import checks
passed in an isolated environment with the declared dependencies. The saved
experiments also show why interpretation must remain cautious: suitable
windowing and masks can improve a chosen objective, but no single metric
proves that image meaning or readability has been preserved.

## References

1. Avidan, S. and Shamir, A. (2007). “Seam Carving for Content-Aware Image
   Resizing.” *ACM Transactions on Graphics*.
2. Rubinstein, M., Shamir, A., and Avidan, S. (2008). “Improved Seam Carving
   for Video Retargeting.” *ACM Transactions on Graphics*.
3. Otsu, N. (1979). “A Threshold Selection Method from Gray-Level
   Histograms.” *IEEE Transactions on Systems, Man, and Cybernetics*.
4. Sauvola, J. and Pietikäinen, M. (2000). “Adaptive Document Image
   Binarization.” *Pattern Recognition*.
5. DICOM Standard, National Electrical Manufacturers Association (NEMA).
6. pydicom project documentation and bundled test data.
7. OpenCV documentation for image I/O, filtering, and interpolation.
8. scikit-image documentation and bundled sample images.
9. EuroSAT, FUNSD, and IAM datasets; consult their individual dataset terms
   before redistribution or publication.
