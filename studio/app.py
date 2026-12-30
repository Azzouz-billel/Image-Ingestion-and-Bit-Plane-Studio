"""Streamlit interface for the BitPlaneStudio project.

Purpose: expose ingestion, bit-plane, quantization, windowing, resize,
and seam operations through an interactive interface.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

# Streamlit launches this nested file without the repository root on sys.path.
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from studio.bitplanes import (
    extract_planes,
    from_gray_code,
    plane_to_display,
    reconstruct,
    to_gray_code,
)
from studio.io import load_image, to_uint8
from studio.mask import make_mask
from studio.windowing import (
    auto_window,
    entropy,
    requantize,
    window,
)

try:
    from resample.interp import resize
    from resample.metrics import score
    RESAMPLE_AVAILABLE = True
except ImportError:
    RESAMPLE_AVAILABLE = False


st.set_page_config(
    page_title="Bit-Plane Studio",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def cached_load(path: str) -> tuple[np.ndarray, dict]:
    return load_image(path)


def resolve_uploaded_file(uploaded) -> str | None:
    if uploaded is None:
        return None
    suffix = Path(uploaded.name).suffix.lower() or ".png"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
        handle.write(uploaded.getvalue())
        return handle.name


st.sidebar.title("Bit-Plane Studio")
uploaded = st.sidebar.file_uploader(
    "Upload an image",
    type=["png", "jpg", "jpeg", "tif", "tiff", "dcm"],
)
default_path = str(project_root / "data/images/natural/natural_01_camera.png")
path_value = st.sidebar.text_input("Image path", default_path)
load_path = resolve_uploaded_file(uploaded) or path_value

try:
    image, metadata = cached_load(load_path)
except Exception as exc:
    st.error(f"Unable to load image: {exc}")
    st.stop()

st.sidebar.json(metadata)
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Bit-planes",
    "Quantization",
    "Windowing",
    "Resize",
    "Seam carving",
])

image8 = to_uint8(image)

with tab1:
    st.subheader("Bit-planes")
    m = st.slider("Planes kept", 1, 8, 4)
    use_gray = st.checkbox("Gray code", value=False)

    source = to_gray_code(image8) if use_gray else image8
    planes = extract_planes(source)
    reconstructed = reconstruct(planes, m)
    if use_gray:
        reconstructed = from_gray_code(reconstructed)

    left, right = st.columns(2)
    with left:
        st.image(reconstructed, caption=f"Top {m} {'Gray ' if use_gray else ''}planes")
    with right:
        metrics = score(image8, reconstructed) if "score" in globals() else None
        if metrics is not None:
            st.metric("PSNR", f"{metrics['psnr']:.2f} dB")
            st.metric("SSIM", f"{metrics['ssim']:.4f}")

    plane_columns = st.columns(4)
    for k, plane in enumerate(planes):
        with plane_columns[k % 4]:
            st.image(
                plane_to_display(plane),
                caption=f"Plane {k}",
                clamp=True,
            )

with tab2:
    st.subheader("Quantization")
    bits = st.slider("Bits per pixel", 1, 8, 8)
    quantized = requantize(image8, bits)
    left, right = st.columns([2, 1])
    with left:
        st.image(quantized, caption=f"{bits}-bit requantization")
    with right:
        st.metric("Entropy", f"{entropy(quantized):.4f} bits/pixel")
        fig, axis = plt.subplots(figsize=(5, 3))
        axis.hist(quantized.ravel(), bins=256, range=(0, 256), color="black")
        axis.set_xlabel("Gray level")
        axis.set_ylabel("Pixel count")
        axis.grid(alpha=0.2)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

with tab3:
    st.subheader("Windowing")
    if metadata["format"] == "dcm" or image.dtype != np.uint8:
        center = st.slider(
            "Window center",
            float(np.min(image)),
            float(np.max(image)),
            float(np.median(image)),
        )
        width = st.slider(
            "Window width",
            1.0,
            max(1.0, float(np.ptp(image))),
            max(1.0, float(np.std(image) * 4)),
        )
        windowed = window(image, center, width)
        left, right = st.columns(2)
        with left:
            st.image(to_uint8(image), caption="Naive min-max")
        with right:
            st.image(windowed, caption=f"Window C={center:.1f}, W={width:.1f}")
    else:
        st.info("Windowing is intended for 16-bit and DICOM images.")
        st.image(auto_window(image8), caption="1st–99th percentile auto window")

with tab4:
    st.subheader("Resize")
    if not RESAMPLE_AVAILABLE:
        st.info("Resampling functions are not available yet")
    else:
        method = st.selectbox(
            "Method",
            ["nearest", "bilinear", "bicubic", "lanczos"],
        )
        scale = st.slider("Scale factor", 0.25, 2.0, 1.0, 0.25)
        lanczos_a = st.slider("Lanczos a", 1, 4, 3)

        try:
            resized = resize(
                image8,
                method,
                float(scale),
                a=lanczos_a,
                antialias=True,
            )
            st.image(resized, caption=f"{method}, scale {scale:.2f}")

            round_trip = resize(
                resized,
                method,
                (image8.shape[1], image8.shape[0]),
                a=lanczos_a,
                antialias=False,
            )
            metrics = score(image8, round_trip)
            st.metric("Round-trip PSNR", f"{metrics['psnr']:.2f} dB")
            st.metric("Round-trip SSIM", f"{metrics['ssim']:.4f}")
        except Exception as exc:
            st.error(f"Resize failed: {exc}")

with tab5:
    st.subheader("Seam carving")
    max_seams = max(1, image8.shape[1] // 4)
    seams = st.slider("Seams", 0, max_seams, min(20, max_seams))
    operation = st.radio("Operation", ["Enlarge", "Carve"], horizontal=True)
    energy = st.selectbox("Energy", ["forward", "backward"])
    protect_text = st.checkbox("Protect text")

    if protect_text:
        mask = make_mask(image8)
        mask_rgb = cv2.cvtColor(image8, cv2.COLOR_GRAY2RGB)
        mask_rgb[mask.astype(bool)] = (
            0.55 * mask_rgb[mask.astype(bool)] + 0.45 * np.array([255, 0, 0])
        ).astype(np.uint8)
        st.image(mask_rgb, caption="Dilated text-protection mask overlay")
    else:
        mask = None

    try:
        if operation == "Enlarge":
            from seam.insert import enlarge

            enlarged, enlarged_mask = enlarge(
                image8,
                seams,
                mask=mask,
                energy=energy,
            )
            st.image(enlarged, caption=f"Seam-inserted width {enlarged.shape[1]}")
            if enlarged_mask is not None:
                st.image(enlarged_mask * 255, caption="Enlarged protection mask")
        else:
            from seam.carve import carve

            carved = carve(image8, seams, mask=mask, energy=energy)
            st.image(carved, caption=f"Seam-carved width {carved.shape[1]}")
    except ImportError:
        st.info("Raid's seam carving module is not available yet")
