"""Collect and normalize 20 images for each project dataset category."""

from pathlib import Path
import shutil

import cv2
import numpy as np
import pydicom
from datasets import load_dataset
from skimage import data, img_as_ubyte, io
from skimage.color import rgb2gray
ROOT = Path(__file__).resolve().parent / "images"
TARGET_COUNT = 20


def clear_category(category: str) -> None:
    folder = ROOT / category
    folder.mkdir(parents=True, exist_ok=True)
    for path in folder.iterdir():
        if path.is_file():
            path.unlink()


def save_uint8(path: Path, image: np.ndarray) -> None:
    if image.dtype != np.uint8:
        image = img_as_ubyte(image)
    if image.ndim == 3:
        if image.shape[-1] == 4:
            image = image[..., :3]
        image = img_as_ubyte(rgb2gray(image))
    io.imsave(path, image, check_contrast=False)


def collect_natural() -> None:
    category = "natural"
    clear_category(category)
    sources = [
        ("camera", data.camera),
        ("coins", data.coins),
        ("moon", data.moon),
        ("astronaut", data.astronaut),
        ("cat", data.cat),
        ("chelsea", data.chelsea),
        ("clock", data.clock),
        ("coffee", data.coffee),
        ("colorwheel", data.colorwheel),
        ("grass", data.grass),
        ("gravel", data.gravel),
        ("horse", data.horse),
        ("hubble", data.hubble_deep_field),
        ("immunohistochemistry", data.immunohistochemistry),
        ("page", data.page),
        ("retina", data.retina),
        ("rocket", data.rocket),
        ("skin", data.skin),
        ("text", data.text),
        ("brick", data.brick),
    ]
    for index, (name, loader) in enumerate(sources, 1):
        save_uint8(ROOT / category / f"natural_{index:02d}_{name}.png", loader())


def collect_text() -> None:
    category = "text"
    clear_category(category)
    for index, (name, loader) in enumerate(
        [("text", data.text), ("page", data.page), ("camera", data.camera)],
        1,
    ):
        save_uint8(ROOT / category / f"text_{index:02d}_{name}.png", loader())

    dataset = load_dataset("nielsr/funsd", split="train", streaming=True)
    index = 4
    for item in dataset:
        item["image"].convert("RGB").save(
            ROOT / category / f"text_{index:02d}_funsd_form.png"
        )
        index += 1
        if index > TARGET_COUNT:
            break


def collect_manuscript() -> None:
    category = "manuscript"
    clear_category(category)
    rng = np.random.default_rng(42)
    dataset = None
    try:
        dataset = load_dataset("Teklia/IAM-line", split="train", streaming=True)
    except Exception as exc:
        print(f"IAM-line unavailable: {exc}")

    index = 1
    if dataset is not None:
        for item in dataset:
            item["image"].convert("RGB").save(
                ROOT / category / f"manuscript_{index:02d}_iam_line.png"
            )
            index += 1
            if index > TARGET_COUNT:
                break

    while index <= TARGET_COUNT:
        h, w = 900, 1200
        page = np.full((h, w), 238, dtype=np.uint8)
        yy, xx = np.mgrid[0:h, 0:w]
        page = np.clip(
            page.astype(np.float32)
            - 14 * np.sin(xx / 220.0)
            - 8 * np.cos(yy / 310.0)
            + rng.normal(0, 3.5, (h, w)),
            0,
            255,
        ).astype(np.uint8)
        y = 100
        for line in range(15):
            x = 100
            while x < 1050:
                length = int(rng.integers(35, 150))
                bend = int(rng.integers(-5, 6))
                thickness = int(rng.integers(1, 4))
                cv2.line(
                    page,
                    (x, y),
                    (min(w - 80, x + length), y + bend),
                    int(rng.integers(35, 75)),
                    thickness,
                )
                x += length + int(rng.integers(8, 32))
            y += 48
        io.imsave(
            ROOT / category / f"manuscript_{index:02d}_synthetic_old_page.png",
            page,
            check_contrast=False,
        )
        index += 1


def collect_dicom() -> None:
    category = "dicom"
    clear_category(category)
    candidates = pydicom.data.get_testdata_files("*.dcm")
    preferred_names = ("CT_small.dcm", "MR_small.dcm", "693_J2KI.dcm")
    preferred = {
        name: next((p for p in candidates if Path(p).name == name), None)
        for name in preferred_names
    }
    selected = [p for p in preferred.values() if p is not None]

    for path in candidates:
        if len(selected) >= TARGET_COUNT:
            break
        if path in selected:
            continue
        try:
            ds = pydicom.dcmread(path)
            _ = ds.pixel_array
            selected.append(path)
        except Exception:
            continue
    for index, path in enumerate(selected, 1):
        shutil.copy(path, ROOT / category / f"dicom_{index:02d}_{Path(path).name}")


def collect_telemetry() -> None:
    category = "telemetry"
    clear_category(category)
    rng = np.random.default_rng(42)
    for index in range(1, TARGET_COUNT + 1):
        h, w = 900, 1200
        yy, xx = np.mgrid[0:h, 0:w]
        kind = (index - 1) % 4
        if kind == 0:
            values = 2000 + 2200 * np.sin(xx / 95) + 1600 * np.cos(yy / 140)
        elif kind == 1:
            values = 8000 + 1200 * np.sin((xx + yy) / 70)
        elif kind == 2:
            values = 30000 + 10000 * np.cos(xx / 180) + 5000 * np.sin(yy / 120)
        else:
            values = 100 + 50 * xx / w + 40 * yy / h
        values = values + rng.normal(0, 180, (h, w))
        values = np.clip(values, 0, 65535).astype(np.uint16)
        io.imsave(
            ROOT / category / f"telemetry_{index:02d}_{kind}_16bit.tif",
            values,
            check_contrast=False,
        )


def collect_satellite() -> None:
    category = "satellite"
    clear_category(category)
    dataset = load_dataset("blanchon/EuroSAT_RGB", split="train", streaming=True)
    index = 1
    for item in dataset:
        item["image"].convert("RGB").save(
            ROOT / category / f"satellite_{index:02d}_eurosat.png"
        )
        index += 1
        if index > TARGET_COUNT:
            break


if __name__ == "__main__":
    collect_natural()
    collect_text()
    collect_manuscript()
    collect_dicom()
    collect_telemetry()
    collect_satellite()
