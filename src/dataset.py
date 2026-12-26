"""Load the MADBase Arabic handwritten digits dataset.

Source: https://github.com/mloey/Arabic-Handwritten-Digits-Dataset
(MADBase, 60,000 training / 10,000 test images, 28x28 grayscale).
The zip files are expected in data/raw/ (see README for download links).
"""
import io
import re
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "cache.npz"


def _read_zip(path):
    images, labels = [], []
    with zipfile.ZipFile(path) as zf:
        for name in sorted(zf.namelist()):
            m = re.search(r"label_(\d)\.png$", name)
            if not m:
                continue
            img = Image.open(io.BytesIO(zf.read(name))).convert("L")
            images.append(np.asarray(img, dtype=np.uint8))
            labels.append(int(m.group(1)))
    return np.stack(images), np.array(labels, dtype=np.int64)


def load_dataset():
    """Return X_train, y_train, X_test, y_test as uint8 arrays (N, 28, 28).

    Digits are white on black, matching the segmentation pipeline output.
    """
    if CACHE.exists():
        d = np.load(CACHE)
        return d["x_train"], d["y_train"], d["x_test"], d["y_test"]
    x_train, y_train = _read_zip(RAW / "train_images.zip")
    x_test, y_test = _read_zip(RAW / "test_images.zip")
    # MADBase images are black digits on white; invert to white on black.
    if x_train.mean() > 127:
        x_train = 255 - x_train
        x_test = 255 - x_test
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, x_train=x_train, y_train=y_train,
                        x_test=x_test, y_test=y_test)
    return x_train, y_train, x_test, y_test


def split_train_val(x, y, val_ratio=0.1, seed=42):
    """Stratified train/validation split from the training set."""
    rng = np.random.default_rng(seed)
    val_idx = []
    for cls in range(10):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        val_idx.append(idx[: int(len(idx) * val_ratio)])
    val_idx = np.concatenate(val_idx)
    mask = np.ones(len(y), dtype=bool)
    mask[val_idx] = False
    return x[mask], y[mask], x[val_idx], y[val_idx]
