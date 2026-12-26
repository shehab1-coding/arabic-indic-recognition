"""Extract labelled digit samples from a handwritten sample sheet.

The sheet layout used for the team-collected samples is 10 rows; each row
contains the Arabic-Indic digits 0-9 written right to left. Blue pen ink is
separated from the grey notebook lines by colour (blue channel minus red
channel), contours are grouped into rows, sorted right to left, and each
digit is saved as a normalized 28x28 white-on-black image in
additional_samples/<label>/, matching the training preprocessing.

Usage:
    python src/extract_additional_samples.py <sheet_image> [member_name]
"""
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocessing import normalize_digit

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "additional_samples"


def ink_mask(image):
    """Blue-ink mask: pen strokes are blue, notebook lines are grey."""
    b, _, r = cv2.split(image.astype(np.int16))
    blue = b - r
    mask = (blue > 25).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


def find_rows(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(c) for c in contours]
    boxes = [b for b in boxes if b[2] * b[3] > 100 and b[3] > 12
             and b[1] > 350]
    boxes.sort(key=lambda b: b[1] + b[3] / 2)
    rows = []
    for box in boxes:
        cy = box[1] + box[3] / 2
        for row in rows:
            if abs(cy - np.mean([b[1] + b[3] / 2 for b in row])) < 80:
                row.append(box)
                break
        else:
            rows.append([box])
    # Right to left: labels 0..9. Rows with an extra crossed-out mark on
    # the far left keep only the 10 rightmost boxes.
    cleaned = []
    for row in rows:
        row.sort(key=lambda b: -b[0])
        cleaned.append(row[:10])
    return cleaned


def main():
    sheet = Path(sys.argv[1])
    member = sys.argv[2] if len(sys.argv) > 2 else "member1"
    image = cv2.imread(str(sheet))
    if image is None:
        raise SystemExit(f"cannot read {sheet}")
    mask = ink_mask(image)
    rows = find_rows(mask)
    if len(rows) != 10 or any(len(r) != 10 for r in rows):
        raise SystemExit(f"expected 10 rows x 10 digits, got "
                         f"{[len(r) for r in rows]}")
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy(sheet, OUT / f"sheet_{member}.jpg")
    count = 0
    for row_idx, row in enumerate(rows):
        for label, (x, y, w, h) in enumerate(row):
            m = 6
            crop = mask[max(0, y - m):y + h + m, max(0, x - m):x + w + m]
            sample = normalize_digit(crop)
            folder = OUT / str(label)
            folder.mkdir(exist_ok=True)
            cv2.imwrite(str(folder / f"{member}_row{row_idx}.png"), sample)
            count += 1
    print(f"extracted {count} samples (10 per digit) into {OUT}")


if __name__ == "__main__":
    main()
