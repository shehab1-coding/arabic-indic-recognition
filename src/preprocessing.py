"""Image preprocessing and digit segmentation with OpenCV.

The same normalization is used for training crops and for digits cropped
from a full handwritten number, so the model always sees the same format:
a white digit centered on a black 28x28 canvas.
"""
import cv2
import numpy as np

DIGITS_AR = "٠١٢٣٤٥٦٧٨٩"


def to_western(text):
    return "".join(str(DIGITS_AR.index(c)) if c in DIGITS_AR else c for c in text)


def to_arabic_indic(number):
    return "".join(DIGITS_AR[int(c)] for c in str(number))


def normalize_digit(binary_crop, size=28, pad=4):
    """Center a binary digit crop (white on black) on a size x size canvas."""
    ys, xs = np.where(binary_crop > 0)
    if len(xs) == 0:
        return np.zeros((size, size), dtype=np.uint8)
    crop = binary_crop[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    inner = size - 2 * pad
    scale = inner / max(h, w)
    new_h, new_w = max(1, round(h * scale)), max(1, round(w * scale))
    resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((size, size), dtype=np.uint8)
    y0, x0 = (size - new_h) // 2, (size - new_w) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
    return canvas


def preprocess_image(image):
    """Grayscale, denoise and threshold a photo into white ink on black."""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    # Otsu threshold; handwriting is normally darker than the paper.
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Make sure ink is white: if most pixels are white, invert.
    if np.mean(binary > 0) > 0.5:
        binary = cv2.bitwise_not(binary)
    # Remove small noise specks.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    return gray, binary


def segment_digits(image, min_area_ratio=0.0005):
    """Find digit contours, sort left to right, return boxes and crops.

    Returns (gray, binary, boxes, crops) where crops are normalized
    28x28 white-on-black images ready for the models.
    """
    gray, binary = preprocess_image(image)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    img_area = binary.shape[0] * binary.shape[1]
    boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w * h < img_area * min_area_ratio:
            continue
        if h < binary.shape[0] * 0.08:  # too short to be a digit
            continue
        boxes.append((x, y, w, h))
    # Merge boxes that overlap horizontally (broken strokes of one digit).
    boxes = _merge_overlapping(sorted(boxes))
    boxes.sort(key=lambda b: b[0])
    crops = []
    for x, y, w, h in boxes:
        m = max(2, int(0.08 * max(w, h)))
        x0, y0 = max(0, x - m), max(0, y - m)
        x1 = min(binary.shape[1], x + w + m)
        y1 = min(binary.shape[0], y + h + m)
        crops.append(normalize_digit(binary[y0:y1, x0:x1]))
    return gray, binary, boxes, crops


def _merge_overlapping(boxes):
    merged = []
    for box in boxes:
        x, y, w, h = box
        placed = False
        for i, (mx, my, mw, mh) in enumerate(merged):
            overlap = min(x + w, mx + mw) - max(x, mx)
            if overlap > 0.4 * min(w, mw):
                nx, ny = min(x, mx), min(y, my)
                merged[i] = (nx, ny, max(x + w, mx + mw) - nx,
                             max(y + h, my + mh) - ny)
                placed = True
                break
        if not placed:
            merged.append(box)
    return merged
