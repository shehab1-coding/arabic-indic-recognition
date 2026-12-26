"""End-to-end pipeline: image of a number -> recognized number."""
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import CustomCNN, build_transfer_model
from preprocessing import segment_digits, to_arabic_indic
from train import prepare_custom, prepare_transfer

ROOT = Path(__file__).resolve().parent.parent
MODEL_FILES = {"custom": ROOT / "models" / "custom_cnn.pt",
               "transfer": ROOT / "models" / "mobilenetv2_transfer.pt"}
_cache = {}


def load_model(kind):
    if kind not in _cache:
        if kind == "custom":
            model = CustomCNN()
        else:
            model = build_transfer_model(freeze_backbone=False)
        model.load_state_dict(torch.load(MODEL_FILES[kind],
                                         map_location="cpu"))
        model.eval()
        _cache[kind] = model
    return _cache[kind]


@torch.no_grad()
def predict_crops(crops, kind="custom"):
    """crops: list of 28x28 uint8 arrays. Returns (digits, confidences)."""
    if not crops:
        return [], []
    x = np.stack(crops)
    model = load_model(kind)
    inputs = prepare_custom(x) if kind == "custom" else prepare_transfer(x)
    probs = F.softmax(model(torch.from_numpy(np.asarray(inputs))), dim=1)
    conf, pred = probs.max(dim=1)
    return pred.tolist(), [round(float(c), 4) for c in conf]


def recognize_number(image, kind="custom"):
    """Recognize a complete handwritten number from a BGR/gray image."""
    start = time.time()
    gray, binary, boxes, crops = segment_digits(image)
    digits, confidences = predict_crops(crops, kind)
    western = "".join(str(d) for d in digits)
    return {
        "digits": digits,
        "confidences": confidences,
        "number_western": western,
        "number_arabic_indic": to_arabic_indic(western) if western else "",
        "boxes": boxes,
        "crops": crops,
        "gray": gray,
        "binary": binary,
        "inference_time_sec": time.time() - start,
    }
