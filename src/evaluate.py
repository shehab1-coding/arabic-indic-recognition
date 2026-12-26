"""Final evaluation of both models on the untouched 10,000-image test set.

Produces reports/metrics.json, training-curve and confusion-matrix figures,
and a full-number pipeline test on composite images built from test digits.
"""
import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import load_dataset
from pipeline import load_model, recognize_number
from preprocessing import DIGITS_AR
from train import prepare_custom, prepare_transfer

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
torch.set_num_threads(4)


@torch.no_grad()
def predict_all(kind, x_test):
    model = load_model(kind)
    preds, losses = [], []
    start = time.time()
    for i in range(0, len(x_test), 256):
        batch = x_test[i:i + 256]
        inputs = (prepare_custom(batch) if kind == "custom"
                  else prepare_transfer(batch))
        logits = model(torch.from_numpy(np.asarray(inputs)))
        preds.append(logits.argmax(1).numpy())
    elapsed = time.time() - start
    return np.concatenate(preds), elapsed


def plot_curves(name, history):
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [h["train_acc"] for h in history], marker="o",
                 label="Train")
    axes[0].plot(epochs, [h["val_acc"] for h in history], marker="o",
                 label="Validation")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy")
    axes[0].set_title(f"{name} - accuracy"); axes[0].legend(); axes[0].grid()
    axes[1].plot(epochs, [h["train_loss"] for h in history], marker="o",
                 label="Train")
    axes[1].plot(epochs, [h["val_loss"] for h in history], marker="o",
                 label="Validation")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
    axes[1].set_title(f"{name} - loss"); axes[1].legend(); axes[1].grid()
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}_curves.png", dpi=150)
    plt.close(fig)


def plot_confusion(name, y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"{name} - confusion matrix (test set)")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}_confusion.png", dpi=150)
    plt.close(fig)
    return cm.tolist()


def make_composite(x_test, y_test, indices, gap=18, scale=4):
    """Paste test digits side by side on white paper, like a written number."""
    digits = []
    for idx in indices:
        img = 255 - x_test[idx]  # back to black ink on white
        img = cv2.resize(img, (28 * scale, 28 * scale),
                         interpolation=cv2.INTER_CUBIC)
        digits.append(img)
    h = digits[0].shape[0] + 40
    w = sum(d.shape[1] for d in digits) + gap * (len(digits) + 1)
    canvas = np.full((h, w), 255, dtype=np.uint8)
    x = gap
    for d in digits:
        canvas[20:20 + d.shape[0], x:x + d.shape[1]] = d
        x += d.shape[1] + gap
    truth = "".join(str(y_test[i]) for i in indices)
    return canvas, truth


def full_number_test(x_test, y_test, n_numbers=100, seed=7):
    """Build composite multi-digit numbers from test digits and run the
    full OpenCV segmentation + recognition pipeline on them."""
    rng = np.random.default_rng(seed)
    results = {}
    examples = []
    for kind in ("custom", "transfer"):
        exact, digit_correct, digit_total, seg_ok = 0, 0, 0, 0
        for n in range(n_numbers):
            length = int(rng.integers(3, 7))
            idx = rng.integers(0, len(y_test), size=length)
            image, truth = make_composite(x_test, y_test, idx)
            out = recognize_number(image, kind)
            if len(out["digits"]) == length:
                seg_ok += 1
            if out["number_western"] == truth:
                exact += 1
            digit_correct += sum(1 for a, b in
                                 zip(out["number_western"], truth) if a == b)
            digit_total += length
            if kind == "custom" and n < 3:
                examples.append({"truth": truth,
                                 "predicted": out["number_western"],
                                 "confidences": out["confidences"]})
                cv2.imwrite(str(ROOT / "examples" /
                                f"composite_{n}_{truth}.png"), image)
        results[kind] = {
            "numbers_tested": n_numbers,
            "exact_number_accuracy": exact / n_numbers,
            "per_digit_accuracy": digit_correct / digit_total,
            "segmentation_success_rate": seg_ok / n_numbers,
        }
        print(kind, results[kind])
    results["examples"] = examples
    return results


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    _, _, x_test, y_test = load_dataset()
    metrics = {"test_size": int(len(y_test)), "models": {}}
    for kind, name in (("custom", "custom_cnn"),
                       ("transfer", "mobilenetv2_transfer")):
        training = json.loads((REPORTS / f"{name}_training.json").read_text())
        y_pred, elapsed = predict_all(kind, x_test)
        acc = accuracy_score(y_test, y_pred)
        # Mean cross-entropy on the test set.
        model = load_model(kind)
        losses = []
        with torch.no_grad():
            for i in range(0, len(x_test), 256):
                batch = x_test[i:i + 256]
                inputs = (prepare_custom(batch) if kind == "custom"
                          else prepare_transfer(batch))
                logits = model(torch.from_numpy(np.asarray(inputs)))
                losses.append(F.cross_entropy(
                    logits, torch.from_numpy(y_test[i:i + 256]),
                    reduction="sum").item())
        plot_curves(name, training["history"])
        cm = plot_confusion(name, y_test, y_pred)
        metrics["models"][name] = {
            "test_accuracy": float(acc),
            "test_loss": float(sum(losses) / len(y_test)),
            "training_time_sec": training["training_time_sec"],
            "model_size_mb": training["model_size_bytes"] / 1e6,
            "parameters": training["parameters"],
            "inference_ms_per_digit": elapsed / len(y_test) * 1000,
            "confusion_matrix": cm,
            "classification_report": classification_report(
                y_test, y_pred, digits=4),
        }
        print(f"{name}: test_acc={acc:.4f} "
              f"inference={elapsed/len(y_test)*1000:.2f} ms/digit")
    metrics["full_number_pipeline"] = full_number_test(x_test, y_test)
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("wrote", REPORTS / "metrics.json")


if __name__ == "__main__":
    main()
