"""Train both models on MADBase and save them with their training history.

Usage:
    python src/train.py            # trains Custom CNN then MobileNetV2
    python src/train.py custom     # only the Custom CNN
    python src/train.py transfer   # only the transfer model

The original 10,000-image test set is never used here; a validation set
(10% of the training data, stratified) is used for model selection.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import load_dataset, split_train_val
from models import CustomCNN, build_transfer_model, unfreeze_last_blocks

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
REPORTS = ROOT / "reports"
torch.set_num_threads(4)
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)


def augment(x, max_shift=2, max_angle=10):
    """Light augmentation: small shifts and rotations, applied per batch."""
    n = x.shape[0]
    angles = (torch.rand(n) * 2 - 1) * (max_angle * np.pi / 180)
    shifts = (torch.rand(n, 2) * 2 - 1) * (max_shift / 14.0)
    cos, sin = torch.cos(angles), torch.sin(angles)
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0], theta[:, 0, 1] = cos, -sin
    theta[:, 1, 0], theta[:, 1, 1] = sin, cos
    theta[:, 0, 2], theta[:, 1, 2] = shifts[:, 0], shifts[:, 1]
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, align_corners=False, padding_mode="zeros")


def make_loader(x, y, batch=128, shuffle=True):
    ds = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    return DataLoader(ds, batch_size=batch, shuffle=shuffle)


def prepare_custom(x):
    return (x.astype(np.float32) / 255.0)[:, None]


def prepare_transfer(x, size=64):
    """Upscale to 64x64, repeat to 3 channels, ImageNet normalization."""
    t = torch.from_numpy(x.astype(np.float32) / 255.0)[:, None]
    t = F.interpolate(t, size=(size, size), mode="bilinear",
                      align_corners=False)
    t = t.repeat(1, 3, 1, 1)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (t - mean) / std


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    for xb, yb in loader:
        logits = model(xb)
        loss_sum += F.cross_entropy(logits, yb, reduction="sum").item()
        correct += (logits.argmax(1) == yb).sum().item()
        total += len(yb)
    return loss_sum / total, correct / total


def train_epochs(model, train_loader, val_loader, epochs, lr, wd=1e-4,
                 augment_fn=None, label=""):
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum, correct, total = 0.0, 0, 0
        for xb, yb in train_loader:
            if augment_fn is not None:
                xb = augment_fn(xb)
            opt.zero_grad()
            logits = model(xb)
            loss = F.cross_entropy(logits, yb, label_smoothing=0.05)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
            total += len(yb)
        sched.step()
        val_loss, val_acc = evaluate(model, val_loader)
        row = {"epoch": epoch, "train_loss": loss_sum / total,
               "train_acc": correct / total,
               "val_loss": val_loss, "val_acc": val_acc}
        history.append(row)
        print(f"[{label}] epoch {epoch}/{epochs} "
              f"train_acc={row['train_acc']:.4f} val_acc={val_acc:.4f} "
              f"val_loss={val_loss:.4f}", flush=True)
    return history


def save_result(name, model, history, train_seconds, extra):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = MODELS_DIR / f"{name}.pt"
    torch.save(model.state_dict(), path)
    result = {"model": name, "training_time_sec": train_seconds,
              "model_size_bytes": path.stat().st_size,
              "parameters": sum(p.numel() for p in model.parameters()),
              "history": history, **extra}
    (REPORTS / f"{name}_training.json").write_text(
        json.dumps(result, indent=2))
    print(f"saved {path} ({path.stat().st_size/1e6:.2f} MB), "
          f"training time {train_seconds:.1f}s")
    return result


def train_custom(x_tr, y_tr, x_val, y_val):
    train_loader = make_loader(prepare_custom(x_tr), y_tr, batch=128)
    val_loader = make_loader(prepare_custom(x_val), y_val, batch=256,
                             shuffle=False)
    model = CustomCNN()
    start = time.time()
    history = train_epochs(model, train_loader, val_loader, epochs=15,
                           lr=1e-3, augment_fn=augment, label="custom")
    return save_result("custom_cnn", model, history, time.time() - start,
                       {"input_size": 28, "epochs": 15})


def train_transfer(x_tr, y_tr, x_val, y_val):
    # Convert each batch to 64x64 on the fly to keep memory low.
    def collate(batch):
        xs = np.stack([b[0].numpy() for b in batch])
        ys = torch.stack([b[1] for b in batch])
        return prepare_transfer(xs), ys
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)),
        batch_size=128, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_val), torch.from_numpy(y_val)),
        batch_size=128, shuffle=False, collate_fn=collate)
    model = build_transfer_model(freeze_backbone=True)
    start = time.time()
    # Stage 1: train only the new classifier head.
    history = train_epochs(model, train_loader, val_loader, epochs=2,
                           lr=1e-3, label="transfer-head")
    # Stage 2: fine-tune the last blocks with a small learning rate.
    unfreeze_last_blocks(model, n_blocks=4)
    history += train_epochs(model, train_loader, val_loader, epochs=2,
                            lr=1e-4, label="transfer-finetune")
    for i, row in enumerate(history, 1):
        row["epoch"] = i
    return save_result("mobilenetv2_transfer", model, history,
                       time.time() - start,
                       {"input_size": 64, "epochs": 4,
                        "pretrained": "MobileNetV2 ImageNet1K V1"})


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    x_train, y_train, _, _ = load_dataset()
    x_tr, y_tr, x_val, y_val = split_train_val(x_train, y_train, seed=SEED)
    print(f"train={len(y_tr)} val={len(y_val)} (test set untouched)")
    if which in ("both", "custom"):
        train_custom(x_tr, y_tr, x_val, y_val)
    if which in ("both", "transfer"):
        train_transfer(x_tr, y_tr, x_val, y_val)


if __name__ == "__main__":
    main()
