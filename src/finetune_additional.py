"""Fine-tune both models with the team-collected additional samples.

The additional samples (additional_samples/<label>/*.png, 28x28 white on
black) are mixed into a subset of the MADBase training data and oversampled
so the small hand-collected set has a visible effect, then each model is
fine-tuned briefly from its current weights with a low learning rate.
Accuracy is measured before and after on (a) the additional samples and
(b) the untouched 10,000-image MADBase test set. Note that after
fine-tuning the additional samples are training data, so their accuracy
is a training-set figure, not a held-out one.

Usage:
    python src/finetune_additional.py
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import load_dataset, split_train_val
from models import unfreeze_last_blocks
from pipeline import load_model
from train import augment, evaluate, make_loader, prepare_custom, prepare_transfer

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
torch.set_num_threads(4)
SEED = 42


def load_additional(pattern="*.png"):
    images, labels = [], []
    for label in range(10):
        for path in sorted((ROOT / "additional_samples" / str(label))
                           .glob(pattern)):
            images.append(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE))
            labels.append(label)
    return np.stack(images), np.array(labels, dtype=np.int64)


@torch.no_grad()
def accuracy(kind, model, x, y):
    model.eval()
    preds = []
    for i in range(0, len(y), 256):
        batch = x[i:i + 256]
        inputs = (prepare_custom(batch) if kind == "custom"
                  else prepare_transfer(batch))
        preds.append(model(torch.from_numpy(np.asarray(inputs)))
                     .argmax(1).numpy())
    preds = np.concatenate(preds)
    errors = [{"true": int(y[i]), "predicted": int(preds[i])}
              for i in range(len(y)) if preds[i] != y[i]]
    return float((preds == y).mean()), errors


def finetune(kind, model, x_mix, y_mix, epochs, lr):
    if kind == "custom":
        loader = make_loader(prepare_custom(x_mix), y_mix, batch=128)
        augment_fn = augment
    else:
        def collate(batch):
            xs = np.stack([b[0].numpy() for b in batch])
            ys = torch.stack([b[1] for b in batch])
            return prepare_transfer(xs), ys
        loader = DataLoader(
            TensorDataset(torch.from_numpy(x_mix), torch.from_numpy(y_mix)),
            batch_size=128, shuffle=True, collate_fn=collate)
        augment_fn = None
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum, correct, total = 0.0, 0, 0
        for xb, yb in loader:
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
        print(f"[{kind}] finetune epoch {epoch}/{epochs} "
              f"train_acc={correct / total:.4f} "
              f"loss={loss_sum / total:.4f}", flush=True)


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    x_add, y_add = load_additional()
    x_new, y_new = load_additional("member2_*.png")
    x_train, y_train, x_test, y_test = load_dataset()
    x_tr, y_tr, _, _ = split_train_val(x_train, y_train, seed=SEED)
    # Mix: 20,000 MADBase training images + additional samples x20.
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(y_tr), size=20000, replace=False)
    x_mix = np.concatenate([x_tr[idx]] + [x_add] * 20)
    y_mix = np.concatenate([y_tr[idx]] + [y_add] * 20)
    perm = rng.permutation(len(y_mix))
    x_mix, y_mix = x_mix[perm], y_mix[perm]
    print(f"additional={len(y_add)} mix={len(y_mix)}")

    results = {"additional_samples": int(len(y_add)),
               "member2_samples": int(len(y_new)), "models": {}}
    for kind, name, epochs, lr in (("custom", "custom_cnn", 2, 2e-4),
                                   ("transfer", "mobilenetv2_transfer",
                                    1, 5e-5)):
        model = load_model(kind)
        before_add, errors_before = accuracy(kind, model, x_add, y_add)
        before_new, errors_new_before = accuracy(kind, model, x_new, y_new)
        before_test, _ = accuracy(kind, model, x_test, y_test)
        print(f"{kind} before: additional={before_add:.4f} "
              f"member2={before_new:.4f} test={before_test:.4f}",
              flush=True)
        if kind == "transfer":
            for p in model.features.parameters():
                p.requires_grad = False
            unfreeze_last_blocks(model, n_blocks=4)
        start = time.time()
        finetune(kind, model, x_mix, y_mix, epochs, lr)
        elapsed = time.time() - start
        after_add, errors_after = accuracy(kind, model, x_add, y_add)
        after_new, errors_new_after = accuracy(kind, model, x_new, y_new)
        after_test, _ = accuracy(kind, model, x_test, y_test)
        print(f"{kind} after: additional={after_add:.4f} "
              f"member2={after_new:.4f} test={after_test:.4f} "
              f"({elapsed:.0f}s)", flush=True)
        torch.save(model.state_dict(), ROOT / "models" / f"{name}.pt")
        results["models"][name] = {
            "additional_accuracy_before": before_add,
            "additional_errors_before": errors_before,
            "member2_accuracy_before": before_new,
            "member2_errors_before": errors_new_before,
            "test_accuracy_before": before_test,
            "additional_accuracy_after": after_add,
            "additional_errors_after": errors_after,
            "member2_accuracy_after": after_new,
            "member2_errors_after": errors_new_after,
            "test_accuracy_after": after_test,
            "finetune_epochs": epochs,
            "finetune_seconds": elapsed,
        }
    (REPORTS / "additional_samples_results.json").write_text(
        json.dumps(results, indent=2))
    print("saved reports/additional_samples_results.json")


if __name__ == "__main__":
    main()
