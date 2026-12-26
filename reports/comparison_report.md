# Model Comparison Report — Arabic-Indic Handwritten Number Recognition

## Setup

- **Dataset:** MADBase Arabic handwritten digits
  (https://github.com/mloey/Arabic-Handwritten-Digits-Dataset) —
  60,000 training / 10,000 test images, 28×28 grayscale, classes 0–9
  (Arabic-Indic ٠–٩).
- **Split:** 54,000 train / 6,000 validation (stratified, seed 42) from the
  training set. The original 10,000-image test set was not used during
  training or model selection and is used here for final evaluation only.
- **Fair comparison:** both models are evaluated on the same test set and
  through the same OpenCV segmentation pipeline.
- **Hardware:** CPU only.

## Models

### Custom CNN (from scratch)
Three convolutional blocks (32 → 64 → 128 filters, batch normalization,
max-pooling, dropout), then a 256-unit fully connected layer and a
10-class output. Input 28×28 grayscale. 437,226 parameters.
Trained 15 epochs, batch 128, AdamW lr 1e-3, label smoothing 0.05,
light shift/rotation augmentation, cosine schedule.
Final validation accuracy: 99.63%.

### MobileNetV2 (Transfer Learning)
Pre-trained on ImageNet (torchvision ImageNet1K V1 weights). The
classifier was replaced with a 10-class layer. Inputs are upscaled to
64×64, repeated to 3 channels and normalized with ImageNet mean/std.
Training: 2 epochs for the new head with the backbone frozen (lr 1e-3),
then 2 epochs fine-tuning the last 4 blocks (lr 1e-4). Batch 128.
2,236,682 parameters. Final validation accuracy: 98.83%.

## Results on the test set (10,000 images)

| Metric | Custom CNN | MobileNetV2 Transfer |
|---|---|---|
| Test accuracy | **99.32%** | 98.35% |
| Test loss | **0.067** | 0.099 |
| Training time | **52.7 min** | 67.4 min |
| Model size | **1.76 MB** | 9.19 MB |
| Parameters | **437,226** | 2,236,682 |
| Inference time | **2.62 ms/digit** | 10.86 ms/digit |

## Complete-number pipeline test

100 composite multi-digit numbers (3–6 digits each) were built from test
digits that the models never trained on, pasted side by side on a white
background like a written number, and passed through the full pipeline
(grayscale → threshold → noise removal → `findContours` → sort left to
right → crop/pad/center/resize → classify → join).

| Metric | Custom CNN | MobileNetV2 Transfer |
|---|---|---|
| Segmentation success (correct digit count) | 99% | 99% |
| Per-digit accuracy in numbers | **98.39%** | 96.70% |
| Exact complete-number accuracy | **95%** | 85% |

Example composite images are in `examples/` (the file name contains the
true number, e.g. `composite_0_575312.png` was recognized as 575312).

## Figures

- `figures/custom_cnn_curves.png`, `figures/mobilenetv2_transfer_curves.png`
  — training/validation accuracy and loss per epoch.
- `figures/custom_cnn_confusion.png`,
  `figures/mobilenetv2_transfer_confusion.png` — confusion matrices on
  the test set.
- `metrics.json` — all measured values, including per-class reports.

## Discussion

The Custom CNN is better on every metric in this project. The main
reasons:

1. **Data size and simplicity.** With 54,000 training images of simple
   28×28 grayscale digits, a small CNN trained from scratch has more than
   enough data to learn the stroke patterns of Arabic-Indic digits
   directly.
2. **Domain gap.** MobileNetV2 features were learned from color photos of
   objects (ImageNet). Thin black-and-white handwriting strokes look very
   different, so the transferred features help less; even after
   fine-tuning the last blocks it stayed about 1% behind.
3. **Input size cost.** The transfer model needs 64×64×3 inputs instead of
   28×28×1, so it is about 4× slower per digit and its file is about 5×
   larger, with no accuracy benefit here.

Transfer learning would be expected to help more if the training set were
small, or if the input images were natural photos with complex
backgrounds. For this dataset and task, the Custom CNN is the recommended
model, and it is the default in the application.

## Limitations

- The composite-number test uses clean pasted digits; real photos with
  shadows, tilt or touching digits will be harder for segmentation.
- Digits that touch each other may be merged into one contour.
- Additional handwritten samples collected by the team (Phase 1) are added
  under `additional_samples/`; so far they come from two team members
  (249 samples), and the results with them are reported in the
  "Additional team-collected samples" section below.

## Additional team-collected samples

So far, 249 additional samples have been collected from two team members
on lined notebook paper in blue pen (the original sheet photos are kept
in `additional_samples/sheet_member1.jpg` and
`additional_samples/sheet_member2.jpg`):

- Member 1: the digits ٠–٩ written 10 times each — 100 samples.
- Member 2: the digits ٠–٩ written 15 times each — 149 usable samples.
  One ٨ in the tenth row was written over itself and was excluded as
  unclear, so digit 8 has 14 samples from this sheet.

The samples were extracted automatically with OpenCV: blue ink is
separated from the grey notebook lines by colour, contours are grouped
into rows and sorted right to left (labels 0–9), split strokes are
merged, and each digit is centered and resized to 28×28 white-on-black
with the same normalization used in training. All usable digits were
extracted into `additional_samples/<label>/`. Samples from the remaining
team member are still to be added.

The first member's 100 samples were added first: before fine-tuning the
Custom CNN recognized 100% of them and MobileNetV2 90%; after fine-tuning
both reached 100% on them, with MADBase test accuracy 99.31% (Custom)
and 98.27% (MobileNetV2).

Both models were then tested on the second member's 149 samples before
any further retraining:

| Metric | Custom CNN | MobileNetV2 Transfer |
|---|---|---|
| Accuracy on member 2's 149 samples (before) | **91.28%** | 80.54% |
| Accuracy on all 249 collected samples (before) | **94.78%** | 88.35% |
| MADBase test accuracy (before) | 99.31% | 98.27% |

The models were then fine-tuned again from their current weights on a mix
of 20,000 MADBase training images plus all 249 collected samples
oversampled ×20 (Custom CNN: 2 epochs, lr 2e-4; MobileNetV2: 1 epoch on
the head and last 4 blocks, lr 5e-5), using `src/finetune_additional.py`.
Results after fine-tuning:

| Metric | Custom CNN | MobileNetV2 Transfer |
|---|---|---|
| Accuracy on member 2's 149 samples (after) | **100%** | **100%** |
| Accuracy on all 249 collected samples (after) | **100%** | **100%** |
| MADBase test accuracy (after) | **99.21%** | 98.12% |

After fine-tuning the collected samples are training data, so their 100%
is a training-set figure; the honest generalization check is the
untouched MADBase test set, where accuracy stayed essentially unchanged
(99.31% → 99.21% and 98.27% → 98.12%). Full measured values are in
`additional_samples_results.json`.
