# Arabic-Indic Handwritten Number Recognition

**Project page:** https://shehab1-coding.github.io/arabic-indic-recognition/ (results and how to run the Streamlit app locally)

A Computer Vision project that reads handwritten Arabic-Indic digits
(٠١٢٣٤٥٦٧٨٩) from an image, separates the digits with OpenCV, recognizes
each digit with a deep-learning model, and combines them into the complete
number. Two models are built and compared:

1. **Custom CNN** — designed and trained from scratch (28×28 input).
2. **MobileNetV2 (Transfer Learning)** — pre-trained on ImageNet, adapted
   to 10 classes and fine-tuned (64×64 input).

## Results (summary)

Both models were evaluated on the same untouched test set of 10,000 images
and with the same segmentation pipeline. Full numbers are in
`reports/comparison_report.md`.

| Metric | Custom CNN | MobileNetV2 Transfer |
|---|---|---|
| Test accuracy | **99.32%** | 98.35% |
| Test loss | **0.067** | 0.099 |
| Training time (CPU) | 52.7 min | 67.4 min |
| Model size | **1.76 MB** | 9.19 MB |
| Inference time | **2.62 ms/digit** | 10.86 ms/digit |
| Complete-number accuracy (100 composite numbers) | **95%** | 85% |

The Custom CNN performed better on this task: the dataset is large
(60,000 training images) and the images are simple 28×28 grayscale digits,
so a small network trained from scratch learns the digit shapes directly.
ImageNet features are designed for color photos of objects and transfer
less well to thin handwritten strokes, and MobileNetV2 also needs larger
inputs, which makes it slower and bigger.

## Dataset

**MADBase** — Arabic handwritten digits written by 700 participants,
60,000 training and 10,000 test images, 28×28 grayscale, 10 classes (0–9).

- Source: https://github.com/mloey/Arabic-Handwritten-Digits-Dataset
- Also mirrored at: https://huggingface.co/datasets/galilai-group/arabic-digits
- Reference: El-Sawy, El-Bakry & Loey, "CNN for Handwritten Arabic Digits
  Recognition Based on LeNet-5", AISI 2016.

Download the two zip files into `data/raw/`:

- `Train Images.zip` → save as `data/raw/train_images.zip`
- `Test Images.zip` → save as `data/raw/test_images.zip`

Split used in this project: the original test set (10,000) is kept only for
final evaluation. The training set is split stratified into 54,000 training
and 6,000 validation images (seed 42).

Additional team-collected samples go in `additional_samples/` — see the
README inside that folder for how to collect, crop and label them.
So far 249 samples from two team members have been extracted with
OpenCV and added through fine-tuning (`src/finetune_additional.py`):
100 samples from the first member (each digit written 10 times) and 149
samples from the second member (15 rows of ٠–٩; one overwritten ٨ was
excluded as unclear, so digit 8 has 14 samples from that sheet). On the
second member's 149 samples, before fine-tuning the Custom CNN scored
91.28% and MobileNetV2 80.54%; after fine-tuning on all 249 collected
samples both reach 100% on them, while MADBase test accuracy stays
essentially unchanged (Custom 99.21%, MobileNetV2 98.12%). Details are
in `reports/comparison_report.md`.

## Pre-trained model source

MobileNetV2 with ImageNet1K V1 weights from `torchvision`
(`torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1`). The classifier
head was replaced with a 10-class layer; the backbone was first frozen
while the head trained, then the last 4 blocks were fine-tuned.

## Project structure

```
arabic-indic-recognition/
├── app.py                  # Streamlit web application
├── requirements.txt
├── src/
│   ├── dataset.py          # MADBase loading and train/val split
│   ├── preprocessing.py    # OpenCV preprocessing + digit segmentation
│   ├── models.py           # Custom CNN and MobileNetV2 definitions
│   ├── train.py            # Training both models
│   ├── evaluate.py         # Test evaluation, figures, pipeline test
│   ├── extract_additional_samples.py  # Crop a sample sheet into digits
│   ├── finetune_additional.py         # Fine-tune with collected samples
│   └── pipeline.py         # Image -> complete number
├── models/                 # Trained model weights (generated, not in repo)
├── reports/                # Metrics, comparison report, figures
├── additional_samples/     # Team-collected samples (see its README)
└── data/raw/               # Dataset zip files (download, see above)
```

## Installation

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

For a CPU-only PyTorch install (smaller download):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install opencv-python-headless scikit-learn matplotlib streamlit pillow numpy pandas
```

## Run the application

```bash
streamlit run app.py
```

Upload an image of a handwritten number, choose the model in the sidebar,
and the app shows the processed image with detected digit boxes, the
individual digit crops with confidence, and the final number in both
Arabic-Indic (٠١٢٣) and Western (0123) digits. Note: trained weights are
not stored in this repository; train the models first (see below) so that
`models/custom_cnn.pt` and `models/mobilenetv2_transfer.pt` exist.

## Reproduce the experiments

```bash
python src/train.py            # train both models (CPU, about 2 hours)
python src/train.py custom     # or train one model only
python src/train.py transfer
python src/evaluate.py         # test metrics, figures, pipeline test
python src/extract_additional_samples.py <sheet.jpg> member1
python src/finetune_additional.py   # add collected samples, measure before/after
```

Training details: AdamW optimizer, label smoothing 0.05, cosine learning
rate schedule, light augmentation (small shifts/rotations) for the Custom
CNN. Custom CNN: 15 epochs, batch 128, lr 1e-3. MobileNetV2: 2 epochs
training the head only (lr 1e-3), then 2 epochs fine-tuning the last
4 blocks (lr 1e-4), batch 128, inputs upscaled to 64×64 with ImageNet
normalization.

## How recognition works

1. Convert to grayscale, blur, and Otsu-threshold so the ink is white on
   black; remove small noise with a morphological opening.
2. `cv2.findContours` finds digit regions; bounding boxes are filtered,
   overlapping boxes merged, and sorted left to right.
3. Each crop is padded, centered and resized to 28×28 — the same format
   used in training.
4. The selected model classifies each crop; predictions are joined in
   order into the final number.
