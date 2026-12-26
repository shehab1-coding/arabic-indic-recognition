"""The two models compared in this project.

1. CustomCNN   - a small CNN designed and trained from scratch (28x28 input).
2. TransferCNN - MobileNetV2 pre-trained on ImageNet, adapted to 10 classes.
"""
import torch
import torch.nn as nn
from torchvision import models


class CustomCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),                      # 28 -> 14
            nn.Dropout(0.15),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),                      # 14 -> 7
            nn.Dropout(0.20),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),                      # 7 -> 3
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, 256), nn.ReLU(), nn.Dropout(0.35),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_transfer_model(num_classes=10, freeze_backbone=True):
    """MobileNetV2 with a new 10-class head.

    The backbone starts frozen; the last blocks can be unfrozen later
    for a short fine-tuning stage.
    """
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1
    model = models.mobilenet_v2(weights=weights)
    if freeze_backbone:
        for p in model.features.parameters():
            p.requires_grad = False
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(in_features, num_classes),
    )
    return model


def unfreeze_last_blocks(model, n_blocks=4):
    blocks = list(model.features.children())
    for block in blocks[-n_blocks:]:
        for p in block.parameters():
            p.requires_grad = True
