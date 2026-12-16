"""Configurable FER2013 convolutional classifier."""
from __future__ import annotations

import torch
from torch import nn


class FER2013CNN(nn.Module):
    def __init__(self, batch_norm: bool = False, dropout: float = 0.0, num_classes: int = 7):
        super().__init__()
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        def block(in_channels: int, out_channels: int) -> list[nn.Module]:
            layers: list[nn.Module] = [nn.Conv2d(in_channels, out_channels, 3, padding=1)]
            if batch_norm:
                layers.append(nn.BatchNorm2d(out_channels))
            layers.extend((nn.ReLU(inplace=True), nn.MaxPool2d(2)))
            return layers

        self.features = nn.Sequential(
            *block(1, 32), *block(32, 64), *block(64, 128), nn.AdaptiveAvgPool2d((6, 6))
        )
        head: list[nn.Module] = [nn.Flatten(), nn.Linear(128 * 6 * 6, 256), nn.ReLU(inplace=True)]
        if dropout:
            head.append(nn.Dropout(dropout))
        head.append(nn.Linear(256, num_classes))
        self.classifier = nn.Sequential(*head)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(inputs))
