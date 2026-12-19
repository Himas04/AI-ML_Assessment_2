"""Configurable FER2013 convolutional classifier."""
from __future__ import annotations

import torch
from torch import nn


class FER2013CNN(nn.Module):
    def __init__(
        self,
        batch_norm: bool = False,
        dropout: float = 0.0,
        num_classes: int = 7,
        double_conv: bool = False,
        global_avg_pool: bool = False,
    ):
        super().__init__()
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        def conv_unit(in_ch: int, out_ch: int) -> list[nn.Module]:
            layers: list[nn.Module] = [nn.Conv2d(in_ch, out_ch, 3, padding=1)]
            if batch_norm:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU(inplace=True))
            return layers

        def block(in_channels: int, out_channels: int) -> list[nn.Module]:
            layers = conv_unit(in_channels, out_channels)
            if double_conv:
                layers.extend(conv_unit(out_channels, out_channels))
            layers.append(nn.MaxPool2d(2))
            return layers

        pool_size = (1, 1) if global_avg_pool else (6, 6)
        flat_dim = 128 if global_avg_pool else 128 * 6 * 6
        hidden_dim = 128 if global_avg_pool else 256

        self.features = nn.Sequential(
            *block(1, 32), *block(32, 64), *block(64, 128), nn.AdaptiveAvgPool2d(pool_size)
        )
        head: list[nn.Module] = [nn.Flatten(), nn.Linear(flat_dim, hidden_dim), nn.ReLU(inplace=True)]
        if dropout:
            head.append(nn.Dropout(dropout))
        head.append(nn.Linear(hidden_dim, num_classes))
        self.classifier = nn.Sequential(*head)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(inputs))
