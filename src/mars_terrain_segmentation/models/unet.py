"""Small U-Net baseline for four-class MSL NavCam terrain segmentation."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _group_count(channels: int, preferred: int = 8) -> int:
    for groups in range(min(channels, preferred), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class ConvBlock(nn.Module):
    """Two convolution layers with normalization and ReLU activations."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        groups = _group_count(out_channels)
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs)


class UNet(nn.Module):
    """Four-level U-Net that returns per-class logits at input spatial size."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 4,
        base_channels: int = 16,
    ) -> None:
        super().__init__()
        if in_channels < 1 or num_classes < 2 or base_channels < 1:
            raise ValueError("in_channels/base_channels must be positive and num_classes at least 2")

        widths = [base_channels * (2**level) for level in range(5)]
        self.encoder1 = ConvBlock(in_channels, widths[0])
        self.encoder2 = ConvBlock(widths[0], widths[1])
        self.encoder3 = ConvBlock(widths[1], widths[2])
        self.encoder4 = ConvBlock(widths[2], widths[3])
        self.bottleneck = ConvBlock(widths[3], widths[4])
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.decoder4 = ConvBlock(widths[4] + widths[3], widths[3])
        self.decoder3 = ConvBlock(widths[3] + widths[2], widths[2])
        self.decoder2 = ConvBlock(widths[2] + widths[1], widths[1])
        self.decoder1 = ConvBlock(widths[1] + widths[0], widths[0])
        self.classifier = nn.Conv2d(widths[0], num_classes, kernel_size=1)

    @staticmethod
    def _upsample(inputs: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return F.interpolate(inputs, size=skip.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 4:
            raise ValueError(f"Expected BCHW input tensor, got shape {tuple(inputs.shape)}")

        skip1 = self.encoder1(inputs)
        skip2 = self.encoder2(self.pool(skip1))
        skip3 = self.encoder3(self.pool(skip2))
        skip4 = self.encoder4(self.pool(skip3))
        encoded = self.bottleneck(self.pool(skip4))

        decoded = self.decoder4(torch.cat((self._upsample(encoded, skip4), skip4), dim=1))
        decoded = self.decoder3(torch.cat((self._upsample(decoded, skip3), skip3), dim=1))
        decoded = self.decoder2(torch.cat((self._upsample(decoded, skip2), skip2), dim=1))
        decoded = self.decoder1(torch.cat((self._upsample(decoded, skip1), skip1), dim=1))
        return self.classifier(decoded)
