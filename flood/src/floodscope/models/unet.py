from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Dropout2d(dropout) if dropout else nn.Identity(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Dropout2d(dropout) if dropout else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class UNet(nn.Module):
    """Compact U-Net baseline for multi-band satellite tiles."""

    def __init__(self, in_channels: int = 2, classes: int = 2, width: int = 32,
                 dropout: float = 0.0) -> None:
        super().__init__()
        self.enc1 = ConvBlock(in_channels, width, dropout)
        self.enc2 = ConvBlock(width, width * 2, dropout)
        self.enc3 = ConvBlock(width * 2, width * 4, dropout)
        self.enc4 = ConvBlock(width * 4, width * 8, dropout)
        self.pool = nn.MaxPool2d(2)
        self.mid = ConvBlock(width * 8, width * 16, dropout)
        self.up4 = nn.ConvTranspose2d(width * 16, width * 8, 2, stride=2)
        self.dec4 = ConvBlock(width * 16, width * 8, dropout)
        self.up3 = nn.ConvTranspose2d(width * 8, width * 4, 2, stride=2)
        self.dec3 = ConvBlock(width * 8, width * 4, dropout)
        self.up2 = nn.ConvTranspose2d(width * 4, width * 2, 2, stride=2)
        self.dec2 = ConvBlock(width * 4, width * 2, dropout)
        self.up1 = nn.ConvTranspose2d(width * 2, width, 2, stride=2)
        self.dec1 = ConvBlock(width * 2, width, dropout)
        self.head = nn.Conv2d(width, classes, 1)

    @staticmethod
    def _join(up: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        if up.shape[-2:] != skip.shape[-2:]:
            up = nn.functional.interpolate(up, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat((up, skip), dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x)[1]

    def forward_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a = self.enc1(x)
        b = self.enc2(self.pool(a))
        c = self.enc3(self.pool(b))
        d = self.enc4(self.pool(c))
        z = self.mid(self.pool(d))
        z = self.dec4(self._join(self.up4(z), d))
        z = self.dec3(self._join(self.up3(z), c))
        z = self.dec2(self._join(self.up2(z), b))
        z = self.dec1(self._join(self.up1(z), a))
        return z, self.head(z)
