"""Réseau de type TrackNetV2 : encodeur-décodeur (U-Net, blocs VGG).

Entrée  : N frames consécutives empilées sur les canaux -> (B, 3*N, H, W)
Sortie  : une heatmap par frame                          -> (B, N, H, W), valeurs dans [0, 1]
H et W doivent être divisibles par 8 (ex. 288x512).
"""

import torch
from torch import nn


def _conv_block(in_ch: int, out_ch: int, n: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(n):
        layers += [
            nn.Conv2d(in_ch if i == 0 else out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
    return nn.Sequential(*layers)


class TrackNet(nn.Module):
    def __init__(self, in_frames: int = 3, out_frames: int = 3) -> None:
        super().__init__()
        self.enc1 = _conv_block(3 * in_frames, 64, 2)
        self.enc2 = _conv_block(64, 128, 2)
        self.enc3 = _conv_block(128, 256, 3)
        self.bottleneck = _conv_block(256, 512, 3)
        self.dec3 = _conv_block(512 + 256, 256, 3)
        self.dec2 = _conv_block(256 + 128, 128, 2)
        self.dec1 = _conv_block(128 + 64, 64, 2)
        self.head = nn.Conv2d(64, out_frames, 1)
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up(d2), e1], dim=1))
        return torch.sigmoid(self.head(d1))


def weighted_bce(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """BCE pondérée façon focal loss (TrackNetV2) : gère le déséquilibre balle / fond."""
    pred = pred.clamp(eps, 1 - eps)
    loss = -(
        (1 - pred) ** 2 * target * torch.log(pred) + pred**2 * (1 - target) * torch.log(1 - pred)
    )
    return loss.mean()
