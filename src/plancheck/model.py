"""The walkable-ground model: LR-ASPP on MobileNetV3, small enough for a robot."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torchvision.models import MobileNet_V3_Large_Weights
from torchvision.models.segmentation import lraspp_mobilenet_v3_large

from .clearance import WALKABLE


class WalkableNet(nn.Module):
    """RGB in [0, 1], [N, 3, H, W] -> logits [N, 2, H, W] for (blocked, walkable)."""

    def __init__(self, pretrained=True):
        super().__init__()
        backbone = MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
        self.net = lraspp_mobilenet_v3_large(weights=None, weights_backbone=backbone, num_classes=2)
        for m in self.net.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.momentum = 0.1  # torchvision's 0.01 lags thousands of steps behind; our runs are short
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[:, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[:, None, None])

    def forward(self, x):
        return self.net((x - self.mean) / self.std)["out"]


@torch.inference_mode()
def walkable_probability(model: nn.Module, frames: np.ndarray, device) -> np.ndarray:
    """uint8 RGB frames [N, H, W, 3] -> probability of walkable [N, H, W]."""
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
        raise ValueError(f"frames must be uint8 [N, H, W, 3], got {frames.dtype} {frames.shape}")
    model.eval()
    out = []
    for k in range(0, len(frames), 16):
        x = torch.from_numpy(frames[k : k + 16].transpose(0, 3, 1, 2).copy()).to(device).float() / 255
        out.append(model(x).softmax(1)[:, WALKABLE].float().cpu().numpy())
    return np.concatenate(out)
