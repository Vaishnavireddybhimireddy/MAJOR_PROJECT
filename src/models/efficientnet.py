"""EfficientNet-B0 shared encoder and classification baselines."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from src.config import NUM_CLASSES
from src.models.cbam import CBAM


class EfficientNetB0Encoder(nn.Module):
    """EfficientNet-B0 backbone exposing multi-scale skip maps (C1..C5) with optional CBAM.

    For (B, 3, 256, 256) input:
      - C1 (features[0..1]): (B, 16, 128, 128)
      - C2 (features[2]):    (B, 24, 64, 64)
      - C3 (features[3]):    (B, 40, 32, 32)   [+ CBAM if enabled]
      - C4 (features[4..5]): (B, 112, 16, 16)  [+ CBAM if enabled]
      - C5 (features[6..8]): (B, 1280, 8, 8)   [+ CBAM if enabled]
    """

    OUT_CHANNELS: tuple[int, int, int, int, int] = (16, 24, 40, 112, 1280)

    def __init__(self, pretrained: bool = True, use_cbam: bool = True) -> None:
        super().__init__()
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = efficientnet_b0(weights=weights)
        features = backbone.features

        self.stage_c1 = nn.Sequential(features[0], features[1])
        self.stage_c2 = features[2]
        self.stage_c3 = features[3]
        self.stage_c4 = nn.Sequential(features[4], features[5])
        self.stage_c5 = nn.Sequential(features[6], features[7], features[8])

        self.use_cbam = use_cbam
        if use_cbam:
            self.cbam_c3 = CBAM(40)
            self.cbam_c4 = CBAM(112)
            self.cbam_c5 = CBAM(1280)
        else:
            self.cbam_c3 = None
            self.cbam_c4 = None
            self.cbam_c5 = None

    def freeze_backbone(self) -> None:
        """Freeze EfficientNet convolutional stages while keeping CBAM blocks trainable."""
        for mod in (
            self.stage_c1,
            self.stage_c2,
            self.stage_c3,
            self.stage_c4,
            self.stage_c5,
        ):
            for param in mod.parameters():
                param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        """Unfreeze all EfficientNet backbone stages for end-to-end fine-tuning."""
        for mod in (
            self.stage_c1,
            self.stage_c2,
            self.stage_c3,
            self.stage_c4,
            self.stage_c5,
        ):
            for param in mod.parameters():
                param.requires_grad = True

    def forward(
        self, x: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        c1 = self.stage_c1(x)
        c2 = self.stage_c2(c1)
        c3_raw = self.stage_c3(c2)
        c3 = self.cbam_c3(c3_raw) if self.cbam_c3 is not None else c3_raw
        c4_raw = self.stage_c4(c3)
        c4 = self.cbam_c4(c4_raw) if self.cbam_c4 is not None else c4_raw
        c5_raw = self.stage_c5(c4)
        c5 = self.cbam_c5(c5_raw) if self.cbam_c5 is not None else c5_raw
        return {"c1": c1, "c2": c2, "c3": c3, "c4": c4, "c5": c5}


class EfficientNetClassificationHead(nn.Module):
    """Global average pooling + dropout + linear classifier returning raw logits."""

    def __init__(
        self, in_channels: int = 1280, num_classes: int = NUM_CLASSES, dropout: float = 0.2
    ) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(in_channels, num_classes)

    def forward(self, bottleneck: torch.Tensor) -> torch.Tensor:
        pooled = self.flatten(self.pool(bottleneck))
        return self.fc(self.dropout(pooled))


class EfficientNetClassifier(nn.Module):
    """Classification-only baseline (EfficientNet-B0 or EfficientNet-B0 + CBAM)."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        use_cbam: bool = False,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.encoder = EfficientNetB0Encoder(pretrained=pretrained, use_cbam=use_cbam)
        self.classifier = EfficientNetClassificationHead(
            in_channels=1280, num_classes=num_classes, dropout=dropout
        )
        self.supports_segmentation = False

    def freeze_encoder(self) -> None:
        self.encoder.freeze_backbone()

    def unfreeze_encoder(self) -> None:
        self.encoder.unfreeze_backbone()

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> dict[str, Any]:
        feats = self.encoder(x)
        logits = self.classifier(feats["c5"])
        out: dict[str, Any] = {"logits": logits, "seg_logits": None}
        if return_features:
            out["features"] = feats
        return out
