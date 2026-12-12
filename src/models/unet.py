"""Enhanced U-Net decoder with skip connections and optional CBAM attention."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.cbam import CBAM


class ConvBlock(nn.Module):
    """Two 3x3 Conv-BatchNorm-SiLU layers for decoder feature refinement."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNetDecoderStage(nn.Module):
    """Upsample + skip concatenation + ConvBlock + optional CBAM."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        use_cbam: bool = True,
    ) -> None:
        super().__init__()
        self.conv = ConvBlock(in_channels + skip_channels, out_channels)
        self.cbam = CBAM(out_channels) if use_cbam else None

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        merged = torch.cat([up, skip], dim=1)
        out = self.conv(merged)
        if self.cbam is not None:
            out = self.cbam(out)
        return out


class EnhancedUNetDecoder(nn.Module):
    """Multi-scale U-Net decoder turning EfficientNet skip features into (B, 1, 256, 256)."""

    def __init__(
        self,
        encoder_channels: tuple[int, int, int, int, int] = (16, 24, 40, 112, 1280),
        decoder_channels: tuple[int, int, int, int] = (256, 128, 64, 32),
        use_cbam: bool = True,
        out_channels: int = 1,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4, c5 = encoder_channels
        d1, d2, d3, d4 = decoder_channels

        self.dec_stage1 = UNetDecoderStage(c5, c4, d1, use_cbam=use_cbam)
        self.dec_stage2 = UNetDecoderStage(d1, c3, d2, use_cbam=use_cbam)
        self.dec_stage3 = UNetDecoderStage(d2, c2, d3, use_cbam=False)
        self.dec_stage4 = UNetDecoderStage(d3, c1, d4, use_cbam=False)

        self.final_refine = nn.Sequential(
            ConvBlock(d4, 16),
            nn.Conv2d(16, out_channels, kernel_size=1),
        )

    def forward(
        self,
        skips: dict[str, torch.Tensor],
        target_size: tuple[int, int] = (256, 256),
        return_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        d1 = self.dec_stage1(skips["c5"], skips["c4"])  # 16x16
        d2 = self.dec_stage2(d1, skips["c3"])           # 32x32
        d3 = self.dec_stage3(d2, skips["c2"])           # 64x64
        d4 = self.dec_stage4(d3, skips["c1"])           # 128x128

        up_full = F.interpolate(d4, size=target_size, mode="bilinear", align_corners=False)
        seg_logits = self.final_refine(up_full)         # (B, 1, 256, 256)

        if return_features:
            return seg_logits, {"d1": d1, "d2": d2, "d3": d3, "d4": d4}
        return seg_logits
