"""Shared-encoder Multi-Task Wheat Disease Classification & Segmentation Model."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from src.config import NUM_CLASSES
from src.models.efficientnet import (
    EfficientNetB0Encoder,
    EfficientNetClassificationHead,
    EfficientNetClassifier,
)
from src.models.unet import EnhancedUNetDecoder


class WheatMultiTaskModel(nn.Module):
    """EfficientNet-B0 + CBAM Attention + Enhanced U-Net Multi-Task Architecture."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        use_cbam: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.encoder = EfficientNetB0Encoder(pretrained=pretrained, use_cbam=use_cbam)
        self.classifier = EfficientNetClassificationHead(
            in_channels=1280, num_classes=num_classes, dropout=dropout
        )
        self.decoder = EnhancedUNetDecoder(
            encoder_channels=self.encoder.OUT_CHANNELS,
            use_cbam=use_cbam,
            out_channels=1,
        )
        self.supports_segmentation = True

    def freeze_encoder(self) -> None:
        self.encoder.freeze_backbone()

    def unfreeze_encoder(self) -> None:
        self.encoder.unfreeze_backbone()

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> dict[str, Any]:
        enc_feats = self.encoder(x)
        cls_logits = self.classifier(enc_feats["c5"])

        target_hw = (int(x.shape[-2]), int(x.shape[-1]))
        if return_features:
            seg_logits, dec_feats = self.decoder(
                enc_feats, target_size=target_hw, return_features=True
            )
            features = {**enc_feats, **dec_feats}
            return {
                "logits": cls_logits,
                "seg_logits": seg_logits,
                "features": features,
            }

        seg_logits = self.decoder(enc_feats, target_size=target_hw, return_features=False)
        return {"logits": cls_logits, "seg_logits": seg_logits}


MODEL_REGISTRY = {
    "efficientnet_b0": "EfficientNet-B0 (Classification Baseline)",
    "efficientnet_b0_cbam": "EfficientNet-B0 + CBAM (Attention Classification)",
    "multitask_unet": "EfficientNet-B0 + CBAM + Enhanced U-Net (Multi-Task)",
}


def build_model(
    arch_name: str,
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    dropout: float = 0.2,
) -> nn.Module:
    """Instantiate baseline or proposed model uniformly by architecture key."""
    key = arch_name.strip().lower()
    if key == "efficientnet_b0":
        return EfficientNetClassifier(
            num_classes=num_classes, pretrained=pretrained, use_cbam=False, dropout=dropout
        )
    if key == "efficientnet_b0_cbam":
        return EfficientNetClassifier(
            num_classes=num_classes, pretrained=pretrained, use_cbam=True, dropout=dropout
        )
    if key == "multitask_unet":
        return WheatMultiTaskModel(
            num_classes=num_classes, pretrained=pretrained, use_cbam=True, dropout=dropout
        )
    raise ValueError(
        f"Unknown architecture {arch_name!r}. Valid choices: {list(MODEL_REGISTRY)}"
    )


def summarize_model_parameters(model: nn.Module) -> dict[str, int]:
    """Count total, trainable, and frozen parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "frozen_params": int(total - trainable),
    }


def inspect_model_architecture(
    model: nn.Module, input_shape: tuple[int, int, int, int] = (1, 3, 256, 256)
) -> dict[str, Any]:
    """Run a hook-instrumented forward pass to inspect real layer shapes and param counts."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device

    layers_info: list[dict[str, Any]] = []
    hooks = []

    def _register_hook(name: str, module: nn.Module) -> None:
        # Capture meaningful semantic modules (leaf layers + CBAM + encoder/decoder stages)
        is_interesting = (
            len(list(module.children())) == 0
            or module.__class__.__name__ in {"CBAM", "UNetDecoderStage", "EfficientNetClassificationHead"}
        )
        if not name or not is_interesting:
            return

        def hook(_mod: nn.Module, inp: tuple[Any, ...], out: Any) -> None:
            in_shapes = [
                list(t.shape) for t in inp if isinstance(t, torch.Tensor)
            ]
            if isinstance(out, torch.Tensor):
                out_shapes = [list(out.shape)]
            elif isinstance(out, dict):
                out_shapes = [
                    list(v.shape) for v in out.values() if isinstance(v, torch.Tensor)
                ]
            elif isinstance(out, (list, tuple)):
                out_shapes = [
                    list(v.shape) for v in out if isinstance(v, torch.Tensor)
                ]
            else:
                out_shapes = []

            total_p = sum(p.numel() for p in _mod.parameters())
            train_p = sum(p.numel() for p in _mod.parameters() if p.requires_grad)
            layers_info.append(
                {
                    "layer_name": name,
                    "layer_type": _mod.__class__.__name__,
                    "input_shapes": in_shapes,
                    "output_shapes": out_shapes,
                    "total_params": int(total_p),
                    "trainable_params": int(train_p),
                    "trainable": train_p > 0 if total_p > 0 else None,
                }
            )

        hooks.append(module.register_forward_hook(hook))

    for name, mod in model.named_modules():
        _register_hook(name, mod)

    x = torch.zeros(input_shape, dtype=torch.float32, device=device)
    with torch.no_grad():
        output = model(x, return_features=True)

    for h in hooks:
        h.remove()
    if was_training:
        model.train()

    feature_shapes = {
        k: list(v.shape)
        for k, v in output.get("features", {}).items()
        if isinstance(v, torch.Tensor)
    }

    skip_connections = (
        [
            {"from": "encoder.stage_c4 (112ch, 16×16)", "to": "decoder.dec_stage1"},
            {"from": "encoder.stage_c3 (40ch, 32×32)", "to": "decoder.dec_stage2"},
            {"from": "encoder.stage_c2 (24ch, 64×64)", "to": "decoder.dec_stage3"},
            {"from": "encoder.stage_c1 (16ch, 128×128)", "to": "decoder.dec_stage4"},
        ]
        if getattr(model, "supports_segmentation", False)
        else []
    )

    return {
        "input_shape": list(input_shape),
        "supports_segmentation": bool(getattr(model, "supports_segmentation", False)),
        "parameter_summary": summarize_model_parameters(model),
        "classification_output_shape": list(output["logits"].shape),
        "segmentation_output_shape": (
            list(output["seg_logits"].shape)
            if output.get("seg_logits") is not None
            else None
        ),
        "feature_map_shapes": feature_shapes,
        "skip_connections": skip_connections,
        "layers": layers_info,
    }
