"""Grad-CAM explainability for EfficientNet-B0 classification & multi-task models."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import CLASS_DISPLAY_NAMES, CLASS_FOLDER_NAMES


def compute_gradcam(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class: int | None = None,
    target_layer: nn.Module | None = None,
) -> dict[str, Any]:
    """Compute Grad-CAM heatmap over the final encoder convolutional stage.

    Sets requires_grad_(True) on a detached clone of input_tensor so gradients
    always propagate through the target layer even when encoder weights are frozen.
    """
    was_training = model.training
    model.eval()

    layer = target_layer
    if layer is None:
        if hasattr(model, "encoder") and hasattr(model.encoder, "stage_c5"):
            layer = model.encoder.stage_c5
        else:
            raise ValueError("Could not locate target convolutional layer for Grad-CAM.")

    activations_box: list[torch.Tensor] = []
    gradients_box: list[torch.Tensor] = []

    def fwd_hook(_mod: nn.Module, _inp: tuple[Any, ...], out: torch.Tensor) -> None:
        activations_box.append(out)
        if out.requires_grad:
            out.register_hook(lambda g: gradients_box.append(g))

    handle = layer.register_forward_hook(fwd_hook)
    try:
        x = input_tensor.detach().clone()
        if x.ndim == 3:
            x = x.unsqueeze(0)
        x.requires_grad_(True)

        model.zero_grad(set_to_none=True)
        out = model(x)
        logits = out["logits"]
        probs = torch.softmax(logits, dim=1)
        pred_idx = int(torch.argmax(probs, dim=1).item())
        cls_idx = pred_idx if target_class is None else int(target_class)

        score = logits[0, cls_idx]
        score.backward()

        if not activations_box or not gradients_box:
            raise RuntimeError("Grad-CAM hooks failed to capture activations/gradients.")

        acts = activations_box[0].detach()       # (1, C, H', W')
        grads = gradients_box[0].detach()        # (1, C, H', W')
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * acts, dim=1, keepdim=True)
        cam = F.relu(cam)
        cam_up = F.interpolate(
            cam, size=(x.shape[-2], x.shape[-1]), mode="bilinear", align_corners=False
        )[0, 0]
        cam_np = cam_up.cpu().numpy().astype(np.float32)
        hi = float(np.max(cam_np))
        lo = float(np.min(cam_np))
        if hi - lo > 1e-8:
            cam_norm = (cam_np - lo) / (hi - lo)
        else:
            cam_norm = np.zeros_like(cam_np, dtype=np.float32)

        probs_list = probs[0].detach().cpu().tolist()
        class_probs = [
            {
                "class_idx": i,
                "class_folder": CLASS_FOLDER_NAMES[i],
                "class_display": CLASS_DISPLAY_NAMES[CLASS_FOLDER_NAMES[i]],
                "probability": round(float(probs_list[i]), 6),
            }
            for i in range(len(CLASS_FOLDER_NAMES))
        ]
        class_probs.sort(key=lambda item: item["probability"], reverse=True)

        seg_logits = out.get("seg_logits")
        return {
            "predicted_idx": pred_idx,
            "predicted_class": CLASS_FOLDER_NAMES[pred_idx],
            "predicted_display": CLASS_DISPLAY_NAMES[CLASS_FOLDER_NAMES[pred_idx]],
            "target_class_idx": cls_idx,
            "confidence": round(float(probs_list[pred_idx]), 6),
            "class_probabilities": class_probs,
            "heatmap": cam_norm,
            "seg_logits": seg_logits.detach().cpu() if seg_logits is not None else None,
        }
    finally:
        handle.remove()
        if was_training:
            model.train()


def render_gradcam_visuals(
    canvas_rgb: np.ndarray, heatmap_01: np.ndarray, alpha: float = 0.45
) -> tuple[np.ndarray, np.ndarray]:
    """Render RGB Grad-CAM heatmap and blended overlay onto 256x256 canvas."""
    hm_u8 = np.clip(heatmap_01 * 255.0, 0, 255).astype(np.uint8)
    hm_bgr = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
    hm_rgb = cv2.cvtColor(hm_bgr, cv2.COLOR_BGR2RGB)
    overlay = (1.0 - alpha) * canvas_rgb.astype(np.float32) + alpha * hm_rgb.astype(np.float32)
    return hm_rgb, np.clip(overlay, 0, 255).astype(np.uint8)
