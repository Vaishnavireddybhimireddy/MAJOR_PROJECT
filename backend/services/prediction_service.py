"""Uploaded image prediction, Grad-CAM explainability, and supervision-gated segmentation."""

from __future__ import annotations

import io
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from src.config import REPORTS_DIR, resolve_device
from src.data.preprocessing import canvas_to_normalized_tensor, preprocess_pil_to_canvas
from src.data.segmentation_research import compute_mask_metrics, render_mask_overlay
from src.evaluation.evaluate import check_checkpoint_segmentation_supervision
from src.evaluation.gradcam import compute_gradcam, render_gradcam_visuals
from src.models.multitask_model import build_model
from src.training.checkpoint import load_checkpoint

MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB limit


class PredictionService:
    """Runs validated image upload -> 256x256 preprocessing -> inference & Grad-CAM."""

    def __init__(self, reports_dir: Path = REPORTS_DIR) -> None:
        self.viz_root = Path(reports_dir) / "viz_cache" / "predictions"
        self.viz_root.mkdir(parents=True, exist_ok=True)

    def predict_upload(
        self,
        image_bytes: bytes,
        filename: str,
        checkpoint_path: Path,
        device_preference: str = "auto",
    ) -> dict[str, Any]:
        if not image_bytes:
            raise ValueError("Uploaded file is empty.")
        if len(image_bytes) > MAX_UPLOAD_BYTES:
            raise ValueError("Uploaded file exceeds 15 MB size limit.")

        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                img.verify()
            with Image.open(io.BytesIO(image_bytes)) as img:
                img.load()
                orig_w, orig_h = img.size
                orig_mode = img.mode
                orig_copy = img.convert("RGB")
                canvas = preprocess_pil_to_canvas(img)
        except Exception as exc:
            raise ValueError(f"Invalid or corrupted image upload: {exc}") from exc

        device = resolve_device(device_preference)
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        cfg = payload.get("config") or {}
        arch_key = str(cfg.get("arch_key", "multitask_unet"))
        seg_supervised = check_checkpoint_segmentation_supervision(payload)

        model = build_model(arch_key, pretrained=False).to(device)
        load_checkpoint(checkpoint_path, model=model, map_location=device)
        model.eval()

        tensor_chw = canvas_to_normalized_tensor(canvas).to(device)
        cam_res = compute_gradcam(model, tensor_chw)

        canvas_rgb = np.asarray(canvas, dtype=np.uint8)
        hm_rgb, hm_overlay = render_gradcam_visuals(canvas_rgb, cam_res["heatmap"])

        pred_id = uuid.uuid4().hex[:12]
        out_dir = self.viz_root / pred_id
        out_dir.mkdir(parents=True, exist_ok=True)

        orig_copy.save(out_dir / "original.png", format="PNG")
        canvas.save(out_dir / "preprocessed.png", format="PNG")
        Image.fromarray(hm_rgb, mode="RGB").save(
            out_dir / "gradcam_heatmap.png", format="PNG"
        )
        Image.fromarray(hm_overlay, mode="RGB").save(
            out_dir / "gradcam_overlay.png", format="PNG"
        )

        seg_mask_url: str | None = None
        seg_overlay_url: str | None = None
        seg_metrics: dict[str, Any] | None = None
        seg_notice: str | None = None

        if seg_supervised and cam_res.get("seg_logits") is not None:
            probs_seg = torch.sigmoid(cam_res["seg_logits"][0, 0]).numpy()
            mask_u8 = (probs_seg >= 0.5).astype(np.uint8) * 255
            ov_rgb = render_mask_overlay(canvas_rgb, mask_u8)
            Image.fromarray(mask_u8, mode="L").save(
                out_dir / "segmentation_mask.png", format="PNG"
            )
            Image.fromarray(ov_rgb, mode="RGB").save(
                out_dir / "segmentation_overlay.png", format="PNG"
            )
            seg_mask_url = f"/api/predict/artifacts/{pred_id}/segmentation_mask.png"
            seg_overlay_url = f"/api/predict/artifacts/{pred_id}/segmentation_overlay.png"
            seg_metrics = compute_mask_metrics(mask_u8)
        else:
            seg_notice = (
                "Segmentation mask output is withheld because this checkpoint was NOT trained "
                "with manually verified pixel-level segmentation supervision."
            )

        top_conf = cam_res["confidence"]
        uncertainty_note = (
            "Low confidence prediction — inspect Grad-CAM focus and verify manually."
            if top_conf < 0.5
            else "Smoke-test or weakly trained checkpoints are for pipeline verification only, not clinical diagnosis."
        )

        return {
            "pred_id": pred_id,
            "filename": filename,
            "original_size": [orig_w, orig_h],
            "original_mode": orig_mode,
            "arch_key": arch_key,
            "checkpoint_path": str(checkpoint_path.name),
            "predicted_class": cam_res["predicted_class"],
            "predicted_display": cam_res["predicted_display"],
            "confidence": top_conf,
            "class_probabilities": cam_res["class_probabilities"],
            "segmentation_supervised": seg_supervised,
            "segmentation_mask_url": seg_mask_url,
            "segmentation_overlay_url": seg_overlay_url,
            "segmentation_metrics": seg_metrics,
            "segmentation_notice": seg_notice,
            "uncertainty_notice": uncertainty_note,
            "artifacts": {
                "original_url": f"/api/predict/artifacts/{pred_id}/original.png",
                "preprocessed_url": f"/api/predict/artifacts/{pred_id}/preprocessed.png",
                "gradcam_heatmap_url": f"/api/predict/artifacts/{pred_id}/gradcam_heatmap.png",
                "gradcam_overlay_url": f"/api/predict/artifacts/{pred_id}/gradcam_overlay.png",
            },
        }

    def resolve_artifact_path(self, pred_id: str, filename: str) -> Path:
        if not pred_id.isalnum() or "/" in filename or "\\" in filename or ".." in filename:
            raise ValueError("Invalid prediction artifact identifier")
        candidate = (self.viz_root / pred_id / filename).resolve()
        if not candidate.is_relative_to(self.viz_root.resolve()) or not candidate.is_file():
            raise FileNotFoundError("Prediction artifact not found")
        return candidate
