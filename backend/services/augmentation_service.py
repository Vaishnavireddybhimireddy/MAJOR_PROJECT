"""Managed backend preview generation for the Augmentation Lab."""

from __future__ import annotations

import uuid
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.config import REPORTS_DIR
from src.data.augmentation import generate_augmentation_lab_variants
from src.data.preprocessing import preprocess_pil_to_canvas


class AugmentationService:
    """Runs leaf-preserving augmentation variants on the backend and saves PNGs."""

    def __init__(
        self, viz_root: Path = REPORTS_DIR / "viz_cache" / "augmentation"
    ) -> None:
        self.viz_root = Path(viz_root)
        self.viz_root.mkdir(parents=True, exist_ok=True)

    def generate_previews(
        self,
        image_path: Path,
        image_id: str,
        split: str | None,
        rotation_angle: float = 18.0,
        brightness_delta: float = 0.15,
        contrast_delta: float = 0.15,
        saturation_delta: int = 15,
        seed: int = 42,
    ) -> dict[str, Any]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with Image.open(image_path) as img:
                canvas = preprocess_pil_to_canvas(img)

        canvas_rgb = np.asarray(canvas, dtype=np.uint8)
        variants = generate_augmentation_lab_variants(
            canvas_rgb=canvas_rgb,
            rotation_angle=rotation_angle,
            brightness_delta=brightness_delta,
            contrast_delta=contrast_delta,
            saturation_delta=saturation_delta,
            seed=seed,
        )

        run_id = uuid.uuid4().hex[:12]
        out_dir = self.viz_root / run_id
        out_dir.mkdir(parents=True, exist_ok=True)

        variant_dtos: list[dict[str, Any]] = []
        for var in variants:
            fname = f"{var['variant_key']}.png"
            Image.fromarray(var["image_rgb"], mode="RGB").save(
                out_dir / fname, format="PNG"
            )
            variant_dtos.append(
                {
                    "variant_key": var["variant_key"],
                    "label": var["label"],
                    "parameters": var["parameters"],
                    "image_url": f"/api/augmentation/artifacts/{run_id}/{fname}",
                }
            )

        return {
            "run_id": run_id,
            "image_id": image_id,
            "assigned_split": split,
            "training_only_policy": (
                "Random augmentations are applied ONLY to training samples during model training. "
                "Validation and test images always use deterministic preprocessing."
            ),
            "variants": variant_dtos,
        }

    def resolve_artifact_path(self, run_id: str, filename: str) -> Path:
        if not run_id.isalnum() or "/" in filename or "\\" in filename or ".." in filename:
            raise ValueError("Invalid artifact identifier")
        candidate = (self.viz_root / run_id / filename).resolve()
        if not candidate.is_relative_to(self.viz_root.resolve()) or not candidate.is_file():
            raise FileNotFoundError("Augmentation artifact not found")
        return candidate
