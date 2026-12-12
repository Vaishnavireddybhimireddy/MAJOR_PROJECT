"""Training-only leaf-preserving Albumentations augmentation pipeline and variants."""

from __future__ import annotations

from typing import Any

import albumentations as A
import cv2
import numpy as np

from src.config import IMAGE_SIZE, PAD_COLOR_RGB


def build_train_augmentation(
    image_size: int = IMAGE_SIZE,
    pad_color: tuple[int, int, int] = PAD_COLOR_RGB,
    rotation_limit: float = 20.0,
    brightness_limit: float = 0.12,
    contrast_limit: float = 0.12,
    sat_shift_limit: int = 15,
    crop_scale_min: float = 0.85,
) -> A.Compose:
    """Construct training-only augmentations that preserve wheat lesion color & shape.

    Hue shifts are disabled (hue_shift_limit=0) so chlorosis/rust tones are not
    distorted into misleading disease appearances.
    """
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Rotate(
                limit=rotation_limit,
                interpolation=cv2.INTER_LINEAR,
                border_mode=cv2.BORDER_CONSTANT,
                fill=pad_color,
                fill_mask=0,
                p=0.5,
            ),
            A.RandomResizedCrop(
                size=(image_size, image_size),
                scale=(crop_scale_min, 1.0),
                ratio=(0.9, 1.1),
                p=0.35,
            ),
            A.RandomBrightnessContrast(
                brightness_limit=brightness_limit,
                contrast_limit=contrast_limit,
                p=0.5,
            ),
            A.HueSaturationValue(
                hue_shift_limit=0,
                sat_shift_limit=sat_shift_limit,
                val_shift_limit=10,
                p=0.35,
            ),
        ]
    )


def apply_training_augmentation(
    canvas_rgb: np.ndarray,
    transform: A.Compose,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Apply Albumentations transform consistently to RGB canvas and optional mask."""
    if mask is not None:
        result = transform(image=canvas_rgb, mask=mask)
        return result["image"], result["mask"]
    result = transform(image=canvas_rgb)
    return result["image"], None


def generate_augmentation_lab_variants(
    canvas_rgb: np.ndarray,
    image_size: int = IMAGE_SIZE,
    pad_color: tuple[int, int, int] = PAD_COLOR_RGB,
    rotation_angle: float = 18.0,
    brightness_delta: float = 0.15,
    contrast_delta: float = 0.15,
    saturation_delta: int = 15,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Generate deterministic augmentation previews for the interactive Augmentation Lab."""
    variants: list[tuple[str, str, dict[str, Any], A.Compose | None]] = [
        (
            "original",
            "Original Preprocessed Canvas (No Random Augmentation)",
            {"deterministic": True, "size": [image_size, image_size]},
            None,
        ),
        (
            "horizontal_flip",
            "Horizontal Flip",
            {"p": 1.0},
            A.Compose([A.HorizontalFlip(p=1.0)]),
        ),
        (
            "vertical_flip",
            "Vertical Flip",
            {"p": 1.0},
            A.Compose([A.VerticalFlip(p=1.0)]),
        ),
        (
            "rotation",
            "Small-Angle Rotation",
            {"angle_deg": rotation_angle, "pad_color_rgb": list(pad_color)},
            A.Compose(
                [
                    A.Rotate(
                        limit=(rotation_angle, rotation_angle),
                        border_mode=cv2.BORDER_CONSTANT,
                        fill=pad_color,
                        p=1.0,
                    )
                ]
            ),
        ),
        (
            "brightness",
            "Brightness Adjustment",
            {"brightness_limit": [brightness_delta, brightness_delta]},
            A.Compose(
                [
                    A.RandomBrightnessContrast(
                        brightness_limit=(brightness_delta, brightness_delta),
                        contrast_limit=0.0,
                        p=1.0,
                    )
                ]
            ),
        ),
        (
            "contrast",
            "Contrast Adjustment",
            {"contrast_limit": [contrast_delta, contrast_delta]},
            A.Compose(
                [
                    A.RandomBrightnessContrast(
                        brightness_limit=0.0,
                        contrast_limit=(contrast_delta, contrast_delta),
                        p=1.0,
                    )
                ]
            ),
        ),
        (
            "saturation",
            "Mild Saturation Adjustment (Hue Preserved)",
            {"hue_shift_limit": 0, "sat_shift_limit": [saturation_delta, saturation_delta]},
            A.Compose(
                [
                    A.HueSaturationValue(
                        hue_shift_limit=0,
                        sat_shift_limit=(saturation_delta, saturation_delta),
                        val_shift_limit=0,
                        p=1.0,
                    )
                ]
            ),
        ),
        (
            "combined",
            "Combined Training Pipeline Output",
            {
                "seed": seed,
                "rotation_limit": abs(rotation_angle),
                "brightness_limit": abs(brightness_delta),
                "contrast_limit": abs(contrast_delta),
                "sat_shift_limit": abs(saturation_delta),
            },
            build_train_augmentation(
                image_size=image_size,
                pad_color=pad_color,
                rotation_limit=abs(rotation_angle),
                brightness_limit=abs(brightness_delta),
                contrast_limit=abs(contrast_delta),
                sat_shift_limit=abs(saturation_delta),
            ),
        ),
    ]

    outputs: list[dict[str, Any]] = []
    for key, label, params, pipeline in variants:
        if pipeline is None:
            img_out = canvas_rgb.copy()
        else:
            pipeline.set_random_seed(seed)
            img_out = pipeline(image=canvas_rgb)["image"]
        outputs.append(
            {
                "variant_key": key,
                "label": label,
                "parameters": params,
                "image_rgb": img_out,
            }
        )
    return outputs
