"""Unit tests for the 14-stage image preprocessing pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, PAD_COLOR_RGB
from src.data.preprocessing import (
    build_preprocessed_cache,
    canvas_to_normalized_tensor,
    compute_resize_and_padding,
    get_cached_canvas_path,
    preprocess_image_to_tensor,
    preprocess_image_with_stages,
)


def test_compute_resize_and_padding_preserves_aspect_ratio() -> None:
    geom = compute_resize_and_padding(width=400, height=200, target_size=256)
    assert geom["resized_width"] == 256
    assert geom["resized_height"] == 128
    assert geom["pad_left"] == 0
    assert geom["pad_right"] == 0
    assert geom["pad_top"] == 64
    assert geom["pad_bottom"] == 64
    assert geom["padding_percentage"] == pytest.approx(50.0, abs=0.01)


def test_preprocess_with_stages_handles_rgba_and_exif(tmp_path: Path) -> None:
    # Wide RGBA image with EXIF orientation=6 (90 deg CW -> physically rotated on load)
    img_path = tmp_path / "rotated_rgba.png"
    arr = np.zeros((120, 240, 4), dtype=np.uint8)
    arr[:, :, 0] = 200
    arr[:, :, 1] = 100
    arr[:, :, 2] = 50
    arr[:, :, 3] = 255
    img = Image.fromarray(arr, mode="RGBA")
    exif = img.getexif()
    exif[274] = 6  # Rotate 90 CW -> after exif_transpose, becomes (120, 240) -> width=120, height=240
    img.save(img_path, exif=exif.tobytes())

    trace = preprocess_image_with_stages(img_path)
    assert len(trace.stages) == 14
    assert [s.stage_number for s in trace.stages] == list(range(1, 15))

    # Stage 3 EXIF orientation should swap 240x120 -> 120x240
    stage3 = trace.stages[2]
    assert stage3.parameters["exif_orientation_tag"] == 6
    assert stage3.parameters["rotation_applied"] is True
    assert stage3.stats["width"] == 120
    assert stage3.stats["height"] == 240

    # Stage 4 RGB conversion
    stage4 = trace.stages[3]
    assert stage4.stats["mode"] == "RGB"

    # Stage 9 Canvas placement & ImageNet mean padding border
    stage9 = trace.stages[8]
    canvas_arr = np.asarray(stage9.image)
    assert canvas_arr.shape == (IMAGE_SIZE, IMAGE_SIZE, 3)
    # Left border pixel (0, 0) must equal PAD_COLOR_RGB (124, 116, 104)
    assert tuple(int(v) for v in canvas_arr[0, 0]) == PAD_COLOR_RGB
    assert stage9.padding_mask is not None
    assert stage9.padding_mask.sum() == (256 * 256 - 128 * 256)

    # Final tensor shape & dtype
    t = trace.final_tensor
    assert isinstance(t, torch.Tensor)
    assert t.shape == (3, 256, 256)
    assert t.dtype == torch.float32

    # Fast path must match traced final tensor exactly
    fast_t = preprocess_image_to_tensor(img_path)
    assert torch.allclose(fast_t, t, atol=1e-6)

    # Verify padding border normalized value matches (pad/255 - mean) / std
    expected_pad_r = (PAD_COLOR_RGB[0] / 255.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0]
    assert float(t[0, 0, 0]) == pytest.approx(expected_pad_r, abs=1e-5)


def test_build_preprocessed_cache_matches_raw_tensor(tmp_path: Path) -> None:
    import pandas as pd

    raw_dir = tmp_path / "Datasets" / "Healthy"
    raw_dir.mkdir(parents=True, exist_ok=True)
    img_path = raw_dir / "sample.jpg"
    Image.new("RGB", (300, 150), color=(40, 160, 70)).save(img_path)

    manifest_path = tmp_path / "split.csv"
    pd.DataFrame(
        [{"image_id": "Healthy/sample.jpg", "rel_path": "Datasets/Healthy/sample.jpg"}]
    ).to_csv(manifest_path, index=False)

    processed_dir = tmp_path / "processed"
    stats = build_preprocessed_cache(
        manifest_path=manifest_path,
        processed_dir=processed_dir,
        project_root=tmp_path,
    )
    assert stats["written"] == 1

    cached_path = get_cached_canvas_path("Healthy/sample.jpg", processed_dir=processed_dir)
    assert cached_path.exists()

    with Image.open(cached_path) as cim:
        t_cached = canvas_to_normalized_tensor(cim)
    t_raw = preprocess_image_to_tensor(img_path)
    assert torch.allclose(t_cached, t_raw, atol=1e-6)
