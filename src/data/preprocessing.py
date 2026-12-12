"""Reusable 14-stage image preprocessing pipeline with stage-by-stage inspection trace."""

from __future__ import annotations

import argparse
import json
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

from src.config import (
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MANIFESTS_DIR,
    PAD_COLOR_RGB,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
)

# Avoid unused import confusion; keep EXIF tag explicit.
_EXIF_ORIENTATION_TAG = 274


@dataclass
class StageArtifact:
    """Captured metadata and actual output object for a single preprocessing stage."""

    stage_number: int
    stage_key: str
    stage_name: str
    kind: str  # "image" or "tensor"
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=dict)
    duration_ms: float = 0.0
    image: Image.Image | None = None
    padding_mask: np.ndarray | None = None
    array_or_tensor: np.ndarray | torch.Tensor | None = None


@dataclass
class PreprocessingTrace:
    """Complete 14-stage trace and final (3, H, W) float32 tensor."""

    source_path: str
    final_tensor: torch.Tensor
    stages: list[StageArtifact]


def compute_array_or_tensor_stats(
    data: np.ndarray | torch.Tensor,
) -> dict[str, Any]:
    """Compute exact summary statistics for NumPy arrays or PyTorch tensors."""
    if isinstance(data, torch.Tensor):
        t = data.detach()
        arr_f = t.to(dtype=torch.float32)
        shape = list(t.shape)
        dtype_str = str(t.dtype)
        device_str = str(t.device)
        numel = int(t.numel())
        mem_bytes = int(t.element_size() * numel)
        stats: dict[str, Any] = {
            "shape": shape,
            "dtype": dtype_str,
            "device": device_str,
            "numel": numel,
            "memory_bytes": mem_bytes,
            "min": round(float(arr_f.min().item()), 6),
            "max": round(float(arr_f.max().item()), 6),
            "mean": round(float(arr_f.mean().item()), 6),
            "std": round(float(arr_f.std(unbiased=False).item()), 6),
        }
        if t.ndim == 3 and t.shape[0] in (1, 3):
            stats["channel_stats"] = _channel_stats_chw(arr_f)
        elif t.ndim == 3 and t.shape[2] in (1, 3):
            stats["channel_stats"] = _channel_stats_chw(arr_f.permute(2, 0, 1))
        return stats

    arr = np.asarray(data)
    arr_f_np = arr.astype(np.float32, copy=False)
    stats = {
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "device": "cpu (numpy)",
        "numel": int(arr.size),
        "memory_bytes": int(arr.nbytes),
        "min": round(float(np.min(arr_f_np)), 6),
        "max": round(float(np.max(arr_f_np)), 6),
        "mean": round(float(np.mean(arr_f_np)), 6),
        "std": round(float(np.std(arr_f_np)), 6),
    }
    if arr.ndim == 3 and arr.shape[2] in (1, 3):
        ch_stats = []
        for c in range(arr.shape[2]):
            ch = arr_f_np[:, :, c]
            ch_stats.append(
                {
                    "channel": c,
                    "min": round(float(np.min(ch)), 6),
                    "max": round(float(np.max(ch)), 6),
                    "mean": round(float(np.mean(ch)), 6),
                    "std": round(float(np.std(ch)), 6),
                }
            )
        stats["channel_stats"] = ch_stats
    return stats


def _channel_stats_chw(tensor_chw: torch.Tensor) -> list[dict[str, Any]]:
    """Compute per-channel min/max/mean/std for a (C, H, W) tensor."""
    out: list[dict[str, Any]] = []
    for c in range(tensor_chw.shape[0]):
        ch = tensor_chw[c]
        out.append(
            {
                "channel": c,
                "min": round(float(ch.min().item()), 6),
                "max": round(float(ch.max().item()), 6),
                "mean": round(float(ch.mean().item()), 6),
                "std": round(float(ch.std(unbiased=False).item()), 6),
            }
        )
    return out


def compute_resize_and_padding(
    width: int, height: int, target_size: int = IMAGE_SIZE
) -> dict[str, Any]:
    """Calculate aspect-preserving dimensions and centered padding offsets."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: ({width}, {height})")
    aspect_ratio = width / height
    scale = target_size / max(width, height)
    new_w = max(1, min(target_size, round(width * scale)))
    new_h = max(1, min(target_size, round(height * scale)))

    pad_left = (target_size - new_w) // 2
    pad_top = (target_size - new_h) // 2
    pad_right = target_size - new_w - pad_left
    pad_bottom = target_size - new_h - pad_top

    total_pixels = target_size * target_size
    image_pixels = new_w * new_h
    padding_pixels = total_pixels - image_pixels
    padding_pct = (padding_pixels / total_pixels) * 100.0

    return {
        "orig_width": int(width),
        "orig_height": int(height),
        "aspect_ratio": round(aspect_ratio, 4),
        "scale_factor": round(scale, 6),
        "resized_width": int(new_w),
        "resized_height": int(new_h),
        "pad_left": int(pad_left),
        "pad_top": int(pad_top),
        "pad_right": int(pad_right),
        "pad_bottom": int(pad_bottom),
        "padding_pixels": int(padding_pixels),
        "padding_percentage": round(padding_pct, 2),
    }


def _image_stats(img: Image.Image) -> dict[str, Any]:
    return {
        "width": int(img.width),
        "height": int(img.height),
        "mode": str(img.mode),
        "format": str(img.format or "RGB"),
    }


def preprocess_pil_to_canvas(
    img: Image.Image,
    target_size: int = IMAGE_SIZE,
    pad_color: tuple[int, int, int] = PAD_COLOR_RGB,
) -> Image.Image:
    """Apply EXIF correction, RGB conversion, LANCZOS resize, and ImageNet-mean padding."""
    transposed = ImageOps.exif_transpose(img)
    rgb = transposed.convert("RGB")
    geom = compute_resize_and_padding(rgb.width, rgb.height, target_size=target_size)
    resized = rgb.resize(
        (geom["resized_width"], geom["resized_height"]),
        Image.Resampling.LANCZOS,
    )
    canvas = Image.new("RGB", (target_size, target_size), pad_color)
    canvas.paste(resized, (geom["pad_left"], geom["pad_top"]))
    return canvas


def canvas_to_normalized_tensor(
    canvas: Image.Image,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> torch.Tensor:
    """Convert an RGB canvas PIL image into a normalized (3, H, W) float32 tensor."""
    arr_u8 = np.asarray(canvas, dtype=np.uint8)
    arr_f32 = arr_u8.astype(np.float32) / 255.0
    tensor_hwc = torch.from_numpy(arr_f32)
    tensor_chw = tensor_hwc.permute(2, 0, 1).contiguous()
    mean_t = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    return (tensor_chw - mean_t) / std_t


def preprocess_image_to_tensor(
    image_path: Path | str,
    target_size: int = IMAGE_SIZE,
    pad_color: tuple[int, int, int] = PAD_COLOR_RGB,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> torch.Tensor:
    """Fast reusable entrypoint returning normalized (3, 256, 256) float32 tensor."""
    path = Path(image_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with Image.open(path) as img:
            canvas = preprocess_pil_to_canvas(
                img, target_size=target_size, pad_color=pad_color
            )
    return canvas_to_normalized_tensor(canvas, mean=mean, std=std)


def preprocess_image_with_stages(
    image_path: Path | str,
    target_size: int = IMAGE_SIZE,
    pad_color: tuple[int, int, int] = PAD_COLOR_RGB,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> PreprocessingTrace:
    """Execute all 14 preprocessing stages and capture actual outputs at every stage."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    stages: list[StageArtifact] = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        # 1. Original image loading
        t0 = time.perf_counter()
        with Image.open(path) as opened:
            opened.load()
            orig_format = opened.format or path.suffix.lstrip(".").upper()
            orig_exif = opened.getexif()
            orig_orientation = int(orig_exif.get(_EXIF_ORIENTATION_TAG, 1)) if orig_exif else 1
            orig_img = opened.copy()
            orig_img.format = orig_format
        stages.append(
            StageArtifact(
                stage_number=1,
                stage_key="original_loading",
                stage_name="Original Image Loading",
                kind="image",
                description="Load raw image file with Pillow without modifying source file.",
                parameters={"path": path.name},
                stats=_image_stats(orig_img),
                duration_ms=round((time.perf_counter() - t0) * 1000, 3),
                image=orig_img,
            )
        )

        # 2. Image verification
        t0 = time.perf_counter()
        with Image.open(path) as verify_img:
            verify_img.verify()
        verified_img = orig_img.copy()
        verified_img.format = orig_format
        stages.append(
            StageArtifact(
                stage_number=2,
                stage_key="image_verification",
                stage_name="Image Verification",
                kind="image",
                description="Verify header integrity and pixel stream decodability via Pillow.",
                parameters={"verified": True},
                stats=_image_stats(verified_img),
                duration_ms=round((time.perf_counter() - t0) * 1000, 3),
                image=verified_img,
            )
        )

        # 3. EXIF orientation correction
        t0 = time.perf_counter()
        with Image.open(path) as raw_for_exif:
            exif_img = ImageOps.exif_transpose(raw_for_exif).copy()
        stages.append(
            StageArtifact(
                stage_number=3,
                stage_key="exif_orientation_correction",
                stage_name="EXIF Orientation Correction",
                kind="image",
                description="Apply ImageOps.exif_transpose so rotated camera photos are upright.",
                parameters={
                    "exif_orientation_tag": orig_orientation,
                    "rotation_applied": orig_orientation not in (0, 1),
                },
                stats=_image_stats(exif_img),
                duration_ms=round((time.perf_counter() - t0) * 1000, 3),
                image=exif_img,
            )
        )

    # 4. RGB conversion
    t0 = time.perf_counter()
    rgb_img = exif_img.convert("RGB")
    stages.append(
        StageArtifact(
            stage_number=4,
            stage_key="rgb_conversion",
            stage_name="RGB Conversion",
            kind="image",
            description="Convert image color mode (e.g. RGBA, P, CMYK) into 3-channel RGB.",
            parameters={"source_mode": exif_img.mode, "target_mode": "RGB"},
            stats=_image_stats(rgb_img),
            duration_ms=round((time.perf_counter() - t0) * 1000, 3),
            image=rgb_img,
        )
    )

    # 5. Aspect ratio calculation
    t0 = time.perf_counter()
    geom = compute_resize_and_padding(
        rgb_img.width, rgb_img.height, target_size=target_size
    )
    stages.append(
        StageArtifact(
            stage_number=5,
            stage_key="aspect_ratio_calculation",
            stage_name="Aspect Ratio Calculation",
            kind="image",
            description="Compute uniform scaling factor preserving original aspect ratio.",
            parameters={
                "target_size": target_size,
                "aspect_ratio": geom["aspect_ratio"],
                "scale_factor": geom["scale_factor"],
                "resized_width": geom["resized_width"],
                "resized_height": geom["resized_height"],
            },
            stats=_image_stats(rgb_img),
            duration_ms=round((time.perf_counter() - t0) * 1000, 3),
            image=rgb_img,
        )
    )

    # 6. Resizing (LANCZOS)
    t0 = time.perf_counter()
    resized_img = rgb_img.resize(
        (geom["resized_width"], geom["resized_height"]),
        Image.Resampling.LANCZOS,
    )
    stages.append(
        StageArtifact(
            stage_number=6,
            stage_key="resizing",
            stage_name="Aspect-Preserving LANCZOS Resize",
            kind="image",
            description="Resize image with LANCZOS interpolation to fit inside 256x256 bounds.",
            parameters={
                "interpolation": "LANCZOS",
                "target_dimensions": [geom["resized_width"], geom["resized_height"]],
            },
            stats=_image_stats(resized_img),
            duration_ms=round((time.perf_counter() - t0) * 1000, 3),
            image=resized_img,
        )
    )

    # 7. Padding calculation
    t0 = time.perf_counter()
    stages.append(
        StageArtifact(
            stage_number=7,
            stage_key="padding_calculation",
            stage_name="Padding Calculation",
            kind="image",
            description="Calculate centered letterbox padding offsets and padding percentage.",
            parameters={
                "pad_left": geom["pad_left"],
                "pad_top": geom["pad_top"],
                "pad_right": geom["pad_right"],
                "pad_bottom": geom["pad_bottom"],
                "padding_pixels": geom["padding_pixels"],
                "padding_percentage": geom["padding_percentage"],
            },
            stats=_image_stats(resized_img),
            duration_ms=round((time.perf_counter() - t0) * 1000, 3),
            image=resized_img,
        )
    )

    # 8. Canvas creation (ImageNet mean RGB padding)
    t0 = time.perf_counter()
    canvas_only = Image.new("RGB", (target_size, target_size), pad_color)
    stages.append(
        StageArtifact(
            stage_number=8,
            stage_key="canvas_creation",
            stage_name="Square Canvas Creation",
            kind="image",
            description="Create 256x256 square canvas filled with ImageNet mean RGB padding.",
            parameters={
                "canvas_size": [target_size, target_size],
                "pad_color_rgb": list(pad_color),
            },
            stats=_image_stats(canvas_only),
            duration_ms=round((time.perf_counter() - t0) * 1000, 3),
            image=canvas_only,
        )
    )

    # 9. Image placement onto canvas
    t0 = time.perf_counter()
    placed_canvas = canvas_only.copy()
    placed_canvas.paste(resized_img, (geom["pad_left"], geom["pad_top"]))
    pad_mask = np.ones((target_size, target_size), dtype=np.uint8)
    pad_mask[
        geom["pad_top"] : geom["pad_top"] + geom["resized_height"],
        geom["pad_left"] : geom["pad_left"] + geom["resized_width"],
    ] = 0
    stages.append(
        StageArtifact(
            stage_number=9,
            stage_key="image_placement",
            stage_name="Image Placement on Canvas",
            kind="image",
            description="Center-paste resized image onto ImageNet-mean padded canvas.",
            parameters={
                "paste_offset": [geom["pad_left"], geom["pad_top"]],
                "padding_percentage": geom["padding_percentage"],
            },
            stats=_image_stats(placed_canvas),
            duration_ms=round((time.perf_counter() - t0) * 1000, 3),
            image=placed_canvas,
            padding_mask=pad_mask,
        )
    )

    # 10. NumPy conversion (uint8, HWC)
    t0 = time.perf_counter()
    arr_u8 = np.asarray(placed_canvas, dtype=np.uint8)
    stages.append(
        StageArtifact(
            stage_number=10,
            stage_key="numpy_conversion",
            stage_name="NumPy Array Conversion",
            kind="tensor",
            description="Convert RGB canvas into uint8 NumPy array of shape (256, 256, 3).",
            parameters={"layout": "HWC"},
            stats=compute_array_or_tensor_stats(arr_u8),
            duration_ms=round((time.perf_counter() - t0) * 1000, 3),
            array_or_tensor=arr_u8,
        )
    )

    # 11. Scaling to [0, 1] (float32, HWC)
    t0 = time.perf_counter()
    arr_scaled = arr_u8.astype(np.float32) / 255.0
    stages.append(
        StageArtifact(
            stage_number=11,
            stage_key="scaling_to_unit_interval",
            stage_name="Scaling to [0, 1]",
            kind="tensor",
            description="Cast uint8 pixel values to float32 and divide by 255.0.",
            parameters={"divisor": 255.0},
            stats=compute_array_or_tensor_stats(arr_scaled),
            duration_ms=round((time.perf_counter() - t0) * 1000, 3),
            array_or_tensor=arr_scaled,
        )
    )

    # 12. Tensor conversion (float32, HWC)
    t0 = time.perf_counter()
    tensor_hwc = torch.from_numpy(arr_scaled)
    stages.append(
        StageArtifact(
            stage_number=12,
            stage_key="tensor_conversion",
            stage_name="PyTorch Tensor Conversion",
            kind="tensor",
            description="Convert scaled NumPy array into PyTorch float32 tensor (H, W, C).",
            parameters={"layout": "HWC"},
            stats=compute_array_or_tensor_stats(tensor_hwc),
            duration_ms=round((time.perf_counter() - t0) * 1000, 3),
            array_or_tensor=tensor_hwc,
        )
    )

    # 13. Dimension permutation to (C, H, W)
    t0 = time.perf_counter()
    tensor_chw = tensor_hwc.permute(2, 0, 1).contiguous()
    stages.append(
        StageArtifact(
            stage_number=13,
            stage_key="dimension_permutation",
            stage_name="Dimension Permutation (C, H, W)",
            kind="tensor",
            description="Permute axes from (256, 256, 3) to channel-first (3, 256, 256).",
            parameters={"permutation": [2, 0, 1], "layout": "CHW"},
            stats=compute_array_or_tensor_stats(tensor_chw),
            duration_ms=round((time.perf_counter() - t0) * 1000, 3),
            array_or_tensor=tensor_chw,
        )
    )

    # 14. ImageNet normalization
    t0 = time.perf_counter()
    mean_t = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    tensor_norm = (tensor_chw - mean_t) / std_t
    stages.append(
        StageArtifact(
            stage_number=14,
            stage_key="imagenet_normalization",
            stage_name="ImageNet Normalization",
            kind="tensor",
            description="Standardize each channel using ImageNet mean and standard deviation.",
            parameters={"mean": list(mean), "std": list(std)},
            stats=compute_array_or_tensor_stats(tensor_norm),
            duration_ms=round((time.perf_counter() - t0) * 1000, 3),
            array_or_tensor=tensor_norm,
        )
    )

    return PreprocessingTrace(
        source_path=str(path),
        final_tensor=tensor_norm,
        stages=stages,
    )


def get_cached_canvas_path(
    image_id: str,
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> Path:
    """Map dataset image_id (e.g. 'Brown Rust/img.jpg') to deterministic cached PNG path."""
    rel = Path(image_id)
    return processed_dir / rel.parent / f"{rel.stem}.png"


def _cache_one_row(args: tuple[str, str, int, tuple[int, int, int], bool]) -> tuple[int, int, int]:
    """Worker helper for building a single cached 256x256 PNG."""
    src_str, dst_str, target_size, pad_color, overwrite = args
    dst_path = Path(dst_str)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if dst_path.exists() and not overwrite:
        return 0, 1, dst_path.stat().st_size
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with Image.open(src_str) as img:
            canvas = preprocess_pil_to_canvas(
                img, target_size=target_size, pad_color=pad_color
            )
            canvas.save(dst_path, format="PNG")
    return 1, 0, dst_path.stat().st_size


def build_preprocessed_cache(
    manifest_path: Path,
    processed_dir: Path = PROCESSED_DATA_DIR,
    project_root: Path = PROJECT_ROOT,
    target_size: int = IMAGE_SIZE,
    pad_color: tuple[int, int, int] = PAD_COLOR_RGB,
    overwrite: bool = False,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Save 256x256 RGB letterbox PNG copies into data/processed without modifying raw images."""
    from concurrent.futures import ProcessPoolExecutor

    df = pd.read_csv(manifest_path)
    processed_dir.mkdir(parents=True, exist_ok=True)

    tasks = [
        (
            str(project_root / str(row["rel_path"])),
            str(get_cached_canvas_path(str(row["image_id"]), processed_dir=processed_dir)),
            target_size,
            pad_color,
            overwrite,
        )
        for row in df.to_dict(orient="records")
    ]

    written = 0
    skipped_existing = 0
    total_bytes = 0
    t0 = time.perf_counter()

    if max_workers <= 1 or len(tasks) < 32:
        for task in tasks:
            w, s, b = _cache_one_row(task)
            written += w
            skipped_existing += s
            total_bytes += b
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for w, s, b in pool.map(_cache_one_row, tasks, chunksize=32):
                written += w
                skipped_existing += s
                total_bytes += b

    return {
        "manifest": str(manifest_path),
        "processed_dir": str(processed_dir),
        "total_images": len(df),
        "written": written,
        "skipped_existing": skipped_existing,
        "total_cache_mb": round(total_bytes / (1024 * 1024), 2),
        "duration_seconds": round(time.perf_counter() - t0, 2),
    }


def benchmark_preprocessing_methods(
    train_manifest_path: Path = MANIFESTS_DIR / "train_manifest.csv",
    reports_dir: Path = REPORTS_DIR,
    project_root: Path = PROJECT_ROOT,
    sample_per_bucket: int = 5,
) -> dict[str, Any]:
    """Compare raw on-the-fly preprocessing vs cached 256x256 PNG + aspect distortion."""
    import tempfile

    df = pd.read_csv(train_manifest_path)
    high_res = df[df["width"] >= 2800].head(sample_per_bucket)
    exif_rot = df[df["exif_orientation"] == 6].head(sample_per_bucket)
    rgba_rows = df[df["color_mode"] == "RGBA"].head(sample_per_bucket)
    standard = df[(df["width"] <= 512) & (df["color_mode"] == "RGB")].head(sample_per_bucket)
    sample = pd.concat([high_res, exif_rot, rgba_rows, standard]).drop_duplicates(
        "image_id"
    )

    raw_ms: list[float] = []
    cached_ms: list[float] = []
    cache_sizes: list[int] = []
    aspect_distortions: list[float] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        for row in sample.to_dict(orient="records"):
            src_path = project_root / str(row["rel_path"])
            t0 = time.perf_counter()
            tensor_raw = preprocess_image_to_tensor(src_path)
            raw_ms.append((time.perf_counter() - t0) * 1000.0)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with Image.open(src_path) as img:
                    transposed = ImageOps.exif_transpose(img)
                    w, h = transposed.size
                    aspect_distortions.append(max(w / h, h / w))
                    canvas = preprocess_pil_to_canvas(img)

            cache_file = Path(tmpdir) / f"{Path(str(row['filename'])).stem}.png"
            canvas.save(cache_file, format="PNG")
            cache_sizes.append(cache_file.stat().st_size)

            t1 = time.perf_counter()
            with Image.open(cache_file) as cim:
                tensor_cached = canvas_to_normalized_tensor(cim)
            cached_ms.append((time.perf_counter() - t1) * 1000.0)

            if not torch.allclose(tensor_raw, tensor_cached, atol=1e-6):
                raise AssertionError(f"Cache mismatch detected on {row['image_id']}")

    mean_raw = sum(raw_ms) / len(raw_ms)
    mean_cached = sum(cached_ms) / len(cached_ms)
    mean_size_kb = (sum(cache_sizes) / len(cache_sizes)) / 1024.0
    est_full_mb = (mean_size_kb * 7873.0) / 1024.0

    report = {
        "sample_count": len(sample),
        "raw_mean_ms": round(mean_raw, 2),
        "raw_max_ms": round(max(raw_ms), 2),
        "cached_mean_ms": round(mean_cached, 2),
        "cached_max_ms": round(max(cached_ms), 2),
        "speedup_factor": round(mean_raw / mean_cached, 2) if mean_cached > 0 else None,
        "mean_cached_png_kb": round(mean_size_kb, 1),
        "estimated_full_cache_mb_7873_imgs": round(est_full_mb, 1),
        "max_aspect_distortion_if_squashed": round(max(aspect_distortions), 2),
        "output_shape": [3, IMAGE_SIZE, IMAGE_SIZE],
        "output_dtype": "torch.float32",
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    md_lines = [
        "# Preprocessing Comparison & Caching Analysis",
        "",
        "## Method Comparison",
        "",
        "| Aspect | Naive Direct Squash (256x256) | Aspect-Preserving LANCZOS + ImageNet-Mean Pad (Selected) |",
        "| --- | --- | --- |",
        "| EXIF Orientation | Ignored unless explicit | Corrected first via `ImageOps.exif_transpose` (fixes 808 rotated images) |",
        "| Color Modes | Must convert RGBA/P/CMYK | Explicitly converted to 3-channel `RGB` |",
        f"| Aspect Distortion | Up to {report['max_aspect_distortion_if_squashed']}x stretching on sampled images | **1.00x** (zero geometric distortion) |",
        "| Padding Fill | N/A | ImageNet mean RGB `(124, 116, 104)` minimizes border activation spikes after normalization |",
        "| Output Shape / Dtype | `(3, 256, 256)` `float32` | `(3, 256, 256)` `float32` |",
        "",
        "## On-the-Fly Raw Decode vs 256x256 Lossless PNG Cache Benchmark",
        "",
        f"- **Sampled Images (high-res DSLR + EXIF-rotated + RGBA + standard):** {report['sample_count']}",
        f"- **Raw On-the-Fly Mean Latency:** {report['raw_mean_ms']} ms (max {report['raw_max_ms']} ms)",
        f"- **Cached 256x256 PNG Mean Latency:** {report['cached_mean_ms']} ms (max {report['cached_max_ms']} ms)",
        f"- **Measured Speedup:** {report['speedup_factor']}x faster",
        f"- **Mean Cached PNG Size:** {report['mean_cached_png_kb']} KB (~{report['estimated_full_cache_mb_7873_imgs']} MB estimated for all 7,873 cleaned images, well within 263+ GB free disk space)",
        "- **Cache Equivalence Check:** Exact tensor match (`atol=1e-6`) verified across all sampled images.",
        "",
    ]
    (reports_dir / "preprocessing_comparison.md").write_text(
        "\n".join(md_lines), encoding="utf-8"
    )
    (reports_dir / "preprocessing_benchmark.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    """CLI entrypoint for preprocessing benchmark or cache build."""
    parser = argparse.ArgumentParser(description="Wheat image preprocessing utilities.")
    parser.add_argument("--benchmark", action="store_true", help="Benchmark raw vs cached preprocessing.")
    parser.add_argument("--build-cache", action="store_true", help="Build 256x256 PNG cache in data/processed/.")
    parser.add_argument("--manifest", type=Path, default=MANIFESTS_DIR / "split_manifest.csv")
    args = parser.parse_args()

    if args.benchmark:
        print(json.dumps(benchmark_preprocessing_methods(), indent=2))
    if args.build_cache:
        print(json.dumps(build_preprocessed_cache(args.manifest), indent=2))


if __name__ == "__main__":
    main()
