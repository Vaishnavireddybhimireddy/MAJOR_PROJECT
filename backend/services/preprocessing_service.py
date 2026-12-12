"""Managed preprocessing trace caching, visualization export, and paginated tensor slicing."""

from __future__ import annotations

import threading
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from src.config import REPORTS_DIR
from src.data.preprocessing import PreprocessingTrace, preprocess_image_with_stages


def _build_padding_overlay(canvas: Image.Image, pad_mask: np.ndarray) -> Image.Image:
    """Highlight padding pixels in amber-teal tint so image vs padding regions are distinct."""
    base = np.asarray(canvas, dtype=np.float32)
    overlay = base.copy()
    mask_bool = pad_mask.astype(bool)
    tint = np.array([245.0, 158.0, 11.0], dtype=np.float32)  # Amber border highlight
    overlay[mask_bool] = 0.45 * base[mask_bool] + 0.55 * tint
    return Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8), mode="RGB")


def _tensor_channel_to_grayscale_png(
    tensor_3d: torch.Tensor | np.ndarray, channel: int, is_chw: bool
) -> Image.Image:
    """Render one channel of a 3D image tensor as a normalized grayscale heatmap image."""
    arr = tensor_3d.detach().cpu().numpy() if isinstance(tensor_3d, torch.Tensor) else np.asarray(tensor_3d)
    ch = arr[channel] if is_chw else arr[:, :, channel]
    ch_f = ch.astype(np.float32)
    lo, hi = float(np.min(ch_f)), float(np.max(ch_f))
    if hi - lo < 1e-8:
        norm = np.zeros_like(ch_f, dtype=np.uint8)
    else:
        norm = np.clip(((ch_f - lo) / (hi - lo)) * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(norm, mode="L")


def _compute_channel_histograms(
    tensor_chw: torch.Tensor, bins: int = 24
) -> list[dict[str, Any]]:
    """Compute per-channel histogram bins across R, G, B."""
    arr = tensor_chw.detach().cpu().numpy()
    r_hist, edges = np.histogram(arr[0].ravel(), bins=bins)
    g_hist, _ = np.histogram(arr[1].ravel(), bins=edges)
    b_hist, _ = np.histogram(arr[2].ravel(), bins=edges)
    out: list[dict[str, Any]] = []
    for idx in range(bins):
        out.append(
            {
                "bin_start": round(float(edges[idx]), 4),
                "bin_end": round(float(edges[idx + 1]), 4),
                "bin_label": f"{edges[idx]:.2f}",
                "r": int(r_hist[idx]),
                "g": int(g_hist[idx]),
                "b": int(b_hist[idx]),
            }
        )
    return out


class PreprocessingService:
    """Executes 14-stage preprocessing and serves managed artifacts & paginated tensor slices."""

    def __init__(
        self,
        viz_root: Path = REPORTS_DIR / "viz_cache" / "preprocessing",
        max_cached_traces: int = 12,
    ) -> None:
        self.viz_root = Path(viz_root)
        self.viz_root.mkdir(parents=True, exist_ok=True)
        self.max_cached_traces = max_cached_traces
        self._lock = threading.Lock()
        self._traces: OrderedDict[str, PreprocessingTrace] = OrderedDict()

    def run_trace(
        self,
        image_path: Path,
        image_id: str,
        class_folder: str,
        class_display: str,
        target_size: int = 256,
    ) -> dict[str, Any]:
        """Run full 14-stage trace, export managed PNGs, and return serialized summary."""
        trace = preprocess_image_with_stages(image_path, target_size=target_size)
        trace_id = uuid.uuid4().hex[:12]
        trace_dir = self.viz_root / trace_id
        trace_dir.mkdir(parents=True, exist_ok=True)

        stage_dtos: list[dict[str, Any]] = []
        for stage in trace.stages:
            image_url: str | None = None
            padding_overlay_url: str | None = None
            channel_urls: list[str] = []

            if stage.image is not None:
                fname = f"stage_{stage.stage_number:02d}.png"
                stage.image.save(trace_dir / fname, format="PNG")
                image_url = f"/api/preprocessing/artifacts/{trace_id}/{fname}"

            if stage.padding_mask is not None and stage.image is not None:
                pad_fname = f"stage_{stage.stage_number:02d}_padding_overlay.png"
                _build_padding_overlay(stage.image, stage.padding_mask).save(
                    trace_dir / pad_fname, format="PNG"
                )
                padding_overlay_url = (
                    f"/api/preprocessing/artifacts/{trace_id}/{pad_fname}"
                )

            if stage.array_or_tensor is not None:
                is_chw = stage.stage_number >= 13
                for ch in range(3):
                    ch_fname = f"stage_{stage.stage_number:02d}_ch{ch}.png"
                    _tensor_channel_to_grayscale_png(
                        stage.array_or_tensor, channel=ch, is_chw=is_chw
                    ).save(trace_dir / ch_fname, format="PNG")
                    channel_urls.append(
                        f"/api/preprocessing/artifacts/{trace_id}/{ch_fname}"
                    )

            stage_dtos.append(
                {
                    "stage_number": stage.stage_number,
                    "stage_key": stage.stage_key,
                    "stage_name": stage.stage_name,
                    "kind": stage.kind,
                    "description": stage.description,
                    "parameters": stage.parameters,
                    "stats": stage.stats,
                    "duration_ms": stage.duration_ms,
                    "image_url": image_url,
                    "padding_overlay_url": padding_overlay_url,
                    "channel_urls": channel_urls,
                }
            )

        # Stage 13 = before normalization (CHW [0,1]), Stage 14 = after normalization
        before_norm = trace.stages[12].array_or_tensor
        after_norm = trace.stages[13].array_or_tensor
        hist_before = (
            _compute_channel_histograms(before_norm)
            if isinstance(before_norm, torch.Tensor)
            else []
        )
        hist_after = (
            _compute_channel_histograms(after_norm)
            if isinstance(after_norm, torch.Tensor)
            else []
        )

        with self._lock:
            self._traces[trace_id] = trace
            self._traces.move_to_end(trace_id)
            while len(self._traces) > self.max_cached_traces:
                self._traces.popitem(last=False)

        return {
            "trace_id": trace_id,
            "image_id": image_id,
            "class_folder": class_folder,
            "class_display": class_display,
            "stages": stage_dtos,
            "histogram_before_norm": hist_before,
            "histogram_after_norm": hist_after,
        }

    def get_tensor_slice(
        self,
        trace_id: str,
        stage_number: int,
        channel: int = 0,
        row_start: int = 0,
        row_count: int = 16,
        col_start: int = 0,
        col_count: int = 16,
    ) -> dict[str, Any]:
        """Return exact paginated numerical values from a cached stage tensor or array."""
        with self._lock:
            trace = self._traces.get(trace_id)
        if trace is None:
            raise FileNotFoundError(
                f"Preprocessing trace {trace_id!r} expired or not found. Re-run trace."
            )
        matching = [s for s in trace.stages if s.stage_number == stage_number]
        if not matching or matching[0].array_or_tensor is None:
            raise ValueError(f"Stage {stage_number} does not contain tensor/array data.")

        stage = matching[0]
        raw = stage.array_or_tensor
        if isinstance(raw, torch.Tensor):
            arr = raw.detach().cpu().numpy()
            dtype_str = str(raw.dtype)
        else:
            arr = np.asarray(raw)
            dtype_str = str(arr.dtype)

        shape = list(arr.shape)
        is_chw = stage_number >= 13
        if is_chw:
            if not (0 <= channel < arr.shape[0]):
                raise ValueError(f"Channel {channel} out of range for shape {shape}")
            plane = arr[channel]
        else:
            if not (0 <= channel < arr.shape[2]):
                raise ValueError(f"Channel {channel} out of range for shape {shape}")
            plane = arr[:, :, channel]

        h, w = plane.shape
        r0 = max(0, min(row_start, h - 1))
        c0 = max(0, min(col_start, w - 1))
        r1 = min(h, r0 + max(1, min(row_count, 64)))
        c1 = min(w, c0 + max(1, min(col_count, 64)))

        sub = plane[r0:r1, c0:c1]
        values = [[round(float(v), 6) for v in row] for row in sub]

        return {
            "trace_id": trace_id,
            "stage_number": stage_number,
            "stage_key": stage.stage_key,
            "shape": shape,
            "dtype": dtype_str,
            "channel": channel,
            "row_start": r0,
            "row_count": len(values),
            "col_start": c0,
            "col_count": len(values[0]) if values else 0,
            "values": values,
        }

    def resolve_artifact_path(self, trace_id: str, filename: str) -> Path:
        """Resolve a managed visualization PNG safely inside viz_root."""
        if not trace_id.isalnum() or "/" in filename or "\\" in filename or ".." in filename:
            raise ValueError("Invalid artifact identifier")
        candidate = (self.viz_root / trace_id / filename).resolve()
        if not candidate.is_relative_to(self.viz_root.resolve()) or not candidate.is_file():
            raise FileNotFoundError("Visualization artifact not found")
        return candidate
