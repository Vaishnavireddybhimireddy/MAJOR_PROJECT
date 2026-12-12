"""Backend service for architecture inspection and real intermediate feature map extraction."""

from __future__ import annotations

import json
import threading
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from src.config import REPORTS_DIR, resolve_device
from src.data.preprocessing import compute_array_or_tensor_stats, preprocess_image_to_tensor
from src.models.multitask_model import (
    MODEL_REGISTRY,
    build_model,
    inspect_model_architecture,
)


def _tensor_stats_any_dim(t: torch.Tensor) -> dict[str, Any]:
    """Compute shape, dtype, device, min/max/mean/std, numel, and memory for 1D-4D tensors."""
    det = t.detach()
    arr_f = det.to(dtype=torch.float32)
    return {
        "ndim": int(det.ndim),
        "shape": list(det.shape),
        "dtype": str(det.dtype),
        "device": str(det.device),
        "numel": int(det.numel()),
        "memory_bytes": int(det.element_size() * det.numel()),
        "min": round(float(arr_f.min().item()), 6),
        "max": round(float(arr_f.max().item()), 6),
        "mean": round(float(arr_f.mean().item()), 6),
        "std": round(float(arr_f.std(unbiased=False).item()), 6) if det.numel() > 1 else 0.0,
    }


def _activation_histogram(t: torch.Tensor, bins: int = 20) -> list[dict[str, Any]]:
    arr = t.detach().cpu().to(torch.float32).numpy().ravel()
    if arr.size == 0:
        return []
    counts, edges = np.histogram(arr, bins=bins)
    return [
        {
            "bin_label": f"{edges[i]:.2f}",
            "count": int(counts[i]),
        }
        for i in range(bins)
    ]


def _render_channel_heatmap_png(plane_2d: np.ndarray, out_path: Path) -> None:
    """Render a 2D feature map activation plane as an RGB heatmap PNG."""
    arr = plane_2d.astype(np.float32)
    lo, hi = float(np.min(arr)), float(np.max(arr))
    if hi - lo < 1e-8:
        norm = np.zeros_like(arr, dtype=np.uint8)
    else:
        norm = np.clip(((arr - lo) / (hi - lo)) * 255.0, 0, 255).astype(np.uint8)
    # Apply a clean viridis-like colormap via OpenCV if available, else RGB ramp
    import cv2

    colored_bgr = cv2.applyColorMap(norm, cv2.COLORMAP_VIRIDIS)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(colored_rgb, mode="RGB")
    if img.width < 128 or img.height < 128:
        img = img.resize((128, 128), Image.Resampling.NEAREST)
    img.save(out_path, format="PNG")


class ModelInspectionService:
    """Provides real model layer graphs and intermediate tensor/feature-map inspection."""

    def __init__(
        self,
        reports_dir: Path = REPORTS_DIR,
        max_cached_sessions: int = 4,
    ) -> None:
        self.reports_dir = Path(reports_dir)
        self.viz_root = self.reports_dir / "viz_cache" / "feature_maps"
        self.viz_root.mkdir(parents=True, exist_ok=True)
        self.max_cached_sessions = max_cached_sessions
        self._lock = threading.Lock()
        self._sessions: OrderedDict[str, dict[str, torch.Tensor]] = OrderedDict()

    def list_architectures(self) -> dict[str, Any]:
        bench_path = self.reports_dir / "model_architecture_benchmark.json"
        benchmarks = (
            json.loads(bench_path.read_text(encoding="utf-8"))
            if bench_path.exists()
            else {}
        )
        items = []
        for key, label in MODEL_REGISTRY.items():
            items.append(
                {
                    "arch_key": key,
                    "label": label,
                    "benchmark": benchmarks.get(key),
                }
            )
        return {"architectures": items}

    def inspect_architecture(
        self, arch_name: str, freeze_encoder: bool = False
    ) -> dict[str, Any]:
        model = build_model(arch_name, pretrained=False)
        if freeze_encoder and hasattr(model, "freeze_encoder"):
            model.freeze_encoder()
        summary = inspect_model_architecture(model, input_shape=(1, 3, 256, 256))
        summary["arch_key"] = arch_name
        summary["arch_label"] = MODEL_REGISTRY[arch_name]
        summary["encoder_frozen"] = freeze_encoder
        return summary

    def extract_feature_maps(
        self,
        arch_name: str,
        image_path: Path,
        image_id: str,
        pretrained: bool = False,
        device_pref: str = "auto",
    ) -> dict[str, Any]:
        device = resolve_device(device_pref)
        model = build_model(arch_name, pretrained=pretrained).to(device)
        model.eval()

        inp_tensor = preprocess_image_to_tensor(image_path).unsqueeze(0).to(device)
        with torch.no_grad():
            out = model(inp_tensor, return_features=True)

        tensors: dict[str, torch.Tensor] = {"input": inp_tensor.cpu()}
        for k, v in out.get("features", {}).items():
            if isinstance(v, torch.Tensor):
                tensors[k] = v.detach().cpu()
        tensors["classification_logits_1d"] = out["logits"].squeeze(0).detach().cpu()
        tensors["classification_logits_2d"] = out["logits"].detach().cpu()
        if out.get("seg_logits") is not None:
            tensors["segmentation_logits"] = out["seg_logits"].detach().cpu()

        session_id = uuid.uuid4().hex[:12]
        with self._lock:
            self._sessions[session_id] = tensors
            self._sessions.move_to_end(session_id)
            while len(self._sessions) > self.max_cached_sessions:
                self._sessions.popitem(last=False)

        layers_meta = []
        for layer_key, tensor in tensors.items():
            stats = _tensor_stats_any_dim(tensor)
            stats["layer_key"] = layer_key
            stats["histogram"] = _activation_histogram(tensor)
            layers_meta.append(stats)

        return {
            "session_id": session_id,
            "arch_key": arch_name,
            "arch_label": MODEL_REGISTRY[arch_name],
            "image_id": image_id,
            "device_used": str(device),
            "layers": layers_meta,
        }

    def get_channels(
        self,
        session_id: str,
        layer_key: str,
        page: int = 1,
        page_size: int = 16,
    ) -> dict[str, Any]:
        with self._lock:
            tensors = self._sessions.get(session_id)
        if tensors is None:
            raise FileNotFoundError(f"Feature map session {session_id!r} expired or not found.")
        if layer_key not in tensors:
            raise KeyError(f"Layer {layer_key!r} not found in session.")

        t = tensors[layer_key]
        if t.ndim not in (3, 4):
            raise ValueError(
                f"Channel heatmaps require a 3D/4D spatial tensor, got shape {list(t.shape)}."
            )
        spatial_3d = t[0] if t.ndim == 4 else t
        num_channels = int(spatial_3d.shape[0])
        total_pages = max(1, (num_channels + page_size - 1) // page_size)
        start = (page - 1) * page_size
        end = min(num_channels, start + page_size)

        out_dir = self.viz_root / session_id / layer_key
        out_dir.mkdir(parents=True, exist_ok=True)

        channels = []
        for ch_idx in range(start, end):
            plane = spatial_3d[ch_idx].numpy()
            fname = f"ch_{ch_idx:04d}.png"
            fpath = out_dir / fname
            if not fpath.exists():
                _render_channel_heatmap_png(plane, fpath)
            channels.append(
                {
                    "channel_idx": ch_idx,
                    "min": round(float(np.min(plane)), 5),
                    "max": round(float(np.max(plane)), 5),
                    "mean": round(float(np.mean(plane)), 5),
                    "std": round(float(np.std(plane)), 5),
                    "heatmap_url": f"/api/models/feature-maps/artifacts/{session_id}/{layer_key}/{fname}",
                }
            )

        return {
            "session_id": session_id,
            "layer_key": layer_key,
            "shape": list(t.shape),
            "total_channels": num_channels,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
            "channels": channels,
        }

    def get_tensor_slice(
        self,
        session_id: str,
        layer_key: str,
        batch_idx: int = 0,
        channel: int = 0,
        row_start: int = 0,
        row_count: int = 12,
        col_start: int = 0,
        col_count: int = 12,
    ) -> dict[str, Any]:
        """Support 1D, 2D, 3D, and 4D tensor slicing with server-side pagination."""
        with self._lock:
            tensors = self._sessions.get(session_id)
        if tensors is None:
            raise FileNotFoundError(f"Feature map session {session_id!r} expired or not found.")
        if layer_key not in tensors:
            raise KeyError(f"Layer {layer_key!r} not found in session.")

        t = tensors[layer_key]
        arr = t.numpy()
        shape = list(arr.shape)

        if arr.ndim == 1:
            plane = arr[np.newaxis, :]
        elif arr.ndim == 2:
            plane = arr
        elif arr.ndim == 3:
            c = max(0, min(channel, arr.shape[0] - 1))
            plane = arr[c]
        elif arr.ndim == 4:
            b = max(0, min(batch_idx, arr.shape[0] - 1))
            c = max(0, min(channel, arr.shape[1] - 1))
            plane = arr[b, c]
        else:
            raise ValueError(f"Unsupported tensor rank {arr.ndim}")

        h, w = plane.shape
        r0 = max(0, min(row_start, h - 1))
        c0 = max(0, min(col_start, w - 1))
        r1 = min(h, r0 + max(1, min(row_count, 32)))
        c1 = min(w, c0 + max(1, min(col_count, 32)))

        values = [[round(float(v), 6) for v in row] for row in plane[r0:r1, c0:c1]]
        return {
            "session_id": session_id,
            "layer_key": layer_key,
            "ndim": int(arr.ndim),
            "shape": shape,
            "dtype": str(t.dtype),
            "batch_idx": batch_idx,
            "channel": channel,
            "row_start": r0,
            "row_count": len(values),
            "col_start": c0,
            "col_count": len(values[0]) if values else 0,
            "values": values,
        }

    def resolve_artifact_path(
        self, session_id: str, layer_key: str, filename: str
    ) -> Path:
        if (
            not session_id.isalnum()
            or "/" in layer_key
            or "\\" in layer_key
            or ".." in layer_key
            or "/" in filename
            or "\\" in filename
            or ".." in filename
        ):
            raise ValueError("Invalid feature map artifact identifier")
        candidate = (self.viz_root / session_id / layer_key / filename).resolve()
        if not candidate.is_relative_to(self.viz_root.resolve()) or not candidate.is_file():
            raise FileNotFoundError("Feature map artifact not found")
        return candidate
