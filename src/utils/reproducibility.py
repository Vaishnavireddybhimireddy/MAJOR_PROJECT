"""Reproducibility helpers, dependency tracking, and hardware diagnostics."""

from __future__ import annotations

import importlib
import os
import platform
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = False) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducible runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_dependency_versions() -> dict[str, str]:
    """Return installed versions of key ML and backend libraries."""
    packages = (
        "torch",
        "torchvision",
        "numpy",
        "pandas",
        "matplotlib",
        "sklearn",
        "PIL",
        "cv2",
        "albumentations",
        "imagehash",
        "fastapi",
        "pydantic",
    )
    versions: dict[str, str] = {}
    for pkg in packages:
        try:
            mod = importlib.import_module(pkg)
            versions[pkg] = str(getattr(mod, "__version__", "unknown"))
        except ImportError:
            versions[pkg] = "not_installed"
    return versions


def _read_linux_meminfo_gb() -> dict[str, float | None]:
    """Read total and available RAM in GiB from /proc/meminfo when available."""
    meminfo_path = Path("/proc/meminfo")
    if not meminfo_path.exists():
        return {"ram_total_gb": None, "ram_available_gb": None}

    values_kb: dict[str, int] = {}
    for line in meminfo_path.read_text(encoding="utf-8").splitlines():
        parts = line.split(":")
        if len(parts) != 2:
            continue
        key = parts[0].strip()
        num_tokens = parts[1].strip().split()
        if num_tokens and num_tokens[0].isdigit():
            values_kb[key] = int(num_tokens[0])

    total_kb = values_kb.get("MemTotal")
    avail_kb = values_kb.get("MemAvailable")
    return {
        "ram_total_gb": round(total_kb / (1024 * 1024), 2) if total_kb else None,
        "ram_available_gb": round(avail_kb / (1024 * 1024), 2) if avail_kb else None,
    }


def get_hardware_info() -> dict[str, Any]:
    """Collect current CPU, RAM, OS, Python, and GPU/CUDA hardware details."""
    cuda_available = torch.cuda.is_available()
    gpu_name: str | None = None
    gpu_total_vram_mb: int | None = None
    cuda_version: str | None = None

    if cuda_available:
        props = torch.cuda.get_device_properties(0)
        gpu_name = props.name
        gpu_total_vram_mb = int(props.total_memory // (1024 * 1024))
        cuda_version = torch.version.cuda

    mem_info = _read_linux_meminfo_gb()
    return {
        "os": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "cpu_count_logical": os.cpu_count(),
        "ram_total_gb": mem_info["ram_total_gb"],
        "ram_available_gb": mem_info["ram_available_gb"],
        "torch_version": torch.__version__,
        "cuda_available": cuda_available,
        "cuda_version": cuda_version,
        "gpu_name": gpu_name,
        "gpu_total_vram_mb": gpu_total_vram_mb,
    }
