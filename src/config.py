"""Central project configuration, paths, class definitions, and defaults."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

# Root paths resolved relative to repository location so code runs identically
# across WSL2 (/mnt/d/MAJOR_PROJECT), native Ubuntu, or Windows.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
RAW_DATASET_DIR: Path = PROJECT_ROOT / "Datasets"

DATA_DIR: Path = PROJECT_ROOT / "data"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
MANIFESTS_DIR: Path = DATA_DIR / "manifests"
SEGMENTATION_MASKS_DIR: Path = DATA_DIR / "segmentation_masks"

REPORTS_DIR: Path = PROJECT_ROOT / "reports"
EXPERIMENTS_DIR: Path = PROJECT_ROOT / "experiments"
CHECKPOINTS_DIR: Path = PROJECT_ROOT / "checkpoints"

# Exact folder names present in Datasets/ (note double space in Leaf Blight  Spot Blotch).
CLASS_FOLDER_NAMES: tuple[str, ...] = (
    "Brown Rust",
    "Fusarium Head Blight",
    "Healthy",
    "Leaf Blight  Spot Blotch",
    "Powdery Mildew",
    "Septoria Leaf Blotch",
    "Stem Rust",
    "Wheat Blast",
    "Yellow Rust",
)

CLASS_DISPLAY_NAMES: dict[str, str] = {
    name: (" ".join(name.split())) for name in CLASS_FOLDER_NAMES
}

CLASS_TO_IDX: dict[str, int] = {
    name: idx for idx, name in enumerate(CLASS_FOLDER_NAMES)
}
IDX_TO_CLASS: dict[int, str] = {
    idx: name for idx, name in enumerate(CLASS_FOLDER_NAMES)
}
NUM_CLASSES: int = len(CLASS_FOLDER_NAMES)

VALID_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".jfif", ".bmp", ".tif", ".tiff", ".webp"}
)

# Preprocessing specification (Section 6)
IMAGE_SIZE: int = 256
PAD_COLOR_RGB: tuple[int, int, int] = (124, 116, 104)
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

# Reproducible splitting defaults (Section 5)
DEFAULT_SEED: int = 42
SPLIT_RATIOS: dict[str, float] = {"train": 0.70, "val": 0.10, "test": 0.20}


@dataclass(frozen=True)
class RuntimeConfig:
    """Configurable runtime and training defaults safe for 4 GB VRAM / 7.6 GB WSL RAM."""

    seed: int = DEFAULT_SEED
    device_preference: str = "auto"  # "auto", "cpu", or "cuda"
    batch_size: int = 8
    num_workers: int = 2
    image_size: int = IMAGE_SIZE
    smoke_test: bool = False
    use_amp: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        return asdict(self)


def resolve_device(preference: str = "auto") -> torch.device:
    """Resolve PyTorch compute device safely from preference ('auto', 'cpu', 'cuda')."""
    pref = preference.strip().lower()
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was explicitly requested, but torch.cuda.is_available() is False."
            )
        return torch.device("cuda")
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raise ValueError(
        f"Unsupported device preference {preference!r}. Expected 'auto', 'cpu', or 'cuda'."
    )


def ensure_output_dirs() -> dict[str, Path]:
    """Create writable project output directories without altering RAW_DATASET_DIR."""
    dirs = {
        "data": DATA_DIR,
        "processed": PROCESSED_DATA_DIR,
        "manifests": MANIFESTS_DIR,
        "segmentation_masks": SEGMENTATION_MASKS_DIR,
        "reports": REPORTS_DIR,
        "experiments": EXPERIMENTS_DIR,
        "checkpoints": CHECKPOINTS_DIR,
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs
