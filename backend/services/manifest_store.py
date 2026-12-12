"""Thread-safe manifest resolution and path containment (prevents arbitrary FS access)."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import MANIFESTS_DIR, PROJECT_ROOT, REPORTS_DIR

# Global lock protecting manifest/report writes and concurrent pipeline stages.
PIPELINE_MANIFEST_LOCK = threading.RLock()


class ManifestStore:
    """Read-only manifest query helper validating all image IDs against known manifests."""

    def __init__(
        self,
        project_root: Path = PROJECT_ROOT,
        manifests_dir: Path = MANIFESTS_DIR,
        reports_dir: Path = REPORTS_DIR,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.manifests_dir = Path(manifests_dir)
        self.reports_dir = Path(reports_dir)

    def _load_best_manifest_df(self) -> pd.DataFrame:
        """Load split_manifest if present, else grouped, else original manifest."""
        candidates = (
            self.manifests_dir / "split_manifest.csv",
            self.manifests_dir / "final_grouped_manifest.csv",
            self.manifests_dir / "cleaned_image_manifest.csv",
            self.manifests_dir / "train_manifest.csv",
            self.manifests_dir / "original_image_manifest.csv",
        )
        for path in candidates:
            if path.exists():
                return pd.read_csv(path)
        return pd.DataFrame()

    def load_original_manifest_df(self) -> pd.DataFrame:
        path = self.manifests_dir / "original_image_manifest.csv"
        if not path.exists():
            return pd.DataFrame()
        return pd.read_csv(path)

    def resolve_safe_image_path(self, image_id: str) -> tuple[Path, dict[str, Any]]:
        """Resolve an image_id strictly via registered manifest rows (no traversal)."""
        if not image_id or ".." in image_id or image_id.startswith(("/", "\\")):
            raise ValueError(f"Invalid image_id: {image_id!r}")

        with PIPELINE_MANIFEST_LOCK:
            df = self._load_best_manifest_df()
            if df.empty or "image_id" not in df.columns:
                orig_df = self.load_original_manifest_df()
                df = orig_df
            if df.empty:
                raise FileNotFoundError("No dataset manifest available. Run inspection first.")

            match = df[df["image_id"] == image_id]
            if match.empty:
                orig_df = self.load_original_manifest_df()
                if not orig_df.empty:
                    match = orig_df[orig_df["image_id"] == image_id]
            if match.empty:
                raise FileNotFoundError(f"Image ID {image_id!r} not found in manifests.")

            row = match.iloc[0].to_dict()
            candidate = (self.project_root / str(row["rel_path"])).resolve()
            if not candidate.is_relative_to(self.project_root) or not candidate.is_file():
                raise FileNotFoundError(f"Image file missing on disk for {image_id!r}")
            return candidate, row

    def query_images(
        self,
        class_folder: str | None = None,
        split: str | None = None,
        search: str | None = None,
        page: int = 1,
        page_size: int = 24,
    ) -> dict[str, Any]:
        """Return paginated image manifest records without loading pixel data."""
        with PIPELINE_MANIFEST_LOCK:
            df = self._load_best_manifest_df()

        if df.empty:
            return {"total": 0, "page": page, "page_size": page_size, "total_pages": 0, "items": []}

        filtered = df
        if class_folder and "class_folder" in filtered.columns:
            filtered = filtered[filtered["class_folder"] == class_folder]
        if split and "split" in filtered.columns:
            filtered = filtered[filtered["split"] == split]
        if search:
            q = search.strip().lower()
            mask = filtered["image_id"].astype(str).str.lower().str.contains(q, regex=False)
            filtered = filtered[mask]

        total = len(filtered)
        total_pages = max(1, (total + page_size - 1) // page_size) if total > 0 else 0
        start = max(0, (page - 1) * page_size)
        end = start + page_size
        page_df = filtered.iloc[start:end]

        items: list[dict[str, Any]] = []
        for rec in page_df.to_dict(orient="records"):
            items.append(
                {
                    "image_id": str(rec["image_id"]),
                    "filename": str(rec["filename"]),
                    "class_folder": str(rec["class_folder"]),
                    "class_display": str(rec.get("class_display", rec["class_folder"])),
                    "extension": rec.get("extension"),
                    "color_mode": rec.get("color_mode"),
                    "width": int(rec["width"]) if pd.notna(rec.get("width")) else None,
                    "height": int(rec["height"]) if pd.notna(rec.get("height")) else None,
                    "aspect_ratio": float(rec["aspect_ratio"]) if pd.notna(rec.get("aspect_ratio")) else None,
                    "exif_orientation": int(rec["exif_orientation"]) if pd.notna(rec.get("exif_orientation")) else None,
                    "split": str(rec["split"]) if pd.notna(rec.get("split")) else None,
                    "group_id": str(rec["group_id"]) if pd.notna(rec.get("group_id")) else None,
                }
            )
        return {
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
            "items": items,
        }
