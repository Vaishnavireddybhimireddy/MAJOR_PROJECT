"""Backend service for Segmentation Lab comparison, visualization, and manual mask verification."""

from __future__ import annotations

import base64
import io
import json
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from backend.services.manifest_store import PIPELINE_MANIFEST_LOCK
from src.config import (
    IMAGE_SIZE,
    MANIFESTS_DIR,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    SEGMENTATION_MASKS_DIR,
)
from src.data.segmentation_research import (
    _load_canvas_and_pad_mask,
    _safe_slug,
    compare_algorithms_on_image,
    compute_mask_metrics,
    render_mask_overlay,
)
from src.utils.experiments import write_json_atomic


class SegmentationService:
    """Handles live algorithm comparison and manual mask verification persistence."""

    def __init__(
        self,
        project_root: Path = PROJECT_ROOT,
        masks_dir: Path = SEGMENTATION_MASKS_DIR,
        reports_dir: Path = REPORTS_DIR,
        processed_dir: Path = PROCESSED_DATA_DIR,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.masks_dir = Path(masks_dir)
        self.reports_dir = Path(reports_dir)
        self.processed_dir = Path(processed_dir)
        self.viz_root = self.reports_dir / "viz_cache" / "segmentation"
        self.viz_root.mkdir(parents=True, exist_ok=True)

    def get_summary(self) -> dict[str, Any]:
        summary_path = self.reports_dir / "segmentation_research_summary.json"
        if not summary_path.exists():
            raise FileNotFoundError(
                "Segmentation research summary not found. Run segmentation_research first."
            )
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        manifest_path = self.masks_dir / "mask_manifest.csv"
        if manifest_path.exists():
            with PIPELINE_MANIFEST_LOCK:
                df = pd.read_csv(manifest_path)
            summary["verified_count"] = int((df["mask_status"] == "verified").sum())
            summary["unverified_generated_count"] = int(
                (df["mask_status"] == "unverified_generated").sum()
            )
            summary["rejected_count"] = int((df["mask_status"] == "rejected").sum())
        return summary

    def list_samples(
        self,
        class_folder: str | None = None,
        mask_status: str | None = None,
        page: int = 1,
        page_size: int = 20,
    ) -> dict[str, Any]:
        manifest_path = self.masks_dir / "mask_manifest.csv"
        if not manifest_path.exists():
            return {"total": 0, "page": page, "page_size": page_size, "total_pages": 0, "items": []}
        with PIPELINE_MANIFEST_LOCK:
            df = pd.read_csv(manifest_path)
        if class_folder:
            df = df[df["class_folder"] == class_folder]
        if mask_status:
            df = df[df["mask_status"] == mask_status]
        total = len(df)
        total_pages = max(1, (total + page_size - 1) // page_size) if total else 0
        start = (page - 1) * page_size
        page_df = df.iloc[start : start + page_size]
        items = []
        for r in page_df.to_dict(orient="records"):
            items.append(
                {
                    "image_id": str(r["image_id"]),
                    "class_folder": str(r["class_folder"]),
                    "class_display": str(r.get("class_display", r["class_folder"])),
                    "mask_status": str(r["mask_status"]),
                    "mask_verified": bool(r["mask_verified"]),
                    "foreground_pct_hsv_lab": float(r.get("foreground_pct_hsv_lab", 0.0)),
                    "foreground_pct_otsu": float(r.get("foreground_pct_otsu", 0.0)),
                    "foreground_pct_grabcut": float(r.get("foreground_pct_grabcut", 0.0)),
                    "notes": str(r.get("notes", "")),
                }
            )
        return {
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
            "items": items,
        }

    def compare_on_image(
        self,
        image_path: Path,
        image_id: str,
        class_folder: str,
        class_display: str,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        comp = compare_algorithms_on_image(
            image_path=image_path,
            image_id=image_id,
            processed_dir=self.processed_dir,
            params=params,
        )
        run_id = uuid.uuid4().hex[:12]
        out_dir = self.viz_root / run_id
        out_dir.mkdir(parents=True, exist_ok=True)

        orig_fname = "original.png"
        Image.fromarray(comp["canvas_rgb"], mode="RGB").save(
            out_dir / orig_fname, format="PNG"
        )

        algo_list: list[dict[str, Any]] = []
        for key, ares in comp["algorithms"].items():
            mask_fname = f"{key}_mask.png"
            ov_fname = f"{key}_overlay.png"
            Image.fromarray(ares["mask_u8"], mode="L").save(
                out_dir / mask_fname, format="PNG"
            )
            Image.fromarray(ares["overlay_rgb"], mode="RGB").save(
                out_dir / ov_fname, format="PNG"
            )
            algo_list.append(
                {
                    "algorithm_key": key,
                    "parameters": ares["parameters"],
                    "execution_ms": ares["execution_ms"],
                    "metrics": ares["metrics"],
                    "mask_url": f"/api/segmentation/artifacts/{run_id}/{mask_fname}",
                    "overlay_url": f"/api/segmentation/artifacts/{run_id}/{ov_fname}",
                }
            )

        # Check existing verified or unverified mask status in manifest
        mask_status = "not_generated"
        mask_verified = False
        verified_mask_url: str | None = None
        verified_overlay_url: str | None = None
        verified_metrics: dict[str, Any] | None = None

        manifest_path = self.masks_dir / "mask_manifest.csv"
        if manifest_path.exists():
            with PIPELINE_MANIFEST_LOCK:
                df = pd.read_csv(manifest_path)
            match = df[df["image_id"] == image_id]
            if not match.empty:
                rec = match.iloc[0]
                mask_status = str(rec["mask_status"])
                mask_verified = bool(rec["mask_verified"])
                v_rel = rec.get("verified_mask_path")
                if isinstance(v_rel, str) and v_rel:
                    v_path = (self.project_root / v_rel).resolve()
                    if v_path.exists():
                        with Image.open(v_path) as vm:
                            v_u8 = (np.asarray(vm.convert("L"), dtype=np.uint8) > 127).astype(
                                np.uint8
                            ) * 255
                        verified_metrics = compute_mask_metrics(v_u8)
                        Image.fromarray(v_u8, mode="L").save(
                            out_dir / "verified_mask.png", format="PNG"
                        )
                        Image.fromarray(
                            render_mask_overlay(
                                comp["canvas_rgb"], v_u8, color_rgb=(16, 185, 129)
                            ),
                            mode="RGB",
                        ).save(out_dir / "verified_overlay.png", format="PNG")
                        verified_mask_url = f"/api/segmentation/artifacts/{run_id}/verified_mask.png"
                        verified_overlay_url = f"/api/segmentation/artifacts/{run_id}/verified_overlay.png"

        return {
            "run_id": run_id,
            "image_id": image_id,
            "class_folder": class_folder,
            "class_display": class_display,
            "original_url": f"/api/segmentation/artifacts/{run_id}/{orig_fname}",
            "mask_status": mask_status,
            "mask_verified": mask_verified,
            "verified_mask_url": verified_mask_url,
            "verified_overlay_url": verified_overlay_url,
            "verified_metrics": verified_metrics,
            "algorithms": algo_list,
        }

    def save_mask_decision(
        self,
        image_path: Path,
        image_id: str,
        class_folder: str,
        class_display: str,
        status: str,
        algorithm_key: str | None = None,
        mask_data_url: str | None = None,
        empty_healthy_mask: bool = False,
        notes: str = "",
    ) -> dict[str, Any]:
        """Persist manual mask annotation or verification/rejection decision."""
        if status not in {"verified", "unverified_generated", "rejected"}:
            raise ValueError(f"Unsupported mask status: {status!r}")

        canvas_rgb, valid_mask = _load_canvas_and_pad_mask(
            image_path, image_id=image_id, processed_dir=self.processed_dir
        )
        slug = _safe_slug(image_id)
        verified_dir = self.masks_dir / "verified"
        verified_dir.mkdir(parents=True, exist_ok=True)
        verified_path = verified_dir / f"{slug}.png"

        mask_u8: np.ndarray | None = None
        if empty_healthy_mask:
            mask_u8 = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
        elif mask_data_url:
            encoded = mask_data_url.split(",", 1)[-1]
            raw_bytes = base64.b64decode(encoded)
            with Image.open(io.BytesIO(raw_bytes)) as m_img:
                m_gray = m_img.convert("L")
                if m_gray.size != (IMAGE_SIZE, IMAGE_SIZE):
                    m_gray = m_gray.resize(
                        (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.NEAREST
                    )
                mask_u8 = ((np.asarray(m_gray, dtype=np.uint8) > 127) & valid_mask).astype(
                    np.uint8
                ) * 255
        elif algorithm_key:
            comp = compare_algorithms_on_image(
                image_path=image_path, image_id=image_id, processed_dir=self.processed_dir
            )
            if algorithm_key not in comp["algorithms"]:
                raise ValueError(f"Unknown algorithm_key: {algorithm_key!r}")
            mask_u8 = comp["algorithms"][algorithm_key]["mask_u8"]

        is_verified = status == "verified"
        verified_rel = ""
        metrics = None
        if mask_u8 is not None and status != "rejected":
            Image.fromarray(mask_u8, mode="L").save(verified_path, format="PNG")
            verified_rel = str(verified_path.relative_to(self.project_root))
            metrics = compute_mask_metrics(mask_u8)
        elif status == "verified":
            raise ValueError("Cannot mark status='verified' without a mask or empty_healthy_mask=True.")

        manifest_path = self.masks_dir / "mask_manifest.csv"
        with PIPELINE_MANIFEST_LOCK:
            if manifest_path.exists():
                df = pd.read_csv(
                    manifest_path,
                    dtype={"verified_mask_path": "object", "notes": "object"},
                )
                df["verified_mask_path"] = df["verified_mask_path"].fillna("").astype(object)
                df["notes"] = df["notes"].fillna("").astype(object)
            else:
                df = pd.DataFrame(
                    columns=[
                        "image_id",
                        "rel_path",
                        "class_folder",
                        "class_display",
                        "split",
                        "recommended_algorithm",
                        "candidate_mask_path",
                        "comparison_strip_path",
                        "verified_mask_path",
                        "mask_status",
                        "mask_verified",
                        "notes",
                    ]
                )

            rel_path = str(image_path.resolve().relative_to(self.project_root))
            mask = df["image_id"] == image_id
            if mask.any():
                df.loc[mask, "mask_status"] = status
                df.loc[mask, "mask_verified"] = is_verified
                if verified_rel:
                    df.loc[mask, "verified_mask_path"] = verified_rel
                if notes:
                    df.loc[mask, "notes"] = notes
            else:
                new_row = {
                    "image_id": image_id,
                    "rel_path": rel_path,
                    "class_folder": class_folder,
                    "class_display": class_display,
                    "split": "train",
                    "recommended_algorithm": algorithm_key or "manual",
                    "candidate_mask_path": "",
                    "comparison_strip_path": "",
                    "verified_mask_path": verified_rel,
                    "mask_status": status,
                    "mask_verified": is_verified,
                    "notes": notes,
                }
                df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

            df.to_csv(manifest_path, index=False)

            summary_path = self.reports_dir / "segmentation_research_summary.json"
            if summary_path.exists():
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                summary["verified_count"] = int((df["mask_status"] == "verified").sum())
                summary["unverified_generated_count"] = int(
                    (df["mask_status"] == "unverified_generated").sum()
                )
                summary["rejected_count"] = int((df["mask_status"] == "rejected").sum())
                write_json_atomic(summary_path, summary)

        return {
            "image_id": image_id,
            "mask_status": status,
            "mask_verified": is_verified,
            "verified_mask_path": verified_rel,
            "metrics": metrics,
        }

    def resolve_artifact_path(self, run_id: str, filename: str) -> Path:
        if not run_id.isalnum() or "/" in filename or "\\" in filename or ".." in filename:
            raise ValueError("Invalid artifact identifier")
        candidate = (self.viz_root / run_id / filename).resolve()
        if not candidate.is_relative_to(self.viz_root.resolve()) or not candidate.is_file():
            raise FileNotFoundError("Segmentation artifact not found")
        return candidate
