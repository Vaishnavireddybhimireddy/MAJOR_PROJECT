"""Read-only dataset inspection, manifest creation, and summary reporting."""

from __future__ import annotations

import argparse
import json
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageFile

from src.config import (
    CLASS_DISPLAY_NAMES,
    CLASS_FOLDER_NAMES,
    EXPERIMENTS_DIR,
    MANIFESTS_DIR,
    PROJECT_ROOT,
    RAW_DATASET_DIR,
    REPORTS_DIR,
    VALID_IMAGE_EXTENSIONS,
    ensure_output_dirs,
)
from src.utils.experiments import ExperimentTracker, write_json_atomic

# Do not silently mask truncated image streams during inspection.
ImageFile.LOAD_TRUNCATED_IMAGES = False

EXIF_ORIENTATION_TAG = 274


def _to_posix_relpath(path: Path, root: Path) -> str:
    """Return a portable POSIX path relative to root when possible."""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def inspect_single_image(
    file_path: Path,
    dataset_dir: Path,
    class_folder: str,
    project_root: Path = PROJECT_ROOT,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Validate and inspect one image file without retaining pixel buffers in RAM."""
    ext = file_path.suffix.lower()
    rel_path = _to_posix_relpath(file_path, project_root)
    rel_in_dataset = _to_posix_relpath(file_path, dataset_dir)
    display_class = CLASS_DISPLAY_NAMES.get(class_folder, " ".join(class_folder.split()))
    file_size_bytes = file_path.stat().st_size

    if ext not in VALID_IMAGE_EXTENSIONS:
        return None, {
            "class_folder": class_folder,
            "class_display": display_class,
            "filename": file_path.name,
            "rel_path": rel_path,
            "extension": ext or "<none>",
            "file_size_bytes": file_size_bytes,
            "error_type": "unsupported_extension",
            "error": f"Unsupported file extension: {ext!r}",
        }

    try:
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            # Pass 1: structural verification of file headers/chunks.
            with Image.open(file_path) as img:
                img.verify()

            # Pass 2: reopen to read metadata and force pixel decoding to catch truncated data.
            with Image.open(file_path) as img:
                width, height = img.size
                color_mode = img.mode
                image_format = img.format or ext.lstrip(".").upper()
                exif = img.getexif()
                exif_orientation = int(exif.get(EXIF_ORIENTATION_TAG, 1)) if exif else 1
                img.load()

        aspect_ratio = round(width / height, 4) if height > 0 else 0.0
        return {
            "image_id": rel_in_dataset,
            "rel_path": rel_path,
            "filename": file_path.name,
            "class_folder": class_folder,
            "class_display": display_class,
            "extension": ext,
            "format": image_format,
            "color_mode": color_mode,
            "width": int(width),
            "height": int(height),
            "aspect_ratio": aspect_ratio,
            "file_size_bytes": int(file_size_bytes),
            "exif_orientation": exif_orientation,
            "exif_warning": len(caught_warnings) > 0,
        }, None
    except Exception as exc:
        return None, {
            "class_folder": class_folder,
            "class_display": display_class,
            "filename": file_path.name,
            "rel_path": rel_path,
            "extension": ext,
            "file_size_bytes": file_size_bytes,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }


def _summarize_dimensions(df: pd.DataFrame) -> dict[str, Any]:
    """Compute dimension summary statistics and top common resolutions."""
    if df.empty:
        return {
            "width": {},
            "height": {},
            "aspect_ratio": {},
            "top_resolutions": [],
        }

    def _stats(series: pd.Series) -> dict[str, float]:
        arr = series.to_numpy(dtype=np.float64)
        return {
            "min": float(np.min(arr)),
            "p25": float(np.percentile(arr, 25)),
            "median": float(np.median(arr)),
            "mean": round(float(np.mean(arr)), 2),
            "p75": float(np.percentile(arr, 75)),
            "max": float(np.max(arr)),
        }

    res_series = df["width"].astype(str) + "x" + df["height"].astype(str)
    top_res = [
        {"resolution": res, "count": int(cnt)}
        for res, cnt in res_series.value_counts().head(15).items()
    ]
    return {
        "width": _stats(df["width"]),
        "height": _stats(df["height"]),
        "aspect_ratio": _stats(df["aspect_ratio"]),
        "top_resolutions": top_res,
    }


def _build_markdown_report(summary: dict[str, Any]) -> str:
    """Format dataset inspection summary into a clean research markdown report."""
    lines = [
        "# Dataset Inspection Report",
        "",
        f"- **Dataset Directory:** `{summary['dataset_dir']}`",
        f"- **Expected Classes:** {len(summary['expected_classes'])}",
        f"- **Detected Class Folders:** {summary['detected_class_folder_count']}",
        f"- **Missing Expected Folders:** {summary['missing_class_folders'] or 'None'}",
        f"- **Unexpected Folders:** {summary['unexpected_class_folders'] or 'None'}",
        f"- **Total Files Scanned:** {summary['total_files_scanned']}",
        f"- **Valid Images:** {summary['valid_images_count']}",
        f"- **Corrupted / Unreadable / Unsupported Files:** {summary['corrupted_files_count']}",
        "",
        "## Per-Class Valid Image Counts",
        "",
        "| Class Folder | Display Name | Valid Images | Corrupted |",
        "| --- | --- | ---: | ---: |",
    ]
    corrupted_by_class = summary.get("corrupted_by_class", {})
    for cls_name, count in summary["class_counts"].items():
        display = summary["class_display_names"].get(cls_name, cls_name)
        bad_count = corrupted_by_class.get(cls_name, 0)
        lines.append(f"| `{cls_name}` | {display} | {count} | {bad_count} |")

    lines.extend(["", "## File Extensions", ""])
    for ext, cnt in summary["extension_counts"].items():
        lines.append(f"- `{ext}`: {cnt}")

    lines.extend(["", "## Color Modes", ""])
    for mode, cnt in summary["color_mode_counts"].items():
        lines.append(f"- `{mode}`: {cnt}")

    dims = summary["dimension_stats"]
    if dims["width"]:
        lines.extend(
            [
                "",
                "## Image Dimensions",
                "",
                f"- **Width (px):** min={int(dims['width']['min'])}, median={int(dims['width']['median'])}, mean={dims['width']['mean']}, max={int(dims['width']['max'])}",
                f"- **Height (px):** min={int(dims['height']['min'])}, median={int(dims['height']['median'])}, mean={dims['height']['mean']}, max={int(dims['height']['max'])}",
                f"- **Aspect Ratio (W/H):** min={dims['aspect_ratio']['min']}, median={dims['aspect_ratio']['median']}, max={dims['aspect_ratio']['max']}",
            ]
        )
    lines.append("")
    return "\n".join(lines)


def inspect_dataset(
    dataset_dir: Path = RAW_DATASET_DIR,
    manifests_dir: Path = MANIFESTS_DIR,
    reports_dir: Path = REPORTS_DIR,
    experiments_dir: Path = EXPERIMENTS_DIR,
    expected_classes: tuple[str, ...] = CLASS_FOLDER_NAMES,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Inspect all class folders in dataset_dir and write manifests and summary reports."""
    if not dataset_dir.exists() or not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    manifests_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    tracker = ExperimentTracker(base_dir=experiments_dir)
    exp = tracker.create_experiment(
        stage="dataset_inspection",
        dataset_version="raw_v1",
        config={"dataset_dir": str(dataset_dir), "expected_classes": list(expected_classes)},
    )

    try:
        actual_folders = sorted(
            entry.name for entry in dataset_dir.iterdir() if entry.is_dir()
        )
        non_dir_top_files = sorted(
            entry.name for entry in dataset_dir.iterdir() if entry.is_file()
        )
        expected_set = set(expected_classes)
        actual_set = set(actual_folders)
        missing_folders = sorted(expected_set - actual_set)
        unexpected_folders = sorted(actual_set - expected_set)

        valid_records: list[dict[str, Any]] = []
        corrupted_records: list[dict[str, Any]] = []
        nested_files_ignored: list[str] = []

        for class_folder in actual_folders:
            class_path = dataset_dir / class_folder
            for entry in sorted(class_path.iterdir(), key=lambda p: p.name):
                if entry.is_dir():
                    for nested in sorted(entry.rglob("*")):
                        if nested.is_file():
                            nested_files_ignored.append(
                                _to_posix_relpath(nested, project_root)
                            )
                    continue
                valid_rec, bad_rec = inspect_single_image(
                    file_path=entry,
                    dataset_dir=dataset_dir,
                    class_folder=class_folder,
                    project_root=project_root,
                )
                if valid_rec is not None:
                    valid_records.append(valid_rec)
                if bad_rec is not None:
                    corrupted_records.append(bad_rec)

        manifest_cols = [
            "image_id",
            "rel_path",
            "filename",
            "class_folder",
            "class_display",
            "extension",
            "format",
            "color_mode",
            "width",
            "height",
            "aspect_ratio",
            "file_size_bytes",
            "exif_orientation",
            "exif_warning",
        ]
        manifest_df = pd.DataFrame(valid_records, columns=manifest_cols)

        corrupted_cols = [
            "class_folder",
            "class_display",
            "filename",
            "rel_path",
            "extension",
            "file_size_bytes",
            "error_type",
            "error",
        ]
        corrupted_df = pd.DataFrame(corrupted_records, columns=corrupted_cols)

        manifest_path = manifests_dir / "original_image_manifest.csv"
        corrupted_path = reports_dir / "corrupted_images.csv"
        summary_json_path = reports_dir / "dataset_inspection_summary.json"
        summary_md_path = reports_dir / "dataset_inspection_report.md"

        manifest_df.to_csv(manifest_path, index=False)
        corrupted_df.to_csv(corrupted_path, index=False)

        class_counts = {
            cls_name: int((manifest_df["class_folder"] == cls_name).sum())
            for cls_name in actual_folders
        }
        corrupted_by_class = dict(
            Counter(corrupted_df["class_folder"].tolist())
        ) if not corrupted_df.empty else {}
        extension_counts = (
            {str(k): int(v) for k, v in manifest_df["extension"].value_counts().items()}
            if not manifest_df.empty
            else {}
        )
        color_mode_counts = (
            {str(k): int(v) for k, v in manifest_df["color_mode"].value_counts().items()}
            if not manifest_df.empty
            else {}
        )
        exif_orientation_counts = (
            {
                str(k): int(v)
                for k, v in manifest_df["exif_orientation"].value_counts().items()
            }
            if not manifest_df.empty
            else {}
        )
        sample_images_by_class: dict[str, list[str]] = {}
        if not manifest_df.empty:
            for cls_name in actual_folders:
                subset = manifest_df[manifest_df["class_folder"] == cls_name]
                sample_images_by_class[cls_name] = subset["rel_path"].head(4).tolist()

        summary: dict[str, Any] = {
            "experiment_id": exp.experiment_id,
            "dataset_dir": str(dataset_dir),
            "expected_classes": list(expected_classes),
            "detected_class_folders": actual_folders,
            "detected_class_folder_count": len(actual_folders),
            "missing_class_folders": missing_folders,
            "unexpected_class_folders": unexpected_folders,
            "non_dir_top_files": non_dir_top_files,
            "nested_files_count": len(nested_files_ignored),
            "total_files_scanned": len(valid_records) + len(corrupted_records),
            "valid_images_count": len(valid_records),
            "corrupted_files_count": len(corrupted_records),
            "exif_warnings_count": int(manifest_df["exif_warning"].sum())
            if not manifest_df.empty
            else 0,
            "class_counts": class_counts,
            "class_display_names": {
                c: CLASS_DISPLAY_NAMES.get(c, " ".join(c.split()))
                for c in actual_folders
            },
            "corrupted_by_class": corrupted_by_class,
            "extension_counts": extension_counts,
            "color_mode_counts": color_mode_counts,
            "exif_orientation_counts": exif_orientation_counts,
            "dimension_stats": _summarize_dimensions(manifest_df),
            "sample_images_by_class": sample_images_by_class,
            "artifacts": {
                "original_manifest_csv": _to_posix_relpath(manifest_path, project_root),
                "corrupted_images_csv": _to_posix_relpath(corrupted_path, project_root),
                "summary_json": _to_posix_relpath(summary_json_path, project_root),
                "summary_md": _to_posix_relpath(summary_md_path, project_root),
            },
        }

        write_json_atomic(summary_json_path, summary)
        summary_md_path.write_text(_build_markdown_report(summary), encoding="utf-8")

        tracker.complete_experiment(
            exp.experiment_id,
            results={
                "valid_images_count": summary["valid_images_count"],
                "corrupted_files_count": summary["corrupted_files_count"],
                "detected_class_folder_count": summary["detected_class_folder_count"],
                "missing_class_folders": missing_folders,
                "unexpected_class_folders": unexpected_folders,
            },
        )
        return summary
    except Exception as exc:
        tracker.fail_experiment(exp.experiment_id, str(exc))
        raise


def main() -> None:
    """CLI entrypoint for dataset inspection."""
    parser = argparse.ArgumentParser(description="Inspect raw wheat disease dataset.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=RAW_DATASET_DIR,
        help="Path to raw dataset directory containing class folders.",
    )
    args = parser.parse_args()
    ensure_output_dirs()
    summary = inspect_dataset(dataset_dir=args.dataset_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
