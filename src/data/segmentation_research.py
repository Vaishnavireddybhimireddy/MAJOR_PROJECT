"""Weakly-supervised segmentation mask-generation research and verification manifest."""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from src.config import (
    CLASS_FOLDER_NAMES,
    DEFAULT_SEED,
    EXPERIMENTS_DIR,
    IMAGE_SIZE,
    MANIFESTS_DIR,
    PAD_COLOR_RGB,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    SEGMENTATION_MASKS_DIR,
)
from src.data.preprocessing import (
    compute_resize_and_padding,
    get_cached_canvas_path,
    preprocess_pil_to_canvas,
)
from src.utils.experiments import ExperimentTracker, write_json_atomic


def _load_canvas_and_pad_mask(
    image_path: Path,
    image_id: str,
    processed_dir: Path = PROCESSED_DATA_DIR,
    target_size: int = IMAGE_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Load 256x256 RGB canvas and boolean valid-image (non-padding) mask."""
    cached = get_cached_canvas_path(image_id, processed_dir=processed_dir)
    if cached.exists():
        with Image.open(cached) as cim:
            rgb = np.asarray(cim.convert("RGB"), dtype=np.uint8)
        # Approximate padding pixels matching PAD_COLOR_RGB along borders.
        diff = np.abs(rgb.astype(np.int16) - np.array(PAD_COLOR_RGB, dtype=np.int16))
        is_pad = np.all(diff <= 1, axis=2)
        return rgb, (~is_pad)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with Image.open(image_path) as img:
            from PIL import ImageOps

            upright = ImageOps.exif_transpose(img).convert("RGB")
            geom = compute_resize_and_padding(
                upright.width, upright.height, target_size=target_size
            )
            canvas = preprocess_pil_to_canvas(upright, target_size=target_size)
            rgb = np.asarray(canvas, dtype=np.uint8)

    valid = np.zeros((target_size, target_size), dtype=bool)
    valid[
        geom["pad_top"] : geom["pad_top"] + geom["resized_height"],
        geom["pad_left"] : geom["pad_left"] + geom["resized_width"],
    ] = True
    return rgb, valid


def generate_mask_hsv_lab(
    canvas_rgb: np.ndarray,
    valid_mask: np.ndarray,
    kernel_size: int = 5,
    lab_a_thresh: int = 128,
    sat_min: int = 35,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Segment candidate disease lesions using HSV/LAB color + local texture."""
    hsv = cv2.cvtColor(canvas_rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(canvas_rgb, cv2.COLOR_RGB2LAB)
    gray = cv2.cvtColor(canvas_rgb, cv2.COLOR_RGB2GRAY)

    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    a_ch, b_ch = lab[:, :, 1], lab[:, :, 2]

    # Rust/chlorosis/necrosis cues: warm hues (yellow/orange/brown), elevated a*, or dark spots.
    warm_lesion = ((h <= 32) | (h >= 165)) & (s >= sat_min) & (v >= 35)
    red_shift = (a_ch >= lab_a_thresh) & (b_ch >= 120)
    powdery_bright = (s <= 45) & (v >= 185)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    textured_lesion = (lap >= np.percentile(lap[valid_mask], 70) if np.any(valid_mask) else False) & (
        (a_ch >= 124) | (v <= 85)
    )

    raw_mask = (warm_lesion | red_shift | powdery_bright | textured_lesion) & valid_mask
    mask_u8 = raw_mask.astype(np.uint8) * 255
    k = max(3, int(kernel_size) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    cleaned = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
    binary = ((cleaned > 127) & valid_mask).astype(np.uint8) * 255
    return binary, {"kernel_size": k, "lab_a_thresh": lab_a_thresh, "sat_min": sat_min}


def generate_mask_otsu_morphology(
    canvas_rgb: np.ndarray,
    valid_mask: np.ndarray,
    blur_ksize: int = 5,
    morph_ksize: int = 5,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Segment candidate diseased tissue using Excess-Red/LAB-a Otsu thresholding."""
    lab = cv2.cvtColor(canvas_rgb, cv2.COLOR_RGB2LAB)
    # High LAB a* (red/brown vs green) + inverse green dominance highlights lesions on leaves.
    r = canvas_rgb[:, :, 0].astype(np.float32)
    g = canvas_rgb[:, :, 1].astype(np.float32)
    b = canvas_rgb[:, :, 2].astype(np.float32)
    exr = 1.4 * r - g - 0.2 * b
    score = np.clip(exr + (lab[:, :, 1].astype(np.float32) - 128.0) * 1.5 + 128.0, 0, 255).astype(
        np.uint8
    )

    bk = max(3, int(blur_ksize) | 1)
    blurred = cv2.GaussianBlur(score, (bk, bk), 0)
    valid_vals = blurred[valid_mask]
    if valid_vals.size == 0 or int(valid_vals.max()) == int(valid_vals.min()):
        return np.zeros_like(blurred, dtype=np.uint8), {
            "blur_ksize": bk,
            "morph_ksize": morph_ksize,
            "otsu_thresh": 0.0,
        }

    thresh_val, _ = cv2.threshold(
        valid_vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    raw = ((blurred >= thresh_val) & valid_mask).astype(np.uint8) * 255
    mk = max(3, int(morph_ksize) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk, mk))
    cleaned = cv2.morphologyEx(raw, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
    binary = ((cleaned > 127) & valid_mask).astype(np.uint8) * 255
    return binary, {
        "blur_ksize": bk,
        "morph_ksize": mk,
        "otsu_thresh": round(float(thresh_val), 2),
    }


def generate_mask_grabcut(
    canvas_rgb: np.ndarray,
    valid_mask: np.ndarray,
    iter_count: int = 3,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run GrabCut seeded from chromatic lesion priors within valid non-padded region."""
    hsv_mask, _ = generate_mask_hsv_lab(canvas_rgb, valid_mask)
    fg_pixels = int(np.sum(hsv_mask > 0))
    total_valid = int(np.sum(valid_mask))

    if fg_pixels < 16 or fg_pixels > int(0.95 * max(1, total_valid)):
        return hsv_mask, {"iter_count": iter_count, "fallback_used": True}

    gc_mask = np.full(canvas_rgb.shape[:2], cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[~valid_mask] = cv2.GC_BGD
    gc_mask[hsv_mask > 0] = cv2.GC_PR_FGD

    # Mark eroded core of chromatic seed as definite foreground
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    eroded = cv2.erode(hsv_mask, kernel, iterations=1)
    if np.any(eroded > 0):
        gc_mask[eroded > 0] = cv2.GC_FGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    bgr = cv2.cvtColor(canvas_rgb, cv2.COLOR_RGB2BGR)
    try:
        cv2.grabCut(
            bgr,
            gc_mask,
            None,
            bgd_model,
            fgd_model,
            max(1, iter_count),
            cv2.GC_INIT_WITH_MASK,
        )
        out = np.where(
            ((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)) & valid_mask,
            255,
            0,
        ).astype(np.uint8)
        return out, {"iter_count": iter_count, "fallback_used": False}
    except cv2.error:
        return hsv_mask, {"iter_count": iter_count, "fallback_used": True}


ALGORITHMS = {
    "hsv_lab_color_texture": generate_mask_hsv_lab,
    "otsu_morphology": generate_mask_otsu_morphology,
    "grabcut": generate_mask_grabcut,
}


def render_mask_overlay(
    canvas_rgb: np.ndarray,
    binary_mask_u8: np.ndarray,
    color_rgb: tuple[int, int, int] = (239, 68, 68),
    alpha: float = 0.48,
) -> np.ndarray:
    """Blend binary lesion mask onto RGB canvas for visual inspection."""
    out = canvas_rgb.astype(np.float32).copy()
    fg = binary_mask_u8 > 127
    tint = np.array(color_rgb, dtype=np.float32)
    out[fg] = (1.0 - alpha) * out[fg] + alpha * tint
    return np.clip(out, 0, 255).astype(np.uint8)


def compute_mask_metrics(binary_mask_u8: np.ndarray) -> dict[str, Any]:
    """Compute dimensions, foreground/background pixel counts, and foreground percentage."""
    fg = int(np.sum(binary_mask_u8 > 127))
    total = int(binary_mask_u8.size)
    bg = total - fg
    return {
        "height": int(binary_mask_u8.shape[0]),
        "width": int(binary_mask_u8.shape[1]),
        "foreground_pixels": fg,
        "background_pixels": bg,
        "foreground_percentage": round((fg / total) * 100.0, 2) if total else 0.0,
    }


def compare_algorithms_on_image(
    image_path: Path,
    image_id: str,
    processed_dir: Path = PROCESSED_DATA_DIR,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run all three segmentation mask candidates on one image and measure timings/stats."""
    p = params or {}
    canvas_rgb, valid_mask = _load_canvas_and_pad_mask(
        image_path, image_id=image_id, processed_dir=processed_dir
    )

    algo_results: dict[str, Any] = {}
    for key, fn in ALGORITHMS.items():
        t0 = time.perf_counter()
        if key == "hsv_lab_color_texture":
            mask_u8, used_params = fn(
                canvas_rgb,
                valid_mask,
                kernel_size=int(p.get("kernel_size", 5)),
                lab_a_thresh=int(p.get("lab_a_thresh", 128)),
                sat_min=int(p.get("sat_min", 35)),
            )
        elif key == "otsu_morphology":
            mask_u8, used_params = fn(
                canvas_rgb,
                valid_mask,
                blur_ksize=int(p.get("blur_ksize", 5)),
                morph_ksize=int(p.get("morph_ksize", 5)),
            )
        else:
            mask_u8, used_params = fn(
                canvas_rgb, valid_mask, iter_count=int(p.get("grabcut_iters", 3))
            )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        overlay_rgb = render_mask_overlay(canvas_rgb, mask_u8)
        algo_results[key] = {
            "algorithm_key": key,
            "parameters": used_params,
            "execution_ms": elapsed_ms,
            "metrics": compute_mask_metrics(mask_u8),
            "mask_u8": mask_u8,
            "overlay_rgb": overlay_rgb,
        }

    return {
        "image_id": image_id,
        "canvas_rgb": canvas_rgb,
        "algorithms": algo_results,
    }


def _safe_slug(image_id: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in image_id)


def run_segmentation_research(
    train_manifest_path: Path = MANIFESTS_DIR / "train_manifest.csv",
    masks_dir: Path = SEGMENTATION_MASKS_DIR,
    reports_dir: Path = REPORTS_DIR,
    experiments_dir: Path = EXPERIMENTS_DIR,
    project_root: Path = PROJECT_ROOT,
    processed_dir: Path = PROCESSED_DATA_DIR,
    samples_per_class: int = 20,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Generate unverified candidate masks on ~20 train images/class for visual inspection."""
    if not train_manifest_path.exists():
        raise FileNotFoundError(
            f"Train manifest not found at {train_manifest_path}. Run splitting first."
        )

    masks_dir.mkdir(parents=True, exist_ok=True)
    candidates_dir = masks_dir / "candidates"
    overlays_dir = masks_dir / "overlays"
    verified_dir = masks_dir / "verified"
    candidates_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir.mkdir(parents=True, exist_ok=True)
    verified_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    tracker = ExperimentTracker(base_dir=experiments_dir)
    exp = tracker.create_experiment(
        stage="segmentation_research",
        dataset_version="train_split_v1",
        config={"samples_per_class": samples_per_class, "seed": seed},
    )

    try:
        train_df = pd.read_csv(train_manifest_path)
        sampled_frames: list[pd.DataFrame] = []
        for cls_name in sorted(train_df["class_folder"].unique()):
            cls_df = train_df[train_df["class_folder"] == cls_name]
            n = min(samples_per_class, len(cls_df))
            sampled_frames.append(cls_df.sample(n=n, random_state=seed))
        sample_df = pd.concat(sampled_frames, ignore_index=True)

        mask_manifest_path = masks_dir / "mask_manifest.csv"
        existing_verified: dict[str, dict[str, Any]] = {}
        if mask_manifest_path.exists():
            prev = pd.read_csv(mask_manifest_path)
            for r in prev.to_dict(orient="records"):
                if str(r.get("mask_status")) == "verified":
                    existing_verified[str(r["image_id"])] = r

        manifest_rows: list[dict[str, Any]] = []
        algo_timings: dict[str, list[float]] = {k: [] for k in ALGORITHMS}
        algo_fg_pcts: dict[str, list[float]] = {k: [] for k in ALGORITHMS}

        for row in sample_df.to_dict(orient="records"):
            img_id = str(row["image_id"])
            cls_folder = str(row["class_folder"])
            src_path = project_root / str(row["rel_path"])
            slug = _safe_slug(img_id)

            comp = compare_algorithms_on_image(
                src_path, image_id=img_id, processed_dir=processed_dir
            )

            # Save side-by-side triplet (Original | HSV/LAB | Otsu | GrabCut overlays)
            canvas_rgb = comp["canvas_rgb"]
            triplet_panels = [canvas_rgb]
            for algo_key in ALGORITHMS:
                ares = comp["algorithms"][algo_key]
                algo_timings[algo_key].append(ares["execution_ms"])
                algo_fg_pcts[algo_key].append(ares["metrics"]["foreground_percentage"])

                cand_path = candidates_dir / algo_key / f"{slug}.png"
                cand_path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(ares["mask_u8"], mode="L").save(cand_path, format="PNG")
                triplet_panels.append(ares["overlay_rgb"])

            panel_strip = np.concatenate(triplet_panels, axis=1)
            strip_path = overlays_dir / f"{slug}_comparison.png"
            Image.fromarray(panel_strip, mode="RGB").save(strip_path, format="PNG")

            # Preserve any existing human-verified record untouched!
            if img_id in existing_verified:
                manifest_rows.append(existing_verified[img_id])
                continue

            # Healthy note: do NOT auto-verify; leave explicitly unverified until reviewed.
            default_algo = "hsv_lab_color_texture"
            cand_rel = str(
                (candidates_dir / default_algo / f"{slug}.png").relative_to(project_root)
            )
            manifest_rows.append(
                {
                    "image_id": img_id,
                    "rel_path": str(row["rel_path"]),
                    "class_folder": cls_folder,
                    "class_display": str(row.get("class_display", cls_folder)),
                    "split": str(row.get("split", "train")),
                    "recommended_algorithm": default_algo,
                    "candidate_mask_path": cand_rel,
                    "comparison_strip_path": str(strip_path.relative_to(project_root)),
                    "verified_mask_path": "",
                    "mask_status": "unverified_generated",
                    "mask_verified": False,
                    "foreground_pct_hsv_lab": comp["algorithms"]["hsv_lab_color_texture"]["metrics"]["foreground_percentage"],
                    "foreground_pct_otsu": comp["algorithms"]["otsu_morphology"]["metrics"]["foreground_percentage"],
                    "foreground_pct_grabcut": comp["algorithms"]["grabcut"]["metrics"]["foreground_percentage"],
                    "notes": "Automatically generated candidate mask; NOT verified ground truth.",
                }
            )

        out_df = pd.DataFrame(manifest_rows)
        out_df.to_csv(mask_manifest_path, index=False)

        algo_summary = {
            k: {
                "mean_execution_ms": round(sum(algo_timings[k]) / len(algo_timings[k]), 2)
                if algo_timings[k]
                else 0.0,
                "mean_foreground_pct": round(sum(algo_fg_pcts[k]) / len(algo_fg_pcts[k]), 2)
                if algo_fg_pcts[k]
                else 0.0,
            }
            for k in ALGORITHMS
        }

        healthy_fg = out_df[out_df["class_folder"] == "Healthy"][
            "foreground_pct_hsv_lab"
        ].mean()
        diseased_fg = out_df[out_df["class_folder"] != "Healthy"][
            "foreground_pct_hsv_lab"
        ].mean()

        summary: dict[str, Any] = {
            "experiment_id": exp.experiment_id,
            "total_sampled": len(out_df),
            "samples_per_class_target": samples_per_class,
            "classes_covered": int(out_df["class_folder"].nunique()),
            "verified_count": int((out_df["mask_status"] == "verified").sum()),
            "unverified_generated_count": int(
                (out_df["mask_status"] == "unverified_generated").sum()
            ),
            "rejected_count": int((out_df["mask_status"] == "rejected").sum()),
            "algorithm_summary": algo_summary,
            "healthy_mean_fg_pct_unverified": round(float(healthy_fg), 2)
            if pd.notna(healthy_fg)
            else 0.0,
            "diseased_mean_fg_pct_unverified": round(float(diseased_fg), 2)
            if pd.notna(diseased_fg)
            else 0.0,
            "artifacts": {
                "mask_manifest_csv": str(mask_manifest_path.relative_to(project_root)),
                "methodology_md": "reports/segmentation_methodology.md",
            },
        }

        write_json_atomic(reports_dir / "segmentation_research_summary.json", summary)
        (reports_dir / "segmentation_methodology.md").write_text(
            _build_methodology_markdown(summary), encoding="utf-8"
        )

        tracker.complete_experiment(
            exp.experiment_id,
            results={
                "total_sampled": summary["total_sampled"],
                "classes_covered": summary["classes_covered"],
                "verified_count": summary["verified_count"],
                "algorithm_summary": algo_summary,
            },
        )
        return summary
    except Exception as exc:
        tracker.fail_experiment(exp.experiment_id, str(exc))
        raise


def _build_methodology_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Segmentation Mask Generation Research & Weak-Supervision Methodology",
        "",
        "## Empirical Summary on Representative Train Subset",
        "",
        f"- **Sampled Images:** {summary['total_sampled']} (~{summary['samples_per_class_target']} per class across {summary['classes_covered']} classes; test split untouched)",
        f"- **Verified Ground-Truth Masks:** {summary['verified_count']}",
        f"- **Unverified Candidate Masks:** {summary['unverified_generated_count']}",
        f"- **Unverified Healthy Mean Foreground % (HSV/LAB):** {summary['healthy_mean_fg_pct_unverified']}% (demonstrates why unverified heuristics must NOT be treated as ground truth — healthy leaves can trigger false positives from soil/shadows/specular highlights)",
        f"- **Unverified Diseased Mean Foreground % (HSV/LAB):** {summary['diseased_mean_fg_pct_unverified']}%",
        "",
        "## Algorithm Comparison",
        "",
        "| Algorithm | Mean Latency (ms) | Mean Foreground % | Characteristics |",
        "| --- | ---: | ---: | --- |",
    ]
    notes = {
        "hsv_lab_color_texture": "Fast color/texture lesion detector; sensitive to brownish backgrounds or dry healthy tips without leaf isolation.",
        "otsu_morphology": "Adaptive excess-red/LAB-a thresholding; struggles when image contrast is low or healthy leaf occupies entire frame.",
        "grabcut": "Refines boundary coherence around HSV/LAB priors, ~5-10x slower; inherits prior bias if background resembles lesion hues.",
    }
    for key, stats in summary["algorithm_summary"].items():
        lines.append(
            f"| `{key}` | {stats['mean_execution_ms']} | {stats['mean_foreground_pct']}% | {notes.get(key, '')} |"
        )

    lines.extend(
        [
            "",
            "## SAM / SAM2 Feasibility & Limitations",
            "",
            "- **Feasibility on Hardware:** With 4 GB VRAM (RTX A500), SAM-ViT-B / SAM2-tiny can run inference on single images when prompted with interactive points/boxes, but unprompted automatic mask generation segments entire leaves, stalks, and soil patches rather than specifically diseased lesions.",
            "- **Strict Training Supervision Policy:**",
            "  1. Generated heuristic masks are stored strictly as `unverified_generated` (`mask_verified=False`).",
            "  2. Missing segmentation masks are NEVER treated as empty masks (`has_mask=False`).",
            "  3. Classification loss runs on all images; segmentation loss is masked strictly to samples with `mask_verified=True`.",
            "  4. Healthy images receive empty all-zero masks ONLY when explicitly verified/adopted via the Segmentation Lab.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run segmentation mask research on train subset.")
    parser.add_argument("--samples-per-class", type=int, default=20)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    summary = run_segmentation_research(
        samples_per_class=args.samples_per_class, seed=args.seed
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
