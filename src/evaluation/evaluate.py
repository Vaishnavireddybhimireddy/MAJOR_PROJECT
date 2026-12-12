"""Independent classification & segmentation evaluation for saved checkpoints."""

from __future__ import annotations

import argparse
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from src.config import (
    EXPERIMENTS_DIR,
    MANIFESTS_DIR,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    SEGMENTATION_MASKS_DIR,
    resolve_device,
)
from src.data.dataset import create_dataloader
from src.evaluation.visualization import (
    save_confusion_matrix_plot,
    save_per_class_f1_plot,
)
from src.models.multitask_model import build_model, summarize_model_parameters
from src.training.checkpoint import load_checkpoint
from src.training.metrics import (
    SegmentationMetricAccumulator,
    compute_classification_metrics,
)
from src.training.train import attach_verified_masks
from src.utils.experiments import ExperimentTracker, write_json_atomic


def check_checkpoint_segmentation_supervision(payload: dict[str, Any]) -> bool:
    """Return True only if checkpoint was trained on verified segmentation targets."""
    history = payload.get("history") or []
    cfg = payload.get("config") or {}
    arch = str(cfg.get("arch_key", ""))
    if arch != "multitask_unet":
        return False
    return any(int(ep.get("val_evaluated_masks") or 0) > 0 for ep in history)


def evaluate_checkpoint(
    checkpoint_path: Path,
    split: str = "val",
    batch_size: int = 8,
    num_workers: int = 2,
    device_preference: str = "auto",
    smoke_test_limit: int | None = None,
    manifests_dir: Path = MANIFESTS_DIR,
    masks_dir: Path = SEGMENTATION_MASKS_DIR,
    reports_dir: Path = REPORTS_DIR,
    experiments_dir: Path = EXPERIMENTS_DIR,
    project_root: Path = PROJECT_ROOT,
    processed_dir: Path | None = PROCESSED_DATA_DIR,
) -> dict[str, Any]:
    """Evaluate a saved checkpoint on val or test split and export plots/reports."""
    if split not in {"val", "test"}:
        raise ValueError(f"Evaluation split must be 'val' or 'test', got {split!r}")

    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    manifest_file = manifests_dir / f"{split}_manifest.csv"
    if not manifest_file.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_file}")

    device = resolve_device(device_preference)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_cfg = payload.get("config") or {}
    arch_key = str(ckpt_cfg.get("arch_key", "multitask_unet"))
    seg_supervised = check_checkpoint_segmentation_supervision(payload)

    tracker = ExperimentTracker(base_dir=experiments_dir)
    exp = tracker.create_experiment(
        stage="model_evaluation",
        dataset_version=f"{split}_split",
        model_architecture=arch_key,
        config={
            "checkpoint_path": str(ckpt_path),
            "split": split,
            "batch_size": batch_size,
            "smoke_test_limit": smoke_test_limit,
        },
    )

    try:
        model = build_model(arch_key, pretrained=False).to(device)
        load_checkpoint(ckpt_path, model=model, map_location=device)
        model.eval()

        split_df = attach_verified_masks(
            pd.read_csv(manifest_file), masks_dir / "mask_manifest.csv"
        )
        loader = create_dataloader(
            split_df,
            split=split,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            smoke_test_limit=smoke_test_limit,
            augment=False,
            project_root=project_root,
            processed_dir=processed_dir,
        )

        y_true: list[int] = []
        y_pred: list[int] = []
        seg_acc = SegmentationMetricAccumulator()

        with torch.no_grad():
            for batch in loader:
                images = batch["image"].to(device, non_blocking=(device.type == "cuda"))
                labels = batch["label"]
                masks = batch["mask"].to(device, non_blocking=(device.type == "cuda"))
                has_mask = batch["has_mask"].to(device, non_blocking=(device.type == "cuda"))

                out = model(images)
                preds = torch.argmax(out["logits"], dim=1).cpu().tolist()
                y_true.extend(labels.tolist())
                y_pred.extend(preds)
                if seg_supervised:
                    seg_acc.update(out.get("seg_logits"), masks, has_mask)

        cls_metrics = compute_classification_metrics(y_true, y_pred)
        seg_metrics = seg_acc.compute() if seg_supervised else {
            "evaluated_masks": 0,
            "dice": None,
            "iou": None,
            "precision": None,
            "recall": None,
            "note": "Model was not trained with verified segmentation supervision.",
        }

        eval_id = f"eval_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        eval_dir = reports_dir / "evaluations" / eval_id
        eval_dir.mkdir(parents=True, exist_ok=True)

        cm_path = save_confusion_matrix_plot(
            cls_metrics["confusion_matrix"],
            eval_dir / "confusion_matrix.png",
            title=f"{arch_key} ({split} split)",
        )
        f1_path = save_per_class_f1_plot(
            cls_metrics["per_class"],
            eval_dir / "per_class_f1.png",
            title=f"{arch_key} Per-Class Metrics ({split} split)",
        )

        report = {
            "eval_id": eval_id,
            "experiment_id": exp.experiment_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "checkpoint_path": str(ckpt_path),
            "arch_key": arch_key,
            "split": split,
            "samples_evaluated": len(y_true),
            "device": str(device),
            "segmentation_supervised": seg_supervised,
            "model_params": summarize_model_parameters(model),
            "classification": cls_metrics,
            "segmentation": seg_metrics,
            "plots": {
                "confusion_matrix": f"/api/evaluation/artifacts/{eval_id}/{cm_path.name}",
                "per_class_f1": f"/api/evaluation/artifacts/{eval_id}/{f1_path.name}",
            },
        }
        write_json_atomic(eval_dir / "evaluation_report.json", report)

        tracker.complete_experiment(
            exp.experiment_id,
            results={
                "eval_id": eval_id,
                "split": split,
                "samples_evaluated": len(y_true),
                "accuracy": cls_metrics["accuracy"],
                "macro_f1": cls_metrics["macro_f1"],
                "weighted_f1": cls_metrics["weighted_f1"],
                "seg_dice": seg_metrics.get("dice"),
            },
            checkpoint_refs=[str(ckpt_path)],
        )
        return report
    except Exception as exc:
        tracker.fail_experiment(exp.experiment_id, str(exc))
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved wheat disease checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--smoke-limit", type=int, default=None)
    args = parser.parse_args()

    res = evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        split=args.split,
        batch_size=args.batch_size,
        num_workers=args.workers,
        device_preference=args.device,
        smoke_test_limit=args.smoke_limit,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
