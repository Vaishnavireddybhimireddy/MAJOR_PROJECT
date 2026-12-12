"""Configurable CPU/GPU training loop with differential LR, checkpoint resume, and smoke test."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from src.config import (
    CHECKPOINTS_DIR,
    DEFAULT_SEED,
    EXPERIMENTS_DIR,
    MANIFESTS_DIR,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    SEGMENTATION_MASKS_DIR,
    resolve_device,
)
from src.data.dataset import compute_class_weights, create_dataloader
from src.models.multitask_model import build_model, summarize_model_parameters
from src.training.checkpoint import load_checkpoint, save_checkpoint
from src.training.losses import MultiTaskLoss
from src.training.metrics import (
    SegmentationMetricAccumulator,
    compute_classification_metrics,
)
from src.utils.experiments import ExperimentTracker, write_json_atomic
from src.utils.reproducibility import set_seed


@dataclass
class TrainConfig:
    arch_key: str = "multitask_unet"
    epochs: int = 10
    batch_size: int = 8
    num_workers: int = 2
    lr: float = 3e-4
    encoder_lr: float = 1e-4
    weight_decay: float = 1e-4
    freeze_encoder_epochs: int = 2
    patience: int = 5
    seg_loss_type: str = "bce_dice"
    lambda_seg: float = 1.0
    pretrained: bool = True
    use_weighted_ce: bool = True
    use_amp: bool = True
    device_preference: str = "auto"
    seed: int = DEFAULT_SEED
    smoke_test: bool = False
    smoke_train_limit: int = 32
    smoke_val_limit: int = 16
    resume_from: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def attach_verified_masks(
    split_df: pd.DataFrame, mask_manifest_path: Path
) -> pd.DataFrame:
    """Attach ONLY manually verified masks (`mask_verified=True`) to a split DataFrame."""
    df = split_df.copy()
    df["mask_verified"] = False
    df["mask_path"] = ""
    if not mask_manifest_path.exists():
        return df

    m_df = pd.read_csv(
        mask_manifest_path,
        dtype={"verified_mask_path": "object"},
    )
    if m_df.empty or "mask_verified" not in m_df.columns:
        return df

    verified = m_df[m_df["mask_verified"] == True]  # noqa: E712
    if verified.empty:
        return df

    v_map = {
        str(r["image_id"]): str(r["verified_mask_path"])
        for r in verified.to_dict(orient="records")
        if isinstance(r.get("verified_mask_path"), str) and r.get("verified_mask_path")
    }
    for idx, img_id in enumerate(df["image_id"].astype(str)):
        if img_id in v_map:
            df.at[idx, "mask_verified"] = True
            df.at[idx, "mask_path"] = v_map[img_id]
    return df


def _build_optimizer(model: torch.nn.Module, cfg: TrainConfig) -> AdamW:
    """Construct AdamW with differential learning rate between encoder and heads."""
    encoder_params = []
    head_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("encoder.stage_"):
            encoder_params.append(param)
        else:
            head_params.append(param)

    groups = []
    if encoder_params:
        groups.append({"params": encoder_params, "lr": cfg.encoder_lr})
    if head_params:
        groups.append({"params": head_params, "lr": cfg.lr})
    if not groups:
        groups.append({"params": [p for p in model.parameters() if p.requires_grad], "lr": cfg.lr})
    return AdamW(groups, weight_decay=cfg.weight_decay)


def _run_one_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: MultiTaskLoss,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler | None,
    amp_enabled: bool,
) -> dict[str, Any]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss_sum = 0.0
    cls_loss_sum = 0.0
    seg_loss_sum = 0.0
    seg_batches = 0
    sample_count = 0
    y_true: list[int] = []
    y_pred: list[int] = []
    seg_acc = SegmentationMetricAccumulator()

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for batch in loader:
            images = batch["image"].to(device, non_blocking=(device.type == "cuda"))
            labels = batch["label"].to(device, non_blocking=(device.type == "cuda"))
            masks = batch["mask"].to(device, non_blocking=(device.type == "cuda"))
            has_mask = batch["has_mask"].to(device, non_blocking=(device.type == "cuda"))

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                out = model(images)
                loss_dict = criterion(
                    cls_logits=out["logits"],
                    labels=labels,
                    seg_logits=out.get("seg_logits"),
                    masks=masks,
                    has_mask=has_mask,
                )

            if is_train:
                loss = loss_dict["total_loss"]
                if scaler is not None and amp_enabled:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            bs = int(labels.shape[0])
            sample_count += bs
            total_loss_sum += float(loss_dict["total_loss"].item()) * bs
            cls_loss_sum += float(loss_dict["cls_loss"].item()) * bs
            if loss_dict["seg_sample_count"] > 0:
                seg_loss_sum += float(loss_dict["seg_loss"].item())
                seg_batches += 1

            preds = torch.argmax(out["logits"], dim=1)
            y_true.extend(labels.detach().cpu().tolist())
            y_pred.extend(preds.detach().cpu().tolist())
            seg_acc.update(out.get("seg_logits"), masks, has_mask)

    cls_metrics = compute_classification_metrics(y_true, y_pred)
    seg_metrics = seg_acc.compute()
    return {
        "samples": sample_count,
        "loss": round(total_loss_sum / max(1, sample_count), 5),
        "cls_loss": round(cls_loss_sum / max(1, sample_count), 5),
        "seg_loss": round(seg_loss_sum / seg_batches, 5) if seg_batches > 0 else 0.0,
        "classification": cls_metrics,
        "segmentation": seg_metrics,
    }


def train_model(
    cfg: TrainConfig,
    manifests_dir: Path = MANIFESTS_DIR,
    masks_dir: Path = SEGMENTATION_MASKS_DIR,
    checkpoints_dir: Path = CHECKPOINTS_DIR,
    experiments_dir: Path = EXPERIMENTS_DIR,
    project_root: Path = PROJECT_ROOT,
    processed_dir: Path | None = PROCESSED_DATA_DIR,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Train and validate a model using ONLY train and val manifests (test untouched)."""
    set_seed(cfg.seed)
    device = resolve_device(cfg.device_preference)
    amp_enabled = bool(cfg.use_amp and device.type == "cuda")

    train_manifest = manifests_dir / "train_manifest.csv"
    val_manifest = manifests_dir / "val_manifest.csv"
    if not train_manifest.exists() or not val_manifest.exists():
        raise FileNotFoundError("Train/val manifests missing. Run dataset splitting first.")

    mask_manifest = masks_dir / "mask_manifest.csv"
    train_df = attach_verified_masks(pd.read_csv(train_manifest), mask_manifest)
    val_df = attach_verified_masks(pd.read_csv(val_manifest), mask_manifest)

    train_loader = create_dataloader(
        train_df,
        split="train",
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        smoke_test_limit=cfg.smoke_train_limit if cfg.smoke_test else None,
        project_root=project_root,
        processed_dir=processed_dir,
    )
    val_loader = create_dataloader(
        val_df,
        split="val",
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        smoke_test_limit=cfg.smoke_val_limit if cfg.smoke_test else None,
        project_root=project_root,
        processed_dir=processed_dir,
    )

    tracker = ExperimentTracker(base_dir=experiments_dir)
    exp = tracker.create_experiment(
        stage="model_training",
        dataset_version="split_v1_smoke" if cfg.smoke_test else "split_v1",
        model_architecture=cfg.arch_key,
        config=cfg.to_dict(),
        hyperparameters={
            "batch_size": cfg.batch_size,
            "lr": cfg.lr,
            "encoder_lr": cfg.encoder_lr,
            "weight_decay": cfg.weight_decay,
            "epochs": cfg.epochs,
            "lambda_seg": cfg.lambda_seg,
            "seg_loss_type": cfg.seg_loss_type,
        },
    )

    exp_ckpt_dir = checkpoints_dir / exp.experiment_id
    exp_ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = exp_ckpt_dir / "best_checkpoint.pt"
    latest_ckpt_path = exp_ckpt_dir / "latest_checkpoint.pt"
    history_path = exp_ckpt_dir / "history.json"

    try:
        model = build_model(cfg.arch_key, pretrained=cfg.pretrained).to(device)
        if cfg.freeze_encoder_epochs > 0 and hasattr(model, "freeze_encoder"):
            model.freeze_encoder()

        class_weights_tensor = None
        if cfg.use_weighted_ce:
            cw_info = compute_class_weights(train_df)
            class_weights_tensor = torch.tensor(
                cw_info["weight_tensor_values"], dtype=torch.float32, device=device
            )

        criterion = MultiTaskLoss(
            class_weights=class_weights_tensor,
            seg_loss_type=cfg.seg_loss_type,
            lambda_seg=cfg.lambda_seg,
        )
        optimizer = _build_optimizer(model, cfg)
        scheduler = ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=2
        )
        scaler = torch.amp.GradScaler("cuda") if amp_enabled else None

        start_epoch = 1
        best_val_f1 = -1.0
        history: list[dict[str, Any]] = []
        epochs_without_improve = 0

        if cfg.resume_from:
            resume_path = Path(cfg.resume_from)
            payload = load_checkpoint(
                resume_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                map_location=device,
            )
            start_epoch = int(payload["epoch"]) + 1
            best_val_f1 = float(payload.get("best_val_f1", -1.0))
            history = list(payload.get("history", []))

        t_train_start = time.perf_counter()
        for epoch in range(start_epoch, cfg.epochs + 1):
            t_ep = time.perf_counter()
            if (
                cfg.freeze_encoder_epochs > 0
                and epoch == cfg.freeze_encoder_epochs + 1
                and hasattr(model, "unfreeze_encoder")
            ):
                model.unfreeze_encoder()
                optimizer = _build_optimizer(model, cfg)
                scheduler = ReduceLROnPlateau(
                    optimizer, mode="max", factor=0.5, patience=2
                )

            tr_res = _run_one_epoch(
                model, train_loader, criterion, device, optimizer, scaler, amp_enabled
            )
            va_res = _run_one_epoch(
                model, val_loader, criterion, device, None, None, amp_enabled
            )

            val_f1 = float(va_res["classification"]["macro_f1"])
            scheduler.step(val_f1)
            current_lrs = [round(g["lr"], 8) for g in optimizer.param_groups]

            epoch_record = {
                "epoch": epoch,
                "duration_seconds": round(time.perf_counter() - t_ep, 2),
                "learning_rates": current_lrs,
                "encoder_frozen": bool(epoch <= cfg.freeze_encoder_epochs),
                "train_loss": tr_res["loss"],
                "val_loss": va_res["loss"],
                "train_acc": tr_res["classification"]["accuracy"],
                "val_acc": va_res["classification"]["accuracy"],
                "train_macro_f1": tr_res["classification"]["macro_f1"],
                "val_macro_f1": val_f1,
                "val_macro_precision": va_res["classification"]["macro_precision"],
                "val_macro_recall": va_res["classification"]["macro_recall"],
                "val_weighted_f1": va_res["classification"]["weighted_f1"],
                "val_seg_dice": va_res["segmentation"]["dice"],
                "val_seg_iou": va_res["segmentation"]["iou"],
                "val_evaluated_masks": va_res["segmentation"]["evaluated_masks"],
                "val_per_class": va_res["classification"]["per_class"],
                "val_confusion_matrix": va_res["classification"]["confusion_matrix"],
            }
            history.append(epoch_record)
            write_json_atomic(history_path, {"history": history})

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                epochs_without_improve = 0
                save_checkpoint(
                    best_ckpt_path,
                    epoch=epoch,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    best_val_f1=best_val_f1,
                    history=history,
                    config=cfg.to_dict(),
                )
            else:
                epochs_without_improve += 1

            save_checkpoint(
                latest_ckpt_path,
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                best_val_f1=best_val_f1,
                history=history,
                config=cfg.to_dict(),
            )

            if progress_callback is not None:
                progress_callback(epoch_record)

            if epochs_without_improve >= cfg.patience:
                break

        total_duration = round(time.perf_counter() - t_train_start, 2)
        summary = {
            "experiment_id": exp.experiment_id,
            "arch_key": cfg.arch_key,
            "device": str(device),
            "amp_enabled": amp_enabled,
            "smoke_test": cfg.smoke_test,
            "epochs_completed": len(history),
            "best_val_macro_f1": best_val_f1,
            "final_val_acc": history[-1]["val_acc"] if history else 0.0,
            "total_duration_seconds": total_duration,
            "model_params": summarize_model_parameters(model),
            "best_checkpoint": str(best_ckpt_path.relative_to(project_root)),
            "latest_checkpoint": str(latest_ckpt_path.relative_to(project_root)),
            "history_path": str(history_path.relative_to(project_root)),
            "history": history,
        }

        tracker.complete_experiment(
            exp.experiment_id,
            results={
                "epochs_completed": summary["epochs_completed"],
                "best_val_macro_f1": summary["best_val_macro_f1"],
                "final_val_acc": summary["final_val_acc"],
                "device": str(device),
                "smoke_test": cfg.smoke_test,
            },
            checkpoint_refs=[summary["best_checkpoint"], summary["latest_checkpoint"]],
        )
        return summary
    except Exception as exc:
        tracker.fail_experiment(exp.experiment_id, str(exc))
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Train wheat disease model.")
    parser.add_argument("--arch", default="multitask_unet")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--encoder-lr", type=float, default=1e-4)
    parser.add_argument("--freeze-epochs", type=int, default=1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    cfg = TrainConfig(
        arch_key=args.arch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.workers,
        lr=args.lr,
        encoder_lr=args.encoder_lr,
        freeze_encoder_epochs=args.freeze_epochs,
        device_preference=args.device,
        smoke_test=args.smoke_test,
        pretrained=not args.no_pretrained,
        resume_from=args.resume,
    )
    res = train_model(cfg)
    print(json.dumps({k: v for k, v in res.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
