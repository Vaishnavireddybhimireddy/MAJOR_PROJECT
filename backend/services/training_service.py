"""Background training & evaluation orchestration with live history & checkpoint listing."""

from __future__ import annotations

import json
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from src.config import (
    CHECKPOINTS_DIR,
    EXPERIMENTS_DIR,
    MANIFESTS_DIR,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    SEGMENTATION_MASKS_DIR,
)
from src.evaluation.evaluate import (
    check_checkpoint_segmentation_supervision,
    evaluate_checkpoint,
)
from src.training.train import TrainConfig, train_model


class TrainingAndEvaluationService:
    """Manages training runs, live epoch progress, and saved evaluation reports."""

    def __init__(
        self,
        project_root: Path = PROJECT_ROOT,
        manifests_dir: Path = MANIFESTS_DIR,
        masks_dir: Path = SEGMENTATION_MASKS_DIR,
        checkpoints_dir: Path = CHECKPOINTS_DIR,
        reports_dir: Path = REPORTS_DIR,
        experiments_dir: Path = EXPERIMENTS_DIR,
        processed_dir: Path | None = PROCESSED_DATA_DIR,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.manifests_dir = Path(manifests_dir)
        self.masks_dir = Path(masks_dir)
        self.checkpoints_dir = Path(checkpoints_dir).resolve()
        self.reports_dir = Path(reports_dir)
        self.experiments_dir = Path(experiments_dir)
        self.processed_dir = Path(processed_dir) if processed_dir is not None else None
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        (self.reports_dir / "evaluations").mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._tasks: dict[str, dict[str, Any]] = {}

    def resolve_safe_checkpoint(self, checkpoint_rel_or_name: str) -> Path:
        """Restrict checkpoint resolution strictly inside checkpoints_dir."""
        raw = Path(checkpoint_rel_or_name)
        candidate = (
            (self.project_root / raw).resolve()
            if str(raw).startswith("checkpoints")
            else (self.checkpoints_dir / raw).resolve()
        )
        if not candidate.is_relative_to(self.checkpoints_dir) or not candidate.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found inside checkpoints/: {checkpoint_rel_or_name!r}"
            )
        return candidate

    def start_training(self, cfg_dict: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            for t in self._tasks.values():
                if t["status"] in {"queued", "running"}:
                    raise RuntimeError(
                        f"A training task ({t['task_id']}) is already running."
                    )

            if cfg_dict.get("resume_from"):
                cfg_dict["resume_from"] = str(
                    self.resolve_safe_checkpoint(str(cfg_dict["resume_from"]))
                )

            cfg = TrainConfig(**cfg_dict)
            task_id = uuid.uuid4().hex[:12]
            task: dict[str, Any] = {
                "task_id": task_id,
                "status": "queued",
                "arch_key": cfg.arch_key,
                "total_epochs": cfg.epochs,
                "current_epoch": 0,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "finished_at": None,
                "duration_seconds": None,
                "history": [],
                "logs": [f"Queued training for {cfg.arch_key} (epochs={cfg.epochs}, smoke={cfg.smoke_test})"],
                "result": None,
                "error": None,
            }
            self._tasks[task_id] = task

        worker = threading.Thread(
            target=self._run_worker, args=(task_id, cfg), daemon=True
        )
        worker.start()
        return dict(task)

    def _run_worker(self, task_id: str, cfg: TrainConfig) -> None:
        t0 = time.perf_counter()
        with self._lock:
            self._tasks[task_id]["status"] = "running"
            self._tasks[task_id]["logs"].append(
                f"Training started on device_preference={cfg.device_preference}"
            )

        def on_epoch(ep_rec: dict[str, Any]) -> None:
            with self._lock:
                t = self._tasks[task_id]
                t["current_epoch"] = ep_rec["epoch"]
                t["history"].append(ep_rec)
                t["logs"].append(
                    f"Epoch {ep_rec['epoch']}/{cfg.epochs} | "
                    f"train_loss={ep_rec['train_loss']:.4f} val_loss={ep_rec['val_loss']:.4f} "
                    f"val_acc={ep_rec['val_acc']:.4f} val_macro_f1={ep_rec['val_macro_f1']:.4f} "
                    f"({ep_rec['duration_seconds']}s)"
                )

        try:
            res = train_model(
                cfg,
                manifests_dir=self.manifests_dir,
                masks_dir=self.masks_dir,
                checkpoints_dir=self.checkpoints_dir,
                experiments_dir=self.experiments_dir,
                project_root=self.project_root,
                processed_dir=self.processed_dir,
                progress_callback=on_epoch,
            )
            elapsed = round(time.perf_counter() - t0, 2)
            with self._lock:
                t = self._tasks[task_id]
                t["status"] = "completed"
                t["finished_at"] = datetime.now(timezone.utc).isoformat()
                t["duration_seconds"] = elapsed
                t["result"] = {k: v for k, v in res.items() if k != "history"}
                t["logs"].append(
                    f"Completed in {elapsed}s | best_val_macro_f1={res['best_val_macro_f1']}"
                )
        except Exception as exc:
            elapsed = round(time.perf_counter() - t0, 2)
            with self._lock:
                t = self._tasks[task_id]
                t["status"] = "failed"
                t["finished_at"] = datetime.now(timezone.utc).isoformat()
                t["duration_seconds"] = elapsed
                t["error"] = f"{type(exc).__name__}: {exc}"
                t["logs"].append(f"ERROR: {type(exc).__name__}: {exc}")

    def get_task(self, task_id: str) -> dict[str, Any]:
        with self._lock:
            t = self._tasks.get(task_id)
            if t is None:
                raise KeyError(f"Training task {task_id!r} not found")
            return dict(t, history=list(t["history"]), logs=list(t["logs"]))

    def list_runs(self) -> list[dict[str, Any]]:
        """List saved checkpoint directories with config, history, and supervision status."""
        runs: list[dict[str, Any]] = []
        if not self.checkpoints_dir.exists():
            return runs
        for run_dir in sorted(self.checkpoints_dir.iterdir(), reverse=True):
            if not run_dir.is_dir():
                continue
            best_ckpt = run_dir / "best_checkpoint.pt"
            latest_ckpt = run_dir / "latest_checkpoint.pt"
            hist_file = run_dir / "history.json"
            ckpt_to_read = best_ckpt if best_ckpt.exists() else latest_ckpt
            if not ckpt_to_read.exists():
                continue
            try:
                payload = torch.load(ckpt_to_read, map_location="cpu", weights_only=False)
                history = (
                    json.loads(hist_file.read_text(encoding="utf-8")).get("history", [])
                    if hist_file.exists()
                    else payload.get("history", [])
                )
                cfg = payload.get("config") or {}
                runs.append(
                    {
                        "run_id": run_dir.name,
                        "arch_key": cfg.get("arch_key", "unknown"),
                        "smoke_test": bool(cfg.get("smoke_test", False)),
                        "epochs_completed": len(history),
                        "best_val_macro_f1": payload.get("best_val_f1", 0.0),
                        "segmentation_supervised": check_checkpoint_segmentation_supervision(
                            payload
                        ),
                        "best_checkpoint": (
                            str(best_ckpt.relative_to(self.project_root))
                            if best_ckpt.exists()
                            else None
                        ),
                        "latest_checkpoint": (
                            str(latest_ckpt.relative_to(self.project_root))
                            if latest_ckpt.exists()
                            else None
                        ),
                        "history": history,
                    }
                )
            except Exception:
                continue
        return runs

    def run_evaluation(
        self,
        checkpoint_path: str,
        split: str = "val",
        allow_test_eval: bool = False,
        batch_size: int = 8,
        smoke_test_limit: int | None = None,
        device_preference: str = "auto",
    ) -> dict[str, Any]:
        if split == "test" and not allow_test_eval:
            raise PermissionError(
                "Evaluating on the holdout test split requires explicit allow_test_eval=true."
            )
        ckpt = self.resolve_safe_checkpoint(checkpoint_path)
        return evaluate_checkpoint(
            checkpoint_path=ckpt,
            split=split,
            batch_size=batch_size,
            num_workers=0,
            device_preference=device_preference,
            smoke_test_limit=smoke_test_limit,
            manifests_dir=self.manifests_dir,
            masks_dir=self.masks_dir,
            reports_dir=self.reports_dir,
            experiments_dir=self.experiments_dir,
            project_root=self.project_root,
            processed_dir=self.processed_dir,
        )

    def list_evaluations(self) -> list[dict[str, Any]]:
        eval_root = self.reports_dir / "evaluations"
        out: list[dict[str, Any]] = []
        if not eval_root.exists():
            return out
        for d in sorted(eval_root.iterdir(), reverse=True):
            rep = d / "evaluation_report.json"
            if d.is_dir() and rep.exists():
                out.append(json.loads(rep.read_text(encoding="utf-8")))
        return out

    def resolve_eval_artifact(self, eval_id: str, filename: str) -> Path:
        if "/" in eval_id or "\\" in eval_id or ".." in eval_id or "/" in filename or "\\" in filename or ".." in filename:
            raise ValueError("Invalid evaluation artifact path")
        eval_root = (self.reports_dir / "evaluations").resolve()
        candidate = (eval_root / eval_id / filename).resolve()
        if not candidate.is_relative_to(eval_root) or not candidate.is_file():
            raise FileNotFoundError("Evaluation artifact not found")
        return candidate
