"""Background pipeline stage orchestration, locking, and experiment inspection."""

from __future__ import annotations

import json
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from src.config import CHECKPOINTS_DIR, EXPERIMENTS_DIR, MANIFESTS_DIR, PROJECT_ROOT, REPORTS_DIR, SEGMENTATION_MASKS_DIR
from src.data.dataset import generate_class_imbalance_report
from src.data.duplicate_detection import run_duplicate_detection
from src.data.inspect import inspect_dataset
from src.data.preprocessing import benchmark_preprocessing_methods
from src.data.segmentation_research import run_segmentation_research
from src.data.split_dataset import split_dataset
from src.evaluation.evaluate import evaluate_checkpoint
from src.training.train import TrainConfig, train_model
from src.utils.experiments import ExperimentTracker
from backend.services.manifest_store import PIPELINE_MANIFEST_LOCK

PIPELINE_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "stage_number": 1,
        "stage_key": "dataset_inspection",
        "stage_name": "Dataset Inspection",
        "purpose": "Audit class folders, image counts, formats, dimensions, color modes, EXIF tags, and file integrity.",
        "inputs": ["Datasets/ (read-only)"],
        "outputs": [
            "data/manifests/original_image_manifest.csv",
            "reports/dataset_inspection_summary.json",
            "reports/corrupted_images.csv",
        ],
        "dependencies": [],
        "summary_file": "dataset_inspection_summary.json",
        "implemented": True,
    },
    {
        "stage_number": 2,
        "stage_key": "duplicate_detection",
        "stage_name": "Duplicate & Near-Duplicate Detection",
        "purpose": "Identify SHA-256 exact duplicates, cross-class conflicts, and pHash connected-component groups.",
        "inputs": ["data/manifests/original_image_manifest.csv"],
        "outputs": [
            "data/manifests/cleaned_image_manifest.csv",
            "data/manifests/final_grouped_manifest.csv",
            "reports/exact_duplicates_report.csv",
            "reports/near_duplicates_report.csv",
            "reports/cross_class_conflicts.csv",
        ],
        "dependencies": ["dataset_inspection"],
        "summary_file": "duplicate_detection_summary.json",
        "implemented": True,
    },
    {
        "stage_number": 3,
        "stage_key": "dataset_splitting",
        "stage_name": "Group-Aware Stratified Splitting",
        "purpose": "Create reproducible 70/10/20 train/val/test splits keeping connected duplicate groups together.",
        "inputs": ["data/manifests/final_grouped_manifest.csv"],
        "outputs": [
            "data/manifests/train_manifest.csv",
            "data/manifests/val_manifest.csv",
            "data/manifests/test_manifest.csv",
            "reports/split_summary.json",
        ],
        "dependencies": ["duplicate_detection"],
        "summary_file": "split_summary.json",
        "implemented": True,
    },
    {
        "stage_number": 4,
        "stage_key": "preprocessing_benchmark",
        "stage_name": "Preprocessing Benchmark & Verification",
        "purpose": "Compare raw on-the-fly 14-stage preprocessing vs lossless 256x256 PNG caching and distortion metrics.",
        "inputs": ["data/manifests/train_manifest.csv"],
        "outputs": [
            "reports/preprocessing_comparison.md",
            "reports/preprocessing_benchmark.json",
        ],
        "dependencies": ["dataset_splitting"],
        "summary_file": "preprocessing_benchmark.json",
        "implemented": True,
    },
    {
        "stage_number": 5,
        "stage_key": "augmentation_lab",
        "stage_name": "Data Augmentation & Class Imbalance Analysis",
        "purpose": "Analyze class imbalance weights and validate training-only leaf-preserving augmentations.",
        "inputs": ["data/manifests/train_manifest.csv"],
        "outputs": ["reports/class_imbalance_report.json", "reports/class_imbalance_report.md"],
        "dependencies": ["preprocessing_benchmark"],
        "summary_file": "class_imbalance_report.json",
        "implemented": True,
    },
    {
        "stage_number": 6,
        "stage_key": "segmentation_research",
        "stage_name": "Segmentation Mask Generation Research",
        "purpose": "Generate and visually review candidate lesion masks across ~20 images/class before verification.",
        "inputs": ["data/manifests/train_manifest.csv"],
        "outputs": [
            "data/segmentation_masks/mask_manifest.csv",
            "reports/segmentation_research_summary.json",
            "reports/segmentation_methodology.md",
        ],
        "dependencies": ["dataset_splitting"],
        "summary_file": "segmentation_research_summary.json",
        "implemented": True,
    },
    {
        "stage_number": 7,
        "stage_key": "model_training",
        "stage_name": "Model Training & Validation",
        "purpose": "Train baseline and EfficientNet-B0 + CBAM + Enhanced U-Net models with checkpointing.",
        "inputs": ["data/manifests/train_manifest.csv", "data/manifests/val_manifest.csv"],
        "outputs": ["checkpoints/"],
        "dependencies": ["dataset_splitting"],
        "summary_file": None,
        "implemented": True,
    },
    {
        "stage_number": 8,
        "stage_key": "evaluation_explainability",
        "stage_name": "Evaluation & Grad-CAM Explainability",
        "purpose": "Evaluate classification/segmentation metrics and inspect Grad-CAM heatmaps.",
        "inputs": ["checkpoints/", "data/manifests/val_manifest.csv", "data/manifests/test_manifest.csv"],
        "outputs": ["reports/evaluations/"],
        "dependencies": ["model_training"],
        "summary_file": None,
        "implemented": True,
    },
)


class PipelineRunner:
    """Executes pipeline stages safely in background threads with status & log tracking."""

    def __init__(
        self,
        project_root: Path = PROJECT_ROOT,
        manifests_dir: Path = MANIFESTS_DIR,
        reports_dir: Path = REPORTS_DIR,
        experiments_dir: Path = EXPERIMENTS_DIR,
    ) -> None:
        self.project_root = Path(project_root)
        self.manifests_dir = Path(manifests_dir)
        self.reports_dir = Path(reports_dir)
        self.experiments_dir = Path(experiments_dir)
        self._tasks_lock = threading.Lock()
        self._tasks: dict[str, dict[str, Any]] = {}

    def get_stages(self) -> list[dict[str, Any]]:
        """Assemble live status, parameters, and summary metrics for every pipeline stage."""
        tracker = ExperimentTracker(base_dir=self.experiments_dir)
        experiments = tracker.list_experiments()
        latest_by_stage: dict[str, Any] = {}
        for exp in experiments:
            if exp.stage not in latest_by_stage:
                latest_by_stage[exp.stage] = exp

        active_tasks: dict[str, dict[str, Any]] = {}
        with self._tasks_lock:
            for t in self._tasks.values():
                if t["status"] in {"queued", "running"}:
                    active_tasks[t["stage_key"]] = t

        stages_out: list[dict[str, Any]] = []
        for meta in PIPELINE_CATALOG:
            key = meta["stage_key"]
            exp = latest_by_stage.get(key)
            summary_metrics: dict[str, Any] = {}
            if meta["summary_file"]:
                summary_path = self.reports_dir / meta["summary_file"]
                if summary_path.exists():
                    summary_metrics = json.loads(summary_path.read_text(encoding="utf-8"))

            if not meta["implemented"]:
                status = "planned"
            elif key in active_tasks:
                status = "running"
            elif exp is not None:
                status = exp.status
            elif summary_metrics:
                status = "completed"
            else:
                status = "not_run"

            stages_out.append(
                {
                    "stage_number": meta["stage_number"],
                    "stage_key": key,
                    "stage_name": meta["stage_name"],
                    "purpose": meta["purpose"],
                    "inputs": meta["inputs"],
                    "outputs": meta["outputs"],
                    "dependencies": meta["dependencies"],
                    "implemented": meta["implemented"],
                    "status": status,
                    "last_run_at": exp.timestamp if exp else None,
                    "duration_seconds": exp.duration_seconds if exp else None,
                    "parameters": exp.config if exp else {},
                    "summary_metrics": summary_metrics,
                    "error": exp.error if exp else None,
                    "experiment_id": exp.experiment_id if exp else None,
                }
            )
        return stages_out

    def start_stage(
        self, stage_key: str, parameters: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Queue and execute an implemented pipeline stage in a background thread."""
        meta = next((m for m in PIPELINE_CATALOG if m["stage_key"] == stage_key), None)
        if meta is None:
            raise KeyError(f"Unknown pipeline stage: {stage_key!r}")
        if not meta["implemented"]:
            raise NotImplementedError(
                f"Stage {stage_key!r} is planned for an upcoming step and not yet implemented."
            )

        with self._tasks_lock:
            for existing in self._tasks.values():
                if existing["stage_key"] == stage_key and existing["status"] in {"queued", "running"}:
                    raise RuntimeError(f"Stage {stage_key!r} is already running (task {existing['task_id']}).")

            task_id = uuid.uuid4().hex[:12]
            task_record: dict[str, Any] = {
                "task_id": task_id,
                "stage_key": stage_key,
                "status": "queued",
                "progress": 0.0,
                "message": f"Queued {meta['stage_name']}",
                "started_at": datetime.now(timezone.utc).isoformat(),
                "finished_at": None,
                "duration_seconds": None,
                "logs": [f"[{datetime.now(timezone.utc).isoformat()}] Task queued for {stage_key}"],
                "result": None,
                "error": None,
            }
            self._tasks[task_id] = task_record

        worker = threading.Thread(
            target=self._run_stage_worker,
            args=(task_id, stage_key, parameters or {}),
            daemon=True,
        )
        worker.start()
        return dict(task_record)

    def _update_task(self, task_id: str, **updates: Any) -> None:
        with self._tasks_lock:
            task = self._tasks[task_id]
            log_line = updates.pop("log_line", None)
            task.update(updates)
            if log_line:
                task["logs"].append(
                    f"[{datetime.now(timezone.utc).isoformat()}] {log_line}"
                )

    def _run_stage_worker(
        self, task_id: str, stage_key: str, params: dict[str, Any]
    ) -> None:
        t0 = time.perf_counter()
        self._update_task(
            task_id,
            status="running",
            progress=0.1,
            message=f"Waiting for manifest lock to run {stage_key}",
            log_line=f"Starting {stage_key} with params={params}",
        )
        try:
            with PIPELINE_MANIFEST_LOCK:
                self._update_task(
                    task_id,
                    progress=0.25,
                    message=f"Executing {stage_key}...",
                    log_line=f"Acquired manifest lock for {stage_key}",
                )
                runners: dict[str, Callable[[], dict[str, Any]]] = {
                    "dataset_inspection": lambda: inspect_dataset(
                        manifests_dir=self.manifests_dir,
                        reports_dir=self.reports_dir,
                        experiments_dir=self.experiments_dir,
                        project_root=self.project_root,
                    ),
                    "duplicate_detection": lambda: run_duplicate_detection(
                        original_manifest_path=self.manifests_dir / "original_image_manifest.csv",
                        manifests_dir=self.manifests_dir,
                        reports_dir=self.reports_dir,
                        experiments_dir=self.experiments_dir,
                        project_root=self.project_root,
                        phash_threshold=int(params.get("phash_threshold", 6)),
                        max_workers=int(params.get("max_workers", 4)),
                    ),
                    "dataset_splitting": lambda: split_dataset(
                        grouped_manifest_path=self.manifests_dir / "final_grouped_manifest.csv",
                        manifests_dir=self.manifests_dir,
                        reports_dir=self.reports_dir,
                        experiments_dir=self.experiments_dir,
                        project_root=self.project_root,
                        seed=int(params.get("seed", 42)),
                        force=bool(params.get("force", False)),
                    ),
                    "preprocessing_benchmark": lambda: benchmark_preprocessing_methods(
                        train_manifest_path=self.manifests_dir / "train_manifest.csv",
                        reports_dir=self.reports_dir,
                        project_root=self.project_root,
                        sample_per_bucket=int(params.get("sample_per_bucket", 5)),
                    ),
                    "segmentation_research": lambda: run_segmentation_research(
                        train_manifest_path=self.manifests_dir / "train_manifest.csv",
                        reports_dir=self.reports_dir,
                        experiments_dir=self.experiments_dir,
                        project_root=self.project_root,
                        samples_per_class=int(params.get("samples_per_class", 20)),
                        seed=int(params.get("seed", 42)),
                    ),
                    "augmentation_lab": lambda: generate_class_imbalance_report(
                        train_manifest_path=self.manifests_dir / "train_manifest.csv",
                        reports_dir=self.reports_dir,
                    ),
                    "model_training": lambda: train_model(
                        TrainConfig(
                            arch_key=str(params.get("arch_key", "multitask_unet")),
                            epochs=int(params.get("epochs", 1)),
                            batch_size=int(params.get("batch_size", 8)),
                            num_workers=int(params.get("num_workers", 0)),
                            pretrained=bool(params.get("pretrained", False)),
                            smoke_test=bool(params.get("smoke_test", True)),
                            device_preference=str(params.get("device_preference", "auto")),
                        ),
                        manifests_dir=self.manifests_dir,
                        masks_dir=SEGMENTATION_MASKS_DIR,
                        checkpoints_dir=self.project_root / "checkpoints",
                        experiments_dir=self.experiments_dir,
                        project_root=self.project_root,
                    ),
                    "evaluation_explainability": lambda: self._run_latest_eval(params),
                }
                result = runners[stage_key]()

            elapsed = round(time.perf_counter() - t0, 3)
            self._update_task(
                task_id,
                status="completed",
                progress=1.0,
                message=f"Completed {stage_key} in {elapsed}s",
                finished_at=datetime.now(timezone.utc).isoformat(),
                duration_seconds=elapsed,
                result=result,
                log_line=f"Stage {stage_key} succeeded in {elapsed}s",
            )
        except Exception as exc:
            elapsed = round(time.perf_counter() - t0, 3)
            self._update_task(
                task_id,
                status="failed",
                progress=1.0,
                message=f"Failed: {exc}",
                finished_at=datetime.now(timezone.utc).isoformat(),
                duration_seconds=elapsed,
                error=f"{type(exc).__name__}: {exc}",
                log_line=f"ERROR in {stage_key}: {type(exc).__name__}: {exc}",
            )

    def _run_latest_eval(self, params: dict[str, Any]) -> dict[str, Any]:
        ckpt_root = self.project_root / "checkpoints"
        candidates = sorted(ckpt_root.glob("*/best_checkpoint.pt"), reverse=True)
        if not candidates:
            raise FileNotFoundError("No trained checkpoint found. Run model_training first.")
        return evaluate_checkpoint(
            checkpoint_path=candidates[0],
            split=str(params.get("split", "val")),
            batch_size=int(params.get("batch_size", 8)),
            num_workers=0,
            smoke_test_limit=params.get("smoke_test_limit", 32),
            manifests_dir=self.manifests_dir,
            reports_dir=self.reports_dir,
            experiments_dir=self.experiments_dir,
            project_root=self.project_root,
        )

    def get_task(self, task_id: str) -> dict[str, Any]:
        with self._tasks_lock:
            task = self._tasks.get(task_id)
            if task is None:
                raise KeyError(f"Task {task_id!r} not found")
            return dict(task, logs=list(task["logs"]))
