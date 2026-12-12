"""FastAPI application exposing Wheat Disease ML pipeline stages and visualizers."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from backend.schemas import (
    AugmentationPreviewRequest,
    AugmentationPreviewResponse,
    DuplicateDecisionRequest,
    EvaluationRunRequest,
    FeatureMapExtractRequest,
    HealthResponse,
    ImageManifestItem,
    PaginatedImagesResponse,
    PipelineRunRequest,
    PipelineStageInfo,
    PreprocessingTraceRequest,
    PreprocessingTraceResponse,
    SegmentationCompareRequest,
    SegmentationSaveRequest,
    SplitTriggerRequest,
    TaskStatusResponse,
    TensorSliceResponse,
    TrainingStartRequest,
)
from backend.services.augmentation_service import AugmentationService
from backend.services.manifest_store import PIPELINE_MANIFEST_LOCK, ManifestStore
from backend.services.model_service import ModelInspectionService
from backend.services.pipeline_runner import PipelineRunner
from backend.services.prediction_service import PredictionService
from backend.services.preprocessing_service import PreprocessingService
from backend.services.segmentation_service import SegmentationService
from backend.services.training_service import TrainingAndEvaluationService
from src.config import (
    CHECKPOINTS_DIR,
    EXPERIMENTS_DIR,
    MANIFESTS_DIR,
    PROJECT_ROOT,
    RAW_DATASET_DIR,
    REPORTS_DIR,
    SEGMENTATION_MASKS_DIR,
)
from src.data.dataset import compute_class_weights
from src.utils.experiments import ExperimentTracker
from src.utils.reproducibility import get_dependency_versions, get_hardware_info


def create_app(
    project_root: Path = PROJECT_ROOT,
    manifests_dir: Path = MANIFESTS_DIR,
    reports_dir: Path = REPORTS_DIR,
    experiments_dir: Path = EXPERIMENTS_DIR,
    masks_dir: Path = SEGMENTATION_MASKS_DIR,
    checkpoints_dir: Path = CHECKPOINTS_DIR,
) -> FastAPI:
    """Create configured FastAPI app (parameterized for isolated testing)."""
    app = FastAPI(
        title="Wheat Disease Research Pipeline API",
        version="0.1.0",
        description="Interactive research API for wheat leaf disease classification and segmentation.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    manifest_store = ManifestStore(
        project_root=project_root,
        manifests_dir=manifests_dir,
        reports_dir=reports_dir,
    )
    pipeline_runner = PipelineRunner(
        project_root=project_root,
        manifests_dir=manifests_dir,
        reports_dir=reports_dir,
        experiments_dir=experiments_dir,
    )
    preprocessing_service = PreprocessingService(
        viz_root=reports_dir / "viz_cache" / "preprocessing"
    )
    augmentation_service = AugmentationService(
        viz_root=reports_dir / "viz_cache" / "augmentation"
    )
    segmentation_service = SegmentationService(
        project_root=project_root,
        masks_dir=masks_dir,
        reports_dir=reports_dir,
        processed_dir=project_root / "data" / "processed",
    )
    model_service = ModelInspectionService(reports_dir=reports_dir)
    training_service = TrainingAndEvaluationService(
        project_root=project_root,
        manifests_dir=manifests_dir,
        masks_dir=masks_dir,
        checkpoints_dir=checkpoints_dir,
        reports_dir=reports_dir,
        experiments_dir=experiments_dir,
        processed_dir=project_root / "data" / "processed",
    )
    prediction_service = PredictionService(reports_dir=reports_dir)
    experiment_tracker = ExperimentTracker(base_dir=experiments_dir)

    @app.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        hw = get_hardware_info()
        return HealthResponse(
            status="ok",
            project_root=str(project_root),
            dataset_present=RAW_DATASET_DIR.exists(),
            cuda_available=bool(hw["cuda_available"]),
            gpu_name=hw.get("gpu_name"),
        )

    @app.get("/api/hardware")
    def hardware_info() -> dict[str, Any]:
        return {
            "hardware": get_hardware_info(),
            "dependencies": get_dependency_versions(),
        }

    @app.get("/api/pipeline/stages", response_model=list[PipelineStageInfo])
    def list_pipeline_stages() -> list[PipelineStageInfo]:
        return [PipelineStageInfo(**s) for s in pipeline_runner.get_stages()]

    @app.post("/api/pipeline/run/{stage_key}", response_model=TaskStatusResponse)
    def run_pipeline_stage(
        stage_key: str, req: PipelineRunRequest | None = None
    ) -> TaskStatusResponse:
        params = req.parameters if req else {}
        try:
            task = pipeline_runner.start_stage(stage_key, parameters=params)
            return TaskStatusResponse(**task)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except NotImplementedError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/pipeline/tasks/{task_id}", response_model=TaskStatusResponse)
    def get_task_status(task_id: str) -> TaskStatusResponse:
        try:
            return TaskStatusResponse(**pipeline_runner.get_task(task_id))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.websocket("/ws/tasks/{task_id}")
    async def watch_task(websocket: WebSocket, task_id: str) -> None:
        await websocket.accept()
        try:
            while True:
                try:
                    task = pipeline_runner.get_task(task_id)
                except KeyError:
                    await websocket.send_json({"error": f"Task {task_id} not found"})
                    await websocket.close(code=4004)
                    return
                await websocket.send_json(task)
                if task["status"] in {"completed", "failed"}:
                    await websocket.close()
                    return
                await asyncio.sleep(0.5)
        except WebSocketDisconnect:
            return

    @app.get("/api/dataset/summary")
    def dataset_summary() -> dict[str, Any]:
        summary_path = reports_dir / "dataset_inspection_summary.json"
        if not summary_path.exists():
            raise HTTPException(
                status_code=404,
                detail="Dataset inspection summary not found. Run dataset_inspection stage first.",
            )
        return json.loads(summary_path.read_text(encoding="utf-8"))

    @app.get("/api/dataset/images", response_model=PaginatedImagesResponse)
    def list_dataset_images(
        class_folder: str | None = Query(default=None),
        split: str | None = Query(default=None),
        search: str | None = Query(default=None),
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=24, ge=1, le=100),
    ) -> PaginatedImagesResponse:
        page_data = manifest_store.query_images(
            class_folder=class_folder,
            split=split,
            search=search,
            page=page,
            page_size=page_size,
        )
        items = [
            ImageManifestItem(
                **item,
                thumbnail_url=f"/api/dataset/image?image_id={item['image_id']}",
            )
            for item in page_data["items"]
        ]
        return PaginatedImagesResponse(
            total=page_data["total"],
            page=page_data["page"],
            page_size=page_data["page_size"],
            total_pages=page_data["total_pages"],
            items=items,
        )

    @app.get("/api/dataset/image")
    def get_dataset_image(image_id: str = Query(...)) -> FileResponse:
        try:
            img_path, _ = manifest_store.resolve_safe_image_path(image_id)
            return FileResponse(img_path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/preprocessing/trace", response_model=PreprocessingTraceResponse)
    def trace_preprocessing(req: PreprocessingTraceRequest) -> PreprocessingTraceResponse:
        try:
            img_path, row = manifest_store.resolve_safe_image_path(req.image_id)
            result = preprocessing_service.run_trace(
                image_path=img_path,
                image_id=req.image_id,
                class_folder=str(row["class_folder"]),
                class_display=str(row.get("class_display", row["class_folder"])),
                target_size=req.target_size,
            )
            return PreprocessingTraceResponse(**result)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/preprocessing/artifacts/{trace_id}/{filename}")
    def get_preprocessing_artifact(trace_id: str, filename: str) -> FileResponse:
        try:
            artifact_path = preprocessing_service.resolve_artifact_path(trace_id, filename)
            return FileResponse(artifact_path, media_type="image/png")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/preprocessing/tensor-slice", response_model=TensorSliceResponse)
    def get_tensor_slice(
        trace_id: str = Query(...),
        stage_number: int = Query(..., ge=10, le=14),
        channel: int = Query(default=0, ge=0, le=2),
        row_start: int = Query(default=0, ge=0),
        row_count: int = Query(default=16, ge=1, le=64),
        col_start: int = Query(default=0, ge=0),
        col_count: int = Query(default=16, ge=1, le=64),
    ) -> TensorSliceResponse:
        try:
            data = preprocessing_service.get_tensor_slice(
                trace_id=trace_id,
                stage_number=stage_number,
                channel=channel,
                row_start=row_start,
                row_count=row_count,
                col_start=col_start,
                col_count=col_count,
            )
            return TensorSliceResponse(**data)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/experiments")
    def list_experiments() -> list[dict[str, Any]]:
        return [rec.to_dict() for rec in experiment_tracker.list_experiments()]

    # --- Duplicate Analysis Endpoints ---
    @app.get("/api/duplicates/summary")
    def duplicates_summary() -> dict[str, Any]:
        summary_path = reports_dir / "duplicate_detection_summary.json"
        if not summary_path.exists():
            raise HTTPException(
                status_code=404,
                detail="Duplicate detection summary not found. Run duplicate_detection first.",
            )
        return json.loads(summary_path.read_text(encoding="utf-8"))

    @app.get("/api/duplicates/exact")
    def exact_duplicates(
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=20, ge=1, le=100),
    ) -> dict[str, Any]:
        path = reports_dir / "exact_duplicates_report.csv"
        if not path.exists():
            raise HTTPException(status_code=404, detail="Exact duplicates report not found.")
        with PIPELINE_MANIFEST_LOCK:
            df = pd.read_csv(path)
        group_ids = df["exact_group_id"].drop_duplicates().tolist() if not df.empty else []
        total_groups = len(group_ids)
        total_pages = max(1, (total_groups + page_size - 1) // page_size) if total_groups else 0
        start = (page - 1) * page_size
        page_gids = set(group_ids[start : start + page_size])
        sub = df[df["exact_group_id"].isin(page_gids)] if page_gids else df.iloc[0:0]
        groups: list[dict[str, Any]] = []
        for gid, grp_df in sub.groupby("exact_group_id", sort=False):
            first = grp_df.iloc[0]
            groups.append(
                {
                    "exact_group_id": str(gid),
                    "sha256": str(first["sha256"]),
                    "group_size": int(first["group_size"]),
                    "is_cross_class": bool(first["is_cross_class"]),
                    "members": [
                        {
                            "image_id": str(r["image_id"]),
                            "filename": str(r["filename"]),
                            "class_folder": str(r["class_folder"]),
                            "class_display": str(r["class_display"]),
                            "image_url": f"/api/dataset/image?image_id={r['image_id']}",
                        }
                        for r in grp_df.to_dict(orient="records")
                    ],
                }
            )
        return {
            "total_groups": total_groups,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
            "groups": groups,
        }

    @app.get("/api/duplicates/near")
    def near_duplicates(
        status: str | None = Query(default=None),
        cross_class_only: bool = Query(default=False),
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=20, ge=1, le=100),
    ) -> dict[str, Any]:
        path = reports_dir / "near_duplicates_report.csv"
        if not path.exists():
            raise HTTPException(status_code=404, detail="Near-duplicates report not found.")
        with PIPELINE_MANIFEST_LOCK:
            df = pd.read_csv(path)
        if status and not df.empty:
            df = df[df["review_status"] == status]
        if cross_class_only and not df.empty:
            df = df[df["is_cross_class"] == True]  # noqa: E712
        total = len(df)
        total_pages = max(1, (total + page_size - 1) // page_size) if total else 0
        start = (page - 1) * page_size
        page_df = df.iloc[start : start + page_size]
        items = []
        for r in page_df.to_dict(orient="records"):
            items.append(
                {
                    "pair_id": str(r["pair_id"]),
                    "image_id_a": str(r["image_id_a"]),
                    "image_id_b": str(r["image_id_b"]),
                    "class_a": str(r["class_a"]),
                    "class_b": str(r["class_b"]),
                    "phash_a": str(r["phash_a"]),
                    "phash_b": str(r["phash_b"]),
                    "hamming_distance": int(r["hamming_distance"]),
                    "is_cross_class": bool(r["is_cross_class"]),
                    "review_status": str(r["review_status"]),
                    "image_url_a": f"/api/dataset/image?image_id={r['image_id_a']}",
                    "image_url_b": f"/api/dataset/image?image_id={r['image_id_b']}",
                }
            )
        return {
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
            "items": items,
        }

    @app.post("/api/duplicates/decision")
    def record_duplicate_decision(req: DuplicateDecisionRequest) -> dict[str, Any]:
        decisions_path = manifests_dir / "duplicate_review_decisions.csv"
        near_path = reports_dir / "near_duplicates_report.csv"
        with PIPELINE_MANIFEST_LOCK:
            if decisions_path.exists():
                dec_df = pd.read_csv(decisions_path)
            else:
                dec_df = pd.DataFrame(columns=["key", "decision", "notes"])
            dec_df = dec_df[dec_df["key"] != req.key]
            dec_df = pd.concat(
                [
                    dec_df,
                    pd.DataFrame(
                        [{"key": req.key, "decision": req.decision, "notes": req.notes}]
                    ),
                ],
                ignore_index=True,
            )
            dec_df.to_csv(decisions_path, index=False)

            updated_near_rows = 0
            if near_path.exists():
                near_df = pd.read_csv(near_path)
                mask = near_df["pair_id"] == req.key
                updated_near_rows = int(mask.sum())
                if updated_near_rows > 0:
                    near_df.loc[mask, "review_status"] = req.decision
                    near_df.to_csv(near_path, index=False)

        return {
            "key": req.key,
            "decision": req.decision,
            "updated_near_rows": updated_near_rows,
            "decisions_file": str(decisions_path.name),
        }

    # --- Dataset Splitting & Class Imbalance Endpoints ---
    @app.get("/api/splitting/summary")
    def splitting_summary() -> dict[str, Any]:
        summary_path = reports_dir / "split_summary.json"
        if not summary_path.exists():
            raise HTTPException(
                status_code=404,
                detail="Split summary not found. Run dataset_splitting first.",
            )
        split_data = json.loads(summary_path.read_text(encoding="utf-8"))
        train_path = manifests_dir / "train_manifest.csv"
        imbalance_info: dict[str, Any] | None = None
        if train_path.exists():
            with PIPELINE_MANIFEST_LOCK:
                train_df = pd.read_csv(train_path)
            imbalance_info = compute_class_weights(train_df)
        return {
            "split": split_data,
            "class_imbalance": imbalance_info,
        }

    @app.post("/api/splitting/run", response_model=TaskStatusResponse)
    def trigger_split(req: SplitTriggerRequest) -> TaskStatusResponse:
        existing = (manifests_dir / "split_manifest.csv").exists()
        if existing and not req.confirm_overwrite:
            raise HTTPException(
                status_code=409,
                detail="Finalized split already exists. Explicit confirm_overwrite=true is required.",
            )
        task = pipeline_runner.start_stage(
            "dataset_splitting",
            parameters={"seed": req.seed, "force": req.confirm_overwrite},
        )
        return TaskStatusResponse(**task)

    # --- Augmentation Lab Endpoints ---
    @app.post("/api/augmentation/preview", response_model=AugmentationPreviewResponse)
    def preview_augmentations(req: AugmentationPreviewRequest) -> AugmentationPreviewResponse:
        try:
            img_path, row = manifest_store.resolve_safe_image_path(req.image_id)
            split_val = str(row["split"]) if pd.notna(row.get("split")) else None
            res = augmentation_service.generate_previews(
                image_path=img_path,
                image_id=req.image_id,
                split=split_val,
                rotation_angle=req.rotation_angle,
                brightness_delta=req.brightness_delta,
                contrast_delta=req.contrast_delta,
                saturation_delta=req.saturation_delta,
                seed=req.seed,
            )
            return AugmentationPreviewResponse(**res)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/augmentation/artifacts/{run_id}/{filename}")
    def get_augmentation_artifact(run_id: str, filename: str) -> FileResponse:
        try:
            artifact_path = augmentation_service.resolve_artifact_path(run_id, filename)
            return FileResponse(artifact_path, media_type="image/png")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # --- Segmentation Lab Endpoints ---
    @app.get("/api/segmentation/summary")
    def segmentation_summary() -> dict[str, Any]:
        try:
            return segmentation_service.get_summary()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/segmentation/samples")
    def segmentation_samples(
        class_folder: str | None = Query(default=None),
        mask_status: str | None = Query(default=None),
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=20, ge=1, le=100),
    ) -> dict[str, Any]:
        return segmentation_service.list_samples(
            class_folder=class_folder,
            mask_status=mask_status,
            page=page,
            page_size=page_size,
        )

    @app.post("/api/segmentation/compare")
    def segmentation_compare(req: SegmentationCompareRequest) -> dict[str, Any]:
        try:
            img_path, row = manifest_store.resolve_safe_image_path(req.image_id)
            return segmentation_service.compare_on_image(
                image_path=img_path,
                image_id=req.image_id,
                class_folder=str(row["class_folder"]),
                class_display=str(row.get("class_display", row["class_folder"])),
                params={
                    "kernel_size": req.kernel_size,
                    "lab_a_thresh": req.lab_a_thresh,
                    "sat_min": req.sat_min,
                    "blur_ksize": req.blur_ksize,
                    "morph_ksize": req.morph_ksize,
                    "grabcut_iters": req.grabcut_iters,
                },
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/segmentation/save-mask")
    def segmentation_save_mask(req: SegmentationSaveRequest) -> dict[str, Any]:
        try:
            img_path, row = manifest_store.resolve_safe_image_path(req.image_id)
            return segmentation_service.save_mask_decision(
                image_path=img_path,
                image_id=req.image_id,
                class_folder=str(row["class_folder"]),
                class_display=str(row.get("class_display", row["class_folder"])),
                status=req.status,
                algorithm_key=req.algorithm_key,
                mask_data_url=req.mask_data_url,
                empty_healthy_mask=req.empty_healthy_mask,
                notes=req.notes,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/segmentation/artifacts/{run_id}/{filename}")
    def get_segmentation_artifact(run_id: str, filename: str) -> FileResponse:
        try:
            artifact_path = segmentation_service.resolve_artifact_path(run_id, filename)
            return FileResponse(artifact_path, media_type="image/png")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # --- Model Architecture & Feature Map Inspector Endpoints ---
    @app.get("/api/models/list")
    def list_models() -> dict[str, Any]:
        return model_service.list_architectures()

    @app.get("/api/models/architecture")
    def model_architecture(
        arch_key: str = Query(default="multitask_unet"),
        freeze_encoder: bool = Query(default=False),
    ) -> dict[str, Any]:
        try:
            return model_service.inspect_architecture(
                arch_name=arch_key, freeze_encoder=freeze_encoder
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/models/feature-maps/extract")
    def extract_feature_maps(req: FeatureMapExtractRequest) -> dict[str, Any]:
        try:
            img_path, _ = manifest_store.resolve_safe_image_path(req.image_id)
            return model_service.extract_feature_maps(
                arch_name=req.arch_key,
                image_path=img_path,
                image_id=req.image_id,
                pretrained=req.pretrained,
                device_pref=req.device_preference,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/models/feature-maps/channels")
    def feature_map_channels(
        session_id: str = Query(...),
        layer_key: str = Query(...),
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=16, ge=1, le=32),
    ) -> dict[str, Any]:
        try:
            return model_service.get_channels(
                session_id=session_id,
                layer_key=layer_key,
                page=page,
                page_size=page_size,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/models/feature-maps/slice")
    def feature_map_slice(
        session_id: str = Query(...),
        layer_key: str = Query(...),
        batch_idx: int = Query(default=0, ge=0),
        channel: int = Query(default=0, ge=0),
        row_start: int = Query(default=0, ge=0),
        row_count: int = Query(default=12, ge=1, le=32),
        col_start: int = Query(default=0, ge=0),
        col_count: int = Query(default=12, ge=1, le=32),
    ) -> dict[str, Any]:
        try:
            return model_service.get_tensor_slice(
                session_id=session_id,
                layer_key=layer_key,
                batch_idx=batch_idx,
                channel=channel,
                row_start=row_start,
                row_count=row_count,
                col_start=col_start,
                col_count=col_count,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/models/feature-maps/artifacts/{session_id}/{layer_key}/{filename}")
    def get_feature_map_artifact(
        session_id: str, layer_key: str, filename: str
    ) -> FileResponse:
        try:
            artifact_path = model_service.resolve_artifact_path(
                session_id, layer_key, filename
            )
            return FileResponse(artifact_path, media_type="image/png")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # --- Training, Evaluation & Prediction Studio Endpoints ---
    @app.post("/api/training/start")
    def start_training(req: TrainingStartRequest) -> dict[str, Any]:
        try:
            return training_service.start_training(req.model_dump())
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/training/tasks/{task_id}")
    def get_training_task(task_id: str) -> dict[str, Any]:
        try:
            return training_service.get_task(task_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.websocket("/ws/training/{task_id}")
    async def watch_training(websocket: WebSocket, task_id: str) -> None:
        await websocket.accept()
        try:
            while True:
                try:
                    task = training_service.get_task(task_id)
                except KeyError:
                    await websocket.send_json({"error": f"Training task {task_id} not found"})
                    await websocket.close(code=4004)
                    return
                await websocket.send_json(task)
                if task["status"] in {"completed", "failed"}:
                    await websocket.close()
                    return
                await asyncio.sleep(0.8)
        except WebSocketDisconnect:
            return

    @app.get("/api/training/runs")
    def list_training_runs() -> list[dict[str, Any]]:
        return training_service.list_runs()

    @app.post("/api/evaluation/run")
    def run_evaluation(req: EvaluationRunRequest) -> dict[str, Any]:
        try:
            return training_service.run_evaluation(
                checkpoint_path=req.checkpoint_path,
                split=req.split,
                allow_test_eval=req.allow_test_eval,
                batch_size=req.batch_size,
                smoke_test_limit=req.smoke_test_limit,
                device_preference=req.device_preference,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/evaluation/results")
    def list_evaluations() -> list[dict[str, Any]]:
        return training_service.list_evaluations()

    @app.get("/api/evaluation/artifacts/{eval_id}/{filename}")
    def get_evaluation_artifact(eval_id: str, filename: str) -> FileResponse:
        try:
            path = training_service.resolve_eval_artifact(eval_id, filename)
            return FileResponse(path, media_type="image/png")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/predict")
    async def predict_image(
        file: UploadFile = File(...),
        checkpoint_path: str = Form(...),
        device_preference: str = Form(default="auto"),
    ) -> dict[str, Any]:
        try:
            ckpt = training_service.resolve_safe_checkpoint(checkpoint_path)
            raw_bytes = await file.read()
            return prediction_service.predict_upload(
                image_bytes=raw_bytes,
                filename=file.filename or "upload.png",
                checkpoint_path=ckpt,
                device_preference=device_preference,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/predict/artifacts/{pred_id}/{filename}")
    def get_prediction_artifact(pred_id: str, filename: str) -> FileResponse:
        try:
            path = prediction_service.resolve_artifact_path(pred_id, filename)
            return FileResponse(path, media_type="image/png")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return app


app = create_app()
