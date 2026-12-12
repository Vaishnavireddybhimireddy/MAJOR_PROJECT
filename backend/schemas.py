"""Pydantic v2 request and response schemas for the Wheat Research API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    project_root: str
    dataset_present: bool
    cuda_available: bool
    gpu_name: str | None = None


class PipelineStageInfo(BaseModel):
    stage_number: int
    stage_key: str
    stage_name: str
    purpose: str
    inputs: list[str]
    outputs: list[str]
    dependencies: list[str]
    implemented: bool
    status: str  # "completed", "not_run", "running", "failed", "planned"
    last_run_at: str | None = None
    duration_seconds: float | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    summary_metrics: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    experiment_id: str | None = None


class PipelineRunRequest(BaseModel):
    parameters: dict[str, Any] = Field(default_factory=dict)


class TaskStatusResponse(BaseModel):
    task_id: str
    stage_key: str
    status: str  # "queued", "running", "completed", "failed"
    progress: float = 0.0
    message: str = ""
    started_at: str
    finished_at: str | None = None
    duration_seconds: float | None = None
    logs: list[str] = Field(default_factory=list)
    result: dict[str, Any] | None = None
    error: str | None = None


class ImageManifestItem(BaseModel):
    image_id: str
    filename: str
    class_folder: str
    class_display: str
    extension: str | None = None
    color_mode: str | None = None
    width: int | None = None
    height: int | None = None
    aspect_ratio: float | None = None
    exif_orientation: int | None = None
    split: str | None = None
    group_id: str | None = None
    thumbnail_url: str


class PaginatedImagesResponse(BaseModel):
    total: int
    page: int
    page_size: int
    total_pages: int
    items: list[ImageManifestItem]


class PreprocessingTraceRequest(BaseModel):
    image_id: str
    target_size: int = Field(default=256, ge=64, le=512)


class PreprocessingStageDTO(BaseModel):
    stage_number: int
    stage_key: str
    stage_name: str
    kind: str
    description: str
    parameters: dict[str, Any]
    stats: dict[str, Any]
    duration_ms: float
    image_url: str | None = None
    padding_overlay_url: str | None = None
    channel_urls: list[str] = Field(default_factory=list)


class PreprocessingTraceResponse(BaseModel):
    trace_id: str
    image_id: str
    class_folder: str
    class_display: str
    stages: list[PreprocessingStageDTO]
    histogram_before_norm: list[dict[str, Any]]
    histogram_after_norm: list[dict[str, Any]]


class TensorSliceResponse(BaseModel):
    trace_id: str
    stage_number: int
    stage_key: str
    shape: list[int]
    dtype: str
    channel: int
    row_start: int
    row_count: int
    col_start: int
    col_count: int
    values: list[list[float]]


class DuplicateDecisionRequest(BaseModel):
    key: str
    decision: str = Field(pattern="^(confirmed|uncertain|rejected)$")
    notes: str = ""


class SplitTriggerRequest(BaseModel):
    seed: int = 42
    confirm_overwrite: bool = False


class AugmentationPreviewRequest(BaseModel):
    image_id: str
    rotation_angle: float = Field(default=18.0, ge=-45.0, le=45.0)
    brightness_delta: float = Field(default=0.15, ge=-0.4, le=0.4)
    contrast_delta: float = Field(default=0.15, ge=-0.4, le=0.4)
    saturation_delta: int = Field(default=15, ge=-40, le=40)
    seed: int = 42


class AugmentationVariantDTO(BaseModel):
    variant_key: str
    label: str
    parameters: dict[str, Any]
    image_url: str


class AugmentationPreviewResponse(BaseModel):
    run_id: str
    image_id: str
    assigned_split: str | None = None
    training_only_policy: str
    variants: list[AugmentationVariantDTO]


class SegmentationCompareRequest(BaseModel):
    image_id: str
    kernel_size: int = Field(default=5, ge=3, le=15)
    lab_a_thresh: int = Field(default=128, ge=100, le=160)
    sat_min: int = Field(default=35, ge=0, le=120)
    blur_ksize: int = Field(default=5, ge=3, le=15)
    morph_ksize: int = Field(default=5, ge=3, le=15)
    grabcut_iters: int = Field(default=3, ge=1, le=8)


class SegmentationSaveRequest(BaseModel):
    image_id: str
    status: str = Field(pattern="^(verified|unverified_generated|rejected)$")
    algorithm_key: str | None = None
    mask_data_url: str | None = None
    empty_healthy_mask: bool = False
    notes: str = ""


class FeatureMapExtractRequest(BaseModel):
    arch_key: str = "multitask_unet"
    image_id: str
    pretrained: bool = False
    device_preference: str = "auto"


class TrainingStartRequest(BaseModel):
    arch_key: str = "multitask_unet"
    epochs: int = Field(default=3, ge=1, le=100)
    batch_size: int = Field(default=8, ge=1, le=64)
    num_workers: int = Field(default=2, ge=0, le=8)
    lr: float = Field(default=3e-4, gt=0.0, le=1.0)
    encoder_lr: float = Field(default=1e-4, gt=0.0, le=1.0)
    weight_decay: float = Field(default=1e-4, ge=0.0, le=1.0)
    freeze_encoder_epochs: int = Field(default=1, ge=0, le=50)
    patience: int = Field(default=5, ge=1, le=50)
    seg_loss_type: str = "bce_dice"
    lambda_seg: float = Field(default=1.0, ge=0.0, le=10.0)
    pretrained: bool = True
    use_weighted_ce: bool = True
    use_amp: bool = True
    device_preference: str = "auto"
    seed: int = 42
    smoke_test: bool = True
    resume_from: str | None = None


class EvaluationRunRequest(BaseModel):
    checkpoint_path: str
    split: str = Field(default="val", pattern="^(val|test)$")
    allow_test_eval: bool = False
    batch_size: int = Field(default=8, ge=1, le=64)
    smoke_test_limit: int | None = Field(default=None, ge=1)
    device_preference: str = "auto"
