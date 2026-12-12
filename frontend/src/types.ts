export interface HealthResponse {
  status: string;
  project_root: string;
  dataset_present: boolean;
  cuda_available: boolean;
  gpu_name: string | null;
}

export interface HardwareResponse {
  hardware: {
    os: string;
    python_version: string;
    cpu_count_logical: number;
    ram_total_gb: number | null;
    ram_available_gb: number | null;
    torch_version: string;
    cuda_available: boolean;
    cuda_version: string | null;
    gpu_name: string | null;
    gpu_total_vram_mb: number | null;
  };
  dependencies: Record<string, string>;
}

export interface PipelineStageInfo {
  stage_number: number;
  stage_key: string;
  stage_name: string;
  purpose: string;
  inputs: string[];
  outputs: string[];
  dependencies: string[];
  implemented: boolean;
  status: string;
  last_run_at: string | null;
  duration_seconds: number | null;
  parameters: Record<string, unknown>;
  summary_metrics: Record<string, unknown>;
  error: string | null;
  experiment_id: string | null;
}

export interface TaskStatusResponse {
  task_id: string;
  stage_key: string;
  status: "queued" | "running" | "completed" | "failed";
  progress: number;
  message: string;
  started_at: string;
  finished_at: string | null;
  duration_seconds: number | null;
  logs: string[];
  result: Record<string, unknown> | null;
  error: string | null;
}

export interface DatasetSummary {
  experiment_id: string;
  dataset_dir: string;
  detected_class_folder_count: number;
  missing_class_folders: string[];
  unexpected_class_folders: string[];
  total_files_scanned: number;
  valid_images_count: number;
  corrupted_files_count: number;
  exif_warnings_count: number;
  class_counts: Record<string, number>;
  class_display_names: Record<string, string>;
  extension_counts: Record<string, number>;
  color_mode_counts: Record<string, number>;
  exif_orientation_counts: Record<string, number>;
  dimension_stats: {
    width: Record<string, number>;
    height: Record<string, number>;
    aspect_ratio: Record<string, number>;
    top_resolutions: { resolution: string; count: number }[];
  };
}

export interface ImageManifestItem {
  image_id: string;
  filename: string;
  class_folder: string;
  class_display: string;
  extension: string | null;
  color_mode: string | null;
  width: number | null;
  height: number | null;
  aspect_ratio: number | null;
  exif_orientation: number | null;
  split: string | null;
  group_id: string | null;
  thumbnail_url: string;
}

export interface PaginatedImagesResponse {
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
  items: ImageManifestItem[];
}

export interface ChannelStats {
  channel: number;
  min: number;
  max: number;
  mean: number;
  std: number;
}

export interface PreprocessingStageDTO {
  stage_number: number;
  stage_key: string;
  stage_name: string;
  kind: "image" | "tensor";
  description: string;
  parameters: Record<string, unknown>;
  stats: {
    width?: number;
    height?: number;
    mode?: string;
    format?: string;
    shape?: number[];
    dtype?: string;
    device?: string;
    numel?: number;
    memory_bytes?: number;
    min?: number;
    max?: number;
    mean?: number;
    std?: number;
    channel_stats?: ChannelStats[];
  };
  duration_ms: number;
  image_url: string | null;
  padding_overlay_url: string | null;
  channel_urls: string[];
}

export interface HistogramBin {
  bin_start: number;
  bin_end: number;
  bin_label: string;
  r: number;
  g: number;
  b: number;
}

export interface PreprocessingTraceResponse {
  trace_id: string;
  image_id: string;
  class_folder: string;
  class_display: string;
  stages: PreprocessingStageDTO[];
  histogram_before_norm: HistogramBin[];
  histogram_after_norm: HistogramBin[];
}

export interface TensorSliceResponse {
  trace_id: string;
  stage_number: number;
  stage_key: string;
  shape: number[];
  dtype: string;
  channel: number;
  row_start: number;
  row_count: number;
  col_start: number;
  col_count: number;
  values: number[][];
}

export interface TrainingEpochRecord {
  epoch: number;
  duration_seconds: number;
  learning_rates: number[];
  encoder_frozen: boolean;
  train_loss: number;
  val_loss: number;
  train_acc: number;
  val_acc: number;
  train_macro_f1: number;
  val_macro_f1: number;
  val_seg_dice: number | null;
  val_seg_iou: number | null;
  val_evaluated_masks: number;
}

export interface TrainingRunSummary {
  run_id: string;
  arch_key: string;
  smoke_test: boolean;
  epochs_completed: number;
  best_val_macro_f1: number;
  segmentation_supervised: boolean;
  best_checkpoint: string | null;
  latest_checkpoint: string | null;
  history: TrainingEpochRecord[];
}

export interface TrainingTaskStatus {
  task_id: string;
  status: "queued" | "running" | "completed" | "failed";
  arch_key: string;
  total_epochs: number;
  current_epoch: number;
  duration_seconds: number | null;
  history: TrainingEpochRecord[];
  logs: string[];
  error: string | null;
}

export interface EvaluationReport {
  eval_id: string;
  timestamp: string;
  checkpoint_path: string;
  arch_key: string;
  split: string;
  samples_evaluated: number;
  device: string;
  segmentation_supervised: boolean;
  classification: {
    accuracy: number;
    macro_precision: number;
    macro_recall: number;
    macro_f1: number;
    weighted_f1: number;
    per_class: Record<
      string,
      {
        display_name: string;
        precision: number;
        recall: number;
        f1: number;
        support: number;
      }
    >;
    confusion_matrix: number[][];
  };
  segmentation: {
    evaluated_masks: number;
    dice: number | null;
    iou: number | null;
    precision: number | null;
    recall: number | null;
    note?: string;
  };
  plots: {
    confusion_matrix: string;
    per_class_f1: string;
  };
}

export interface PredictionResponse {
  pred_id: string;
  filename: string;
  original_size: number[];
  original_mode: string;
  arch_key: string;
  checkpoint_path: string;
  predicted_class: string;
  predicted_display: string;
  confidence: number;
  class_probabilities: {
    class_idx: number;
    class_folder: string;
    class_display: string;
    probability: number;
  }[];
  segmentation_supervised: boolean;
  segmentation_mask_url: string | null;
  segmentation_overlay_url: string | null;
  segmentation_metrics: {
    foreground_pixels: number;
    foreground_percentage: number;
  } | null;
  segmentation_notice: string | null;
  uncertainty_notice: string;
  artifacts: {
    original_url: string;
    preprocessed_url: string;
    gradcam_heatmap_url: string;
    gradcam_overlay_url: string;
  };
}

export interface ExperimentRecord {
  experiment_id: string;
  stage: string;
  timestamp: string;
  status: string;
  dataset_version: string;
  model_architecture: string;
  config: Record<string, unknown>;
  hyperparameters: Record<string, unknown>;
  results: Record<string, unknown>;
  duration_seconds: number | null;
  error: string | null;
}

export interface DuplicateSummary {
  input_valid_images: number;
  unique_sha256_hashes: number;
  same_class_exact_duplicate_groups: number;
  cross_class_exact_conflict_groups: number;
  exact_duplicate_copies_removed: number;
  cleaned_candidates_after_exact_dedup: number;
  phash_threshold: number;
  near_duplicate_pairs_total: number;
  near_duplicate_status_counts: Record<string, number>;
  cross_class_near_duplicate_images_held: number;
  final_grouped_images_count: number;
  total_connected_component_groups: number;
  multi_image_connected_groups: number;
  max_connected_group_size: number;
  exclusion_counts: Record<string, number>;
  final_class_counts: Record<string, number>;
  accounting_check_passed: boolean;
}

export interface ExactDuplicateGroup {
  exact_group_id: string;
  sha256: string;
  group_size: number;
  is_cross_class: boolean;
  members: {
    image_id: string;
    filename: string;
    class_folder: string;
    class_display: string;
    image_url: string;
  }[];
}

export interface NearDuplicatePair {
  pair_id: string;
  image_id_a: string;
  image_id_b: string;
  class_a: string;
  class_b: string;
  phash_a: string;
  phash_b: string;
  hamming_distance: number;
  is_cross_class: boolean;
  review_status: string;
  image_url_a: string;
  image_url_b: string;
}

export interface SplittingSummaryResponse {
  split: {
    seed: number;
    total_images: number;
    total_groups: number;
    split_counts: Record<string, number>;
    split_percentages: Record<string, number>;
    split_group_counts: Record<string, number>;
    class_split_distribution: Record<
      string,
      {
        train: number;
        val: number;
        test: number;
        total: number;
        train_pct: number;
        val_pct: number;
        test_pct: number;
      }
    >;
    integrity: {
      row_count_matches_input: boolean;
      zero_overlaps: boolean;
      overlap_counts: Record<string, number>;
    };
  };
  class_imbalance: {
    strategy: string;
    combined_with_weighted_sampler: boolean;
    rationale: string;
    imbalance_ratio_max_min: number;
    class_counts: Record<string, number>;
    class_weights: Record<string, number>;
  } | null;
}

export interface AugmentationPreviewResponse {
  run_id: string;
  image_id: string;
  assigned_split: string | null;
  training_only_policy: string;
  variants: {
    variant_key: string;
    label: string;
    parameters: Record<string, unknown>;
    image_url: string;
  }[];
}

export interface SegmentationResearchSummary {
  total_sampled: number;
  classes_covered: number;
  verified_count: number;
  unverified_generated_count: number;
  rejected_count: number;
  healthy_mean_fg_pct_unverified: number;
  diseased_mean_fg_pct_unverified: number;
  algorithm_summary: Record<
    string,
    { mean_execution_ms: number; mean_foreground_pct: number }
  >;
}

export interface SegmentationSampleItem {
  image_id: string;
  class_folder: string;
  class_display: string;
  mask_status: string;
  mask_verified: boolean;
  foreground_pct_hsv_lab: number;
  foreground_pct_otsu: number;
  foreground_pct_grabcut: number;
  notes: string;
}

export interface SegmentationCompareResponse {
  run_id: string;
  image_id: string;
  class_folder: string;
  class_display: string;
  original_url: string;
  mask_status: string;
  mask_verified: boolean;
  verified_mask_url: string | null;
  verified_overlay_url: string | null;
  verified_metrics: {
    height: number;
    width: number;
    foreground_pixels: number;
    background_pixels: number;
    foreground_percentage: number;
  } | null;
  algorithms: {
    algorithm_key: string;
    parameters: Record<string, unknown>;
    execution_ms: number;
    metrics: {
      height: number;
      width: number;
      foreground_pixels: number;
      background_pixels: number;
      foreground_percentage: number;
    };
    mask_url: string;
    overlay_url: string;
  }[];
}

export interface ModelBenchmarkEntry {
  arch_key: string;
  label: string;
  benchmark: {
    params: {
      total_params: number;
      trainable_params: number;
      frozen_params: number;
    };
    cpu_fwd_bwd_bs8_ms: number;
    cuda_fwd_bwd_bs8_ms: number | null;
    cuda_peak_vram_mb_bs8: number | null;
  } | null;
}

export interface ModelArchitectureSummary {
  arch_key: string;
  arch_label: string;
  encoder_frozen: boolean;
  input_shape: number[];
  supports_segmentation: boolean;
  parameter_summary: {
    total_params: number;
    trainable_params: number;
    frozen_params: number;
  };
  classification_output_shape: number[];
  segmentation_output_shape: number[] | null;
  feature_map_shapes: Record<string, number[]>;
  skip_connections: { from: string; to: string }[];
  layers: {
    layer_name: string;
    layer_type: string;
    input_shapes: number[][];
    output_shapes: number[][];
    total_params: number;
    trainable_params: number;
    trainable: boolean | null;
  }[];
}

export interface FeatureMapLayerMeta {
  layer_key: string;
  ndim: number;
  shape: number[];
  dtype: string;
  device: string;
  numel: number;
  memory_bytes: number;
  min: number;
  max: number;
  mean: number;
  std: number;
  histogram: { bin_label: string; count: number }[];
}

export interface FeatureMapExtractResponse {
  session_id: string;
  arch_key: string;
  arch_label: string;
  image_id: string;
  device_used: string;
  layers: FeatureMapLayerMeta[];
}

export interface FeatureMapChannelsResponse {
  session_id: string;
  layer_key: string;
  shape: number[];
  total_channels: number;
  page: number;
  page_size: number;
  total_pages: number;
  channels: {
    channel_idx: number;
    min: number;
    max: number;
    mean: number;
    std: number;
    heatmap_url: string;
  }[];
}

export interface FeatureTensorSliceResponse {
  session_id: string;
  layer_key: string;
  ndim: number;
  shape: number[];
  dtype: string;
  batch_idx: number;
  channel: number;
  row_start: number;
  row_count: number;
  col_start: number;
  col_count: number;
  values: number[][];
}

export interface TrainingEpochRecord {
  epoch: number;
  duration_seconds: number;
  learning_rates: number[];
  encoder_frozen: boolean;
  train_loss: number;
  val_loss: number;
  train_acc: number;
  val_acc: number;
  train_macro_f1: number;
  val_macro_f1: number;
  val_seg_dice: number | null;
  val_seg_iou: number | null;
  val_evaluated_masks: number;
}

export interface TrainingRunSummary {
  run_id: string;
  arch_key: string;
  smoke_test: boolean;
  epochs_completed: number;
  best_val_macro_f1: number;
  segmentation_supervised: boolean;
  best_checkpoint: string | null;
  latest_checkpoint: string | null;
  history: TrainingEpochRecord[];
}

export interface TrainingTaskStatus {
  task_id: string;
  status: "queued" | "running" | "completed" | "failed";
  arch_key: string;
  total_epochs: number;
  current_epoch: number;
  duration_seconds: number | null;
  history: TrainingEpochRecord[];
  logs: string[];
  error: string | null;
}

export interface EvaluationReport {
  eval_id: string;
  timestamp: string;
  checkpoint_path: string;
  arch_key: string;
  split: string;
  samples_evaluated: number;
  device: string;
  segmentation_supervised: boolean;
  classification: {
    accuracy: number;
    macro_precision: number;
    macro_recall: number;
    macro_f1: number;
    weighted_f1: number;
    per_class: Record<
      string,
      {
        display_name: string;
        precision: number;
        recall: number;
        f1: number;
        support: number;
      }
    >;
    confusion_matrix: number[][];
  };
  segmentation: {
    evaluated_masks: number;
    dice: number | null;
    iou: number | null;
    precision: number | null;
    recall: number | null;
    note?: string;
  };
  plots: {
    confusion_matrix: string;
    per_class_f1: string;
  };
}

export interface PredictionResponse {
  pred_id: string;
  filename: string;
  original_size: number[];
  original_mode: string;
  arch_key: string;
  checkpoint_path: string;
  predicted_class: string;
  predicted_display: string;
  confidence: number;
  class_probabilities: {
    class_idx: number;
    class_folder: string;
    class_display: string;
    probability: number;
  }[];
  segmentation_supervised: boolean;
  segmentation_mask_url: string | null;
  segmentation_overlay_url: string | null;
  segmentation_metrics: {
    foreground_pixels: number;
    foreground_percentage: number;
  } | null;
  segmentation_notice: string | null;
  uncertainty_notice: string;
  artifacts: {
    original_url: string;
    preprocessed_url: string;
    gradcam_heatmap_url: string;
    gradcam_overlay_url: string;
  };
}
