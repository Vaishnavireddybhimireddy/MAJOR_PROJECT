import type {
  AugmentationPreviewResponse,
  DatasetSummary,
  DuplicateSummary,
  EvaluationReport,
  ExactDuplicateGroup,
  ExperimentRecord,
  FeatureMapChannelsResponse,
  FeatureMapExtractResponse,
  FeatureTensorSliceResponse,
  HardwareResponse,
  HealthResponse,
  ModelArchitectureSummary,
  ModelBenchmarkEntry,
  NearDuplicatePair,
  PaginatedImagesResponse,
  PipelineStageInfo,
  PredictionResponse,
  PreprocessingTraceResponse,
  SegmentationCompareResponse,
  SegmentationResearchSummary,
  SegmentationSampleItem,
  SplittingSummaryResponse,
  TaskStatusResponse,
  TensorSliceResponse,
  TrainingRunSummary,
  TrainingTaskStatus,
} from "./types";

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`HTTP ${res.status}: ${text}`);
  }
  return (await res.json()) as T;
}

export const api = {
  health: () => fetchJson<HealthResponse>("/api/health"),
  hardware: () => fetchJson<HardwareResponse>("/api/hardware"),
  pipelineStages: () => fetchJson<PipelineStageInfo[]>("/api/pipeline/stages"),
  runStage: (stageKey: string, parameters: Record<string, unknown> = {}) =>
    fetchJson<TaskStatusResponse>(`/api/pipeline/run/${stageKey}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ parameters }),
    }),
  taskStatus: (taskId: string) =>
    fetchJson<TaskStatusResponse>(`/api/pipeline/tasks/${taskId}`),
  datasetSummary: () => fetchJson<DatasetSummary>("/api/dataset/summary"),
  datasetImages: (params: {
    class_folder?: string;
    split?: string;
    search?: string;
    page?: number;
    page_size?: number;
  }) => {
    const qs = new URLSearchParams();
    if (params.class_folder) qs.set("class_folder", params.class_folder);
    if (params.split) qs.set("split", params.split);
    if (params.search) qs.set("search", params.search);
    qs.set("page", String(params.page ?? 1));
    qs.set("page_size", String(params.page_size ?? 18));
    return fetchJson<PaginatedImagesResponse>(`/api/dataset/images?${qs.toString()}`);
  },
  tracePreprocessing: (imageId: string, targetSize = 256) =>
    fetchJson<PreprocessingTraceResponse>("/api/preprocessing/trace", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_id: imageId, target_size: targetSize }),
    }),
  tensorSlice: (params: {
    trace_id: string;
    stage_number: number;
    channel: number;
    row_start: number;
    row_count: number;
    col_start: number;
    col_count: number;
  }) => {
    const qs = new URLSearchParams({
      trace_id: params.trace_id,
      stage_number: String(params.stage_number),
      channel: String(params.channel),
      row_start: String(params.row_start),
      row_count: String(params.row_count),
      col_start: String(params.col_start),
      col_count: String(params.col_count),
    });
    return fetchJson<TensorSliceResponse>(`/api/preprocessing/tensor-slice?${qs.toString()}`);
  },
  experiments: () => fetchJson<ExperimentRecord[]>("/api/experiments"),
  duplicatesSummary: () => fetchJson<DuplicateSummary>("/api/duplicates/summary"),
  exactDuplicates: (page = 1, pageSize = 10) =>
    fetchJson<{
      total_groups: number;
      page: number;
      page_size: number;
      total_pages: number;
      groups: ExactDuplicateGroup[];
    }>(`/api/duplicates/exact?page=${page}&page_size=${pageSize}`),
  nearDuplicates: (params: {
    status?: string;
    cross_class_only?: boolean;
    page?: number;
    page_size?: number;
  }) => {
    const qs = new URLSearchParams();
    if (params.status) qs.set("status", params.status);
    if (params.cross_class_only) qs.set("cross_class_only", "true");
    qs.set("page", String(params.page ?? 1));
    qs.set("page_size", String(params.page_size ?? 12));
    return fetchJson<{
      total: number;
      page: number;
      page_size: number;
      total_pages: number;
      items: NearDuplicatePair[];
    }>(`/api/duplicates/near?${qs.toString()}`);
  },
  recordDuplicateDecision: (key: string, decision: "confirmed" | "uncertain" | "rejected", notes = "") =>
    fetchJson<{ key: string; decision: string; updated_near_rows: number }>(
      "/api/duplicates/decision",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ key, decision, notes }),
      }
    ),
  splittingSummary: () => fetchJson<SplittingSummaryResponse>("/api/splitting/summary"),
  triggerSplit: (seed: number, confirmOverwrite: boolean) =>
    fetchJson<TaskStatusResponse>("/api/splitting/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ seed, confirm_overwrite: confirmOverwrite }),
    }),
  previewAugmentations: (params: {
    image_id: string;
    rotation_angle: number;
    brightness_delta: number;
    contrast_delta: number;
    saturation_delta: number;
    seed: number;
  }) =>
    fetchJson<AugmentationPreviewResponse>("/api/augmentation/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    }),
  segmentationSummary: () =>
    fetchJson<SegmentationResearchSummary>("/api/segmentation/summary"),
  segmentationSamples: (params: {
    class_folder?: string;
    mask_status?: string;
    page?: number;
    page_size?: number;
  }) => {
    const qs = new URLSearchParams();
    if (params.class_folder) qs.set("class_folder", params.class_folder);
    if (params.mask_status) qs.set("mask_status", params.mask_status);
    qs.set("page", String(params.page ?? 1));
    qs.set("page_size", String(params.page_size ?? 20));
    return fetchJson<{
      total: number;
      page: number;
      page_size: number;
      total_pages: number;
      items: SegmentationSampleItem[];
    }>(`/api/segmentation/samples?${qs.toString()}`);
  },
  segmentationCompare: (params: {
    image_id: string;
    kernel_size?: number;
    lab_a_thresh?: number;
    sat_min?: number;
    grabcut_iters?: number;
  }) =>
    fetchJson<SegmentationCompareResponse>("/api/segmentation/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    }),
  segmentationSaveMask: (params: {
    image_id: string;
    status: "verified" | "unverified_generated" | "rejected";
    algorithm_key?: string;
    mask_data_url?: string;
    empty_healthy_mask?: boolean;
    notes?: string;
  }) =>
    fetchJson<{
      image_id: string;
      mask_status: string;
      mask_verified: boolean;
      verified_mask_path: string;
    }>("/api/segmentation/save-mask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    }),
  listModels: () =>
    fetchJson<{ architectures: ModelBenchmarkEntry[] }>("/api/models/list"),
  modelArchitecture: (archKey: string, freezeEncoder: boolean) =>
    fetchJson<ModelArchitectureSummary>(
      `/api/models/architecture?arch_key=${encodeURIComponent(archKey)}&freeze_encoder=${freezeEncoder}`
    ),
  extractFeatureMaps: (params: {
    arch_key: string;
    image_id: string;
    pretrained: boolean;
    device_preference: string;
  }) =>
    fetchJson<FeatureMapExtractResponse>("/api/models/feature-maps/extract", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    }),
  featureMapChannels: (sessionId: string, layerKey: string, page = 1, pageSize = 12) =>
    fetchJson<FeatureMapChannelsResponse>(
      `/api/models/feature-maps/channels?session_id=${encodeURIComponent(sessionId)}&layer_key=${encodeURIComponent(layerKey)}&page=${page}&page_size=${pageSize}`
    ),
  featureMapSlice: (params: {
    session_id: string;
    layer_key: string;
    batch_idx: number;
    channel: number;
    row_start: number;
    row_count: number;
    col_start: number;
    col_count: number;
  }) => {
    const qs = new URLSearchParams({
      session_id: params.session_id,
      layer_key: params.layer_key,
      batch_idx: String(params.batch_idx),
      channel: String(params.channel),
      row_start: String(params.row_start),
      row_count: String(params.row_count),
      col_start: String(params.col_start),
      col_count: String(params.col_count),
    });
    return fetchJson<FeatureTensorSliceResponse>(`/api/models/feature-maps/slice?${qs.toString()}`);
  },
  trainingRuns: () => fetchJson<TrainingRunSummary[]>("/api/training/runs"),
  startTraining: (params: Record<string, unknown>) =>
    fetchJson<TrainingTaskStatus>("/api/training/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    }),
  trainingTaskStatus: (taskId: string) =>
    fetchJson<TrainingTaskStatus>(`/api/training/tasks/${taskId}`),
  evaluationResults: () => fetchJson<EvaluationReport[]>("/api/evaluation/results"),
  runEvaluation: (params: {
    checkpoint_path: string;
    split: "val" | "test";
    allow_test_eval: boolean;
    batch_size: number;
    smoke_test_limit?: number | null;
    device_preference: string;
  }) =>
    fetchJson<EvaluationReport>("/api/evaluation/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    }),
  predictImage: async (file: File, checkpointPath: string, devicePreference = "auto") => {
    const form = new FormData();
    form.append("file", file);
    form.append("checkpoint_path", checkpointPath);
    form.append("device_preference", devicePreference);
    const res = await fetch("/api/predict", { method: "POST", body: form });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}: ${await res.text()}`);
    }
    return (await res.json()) as PredictionResponse;
  },
};
