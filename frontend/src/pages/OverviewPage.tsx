import { useEffect, useState } from "react";
import { api } from "../api";
import type {
  DatasetSummary,
  ExperimentRecord,
  HardwareResponse,
  PipelineStageInfo,
} from "../types";

export function OverviewPage({
  onNavigate,
}: {
  onNavigate: (tab: string) => void;
}) {
  const [hardware, setHardware] = useState<HardwareResponse | null>(null);
  const [summary, setSummary] = useState<DatasetSummary | null>(null);
  const [stages, setStages] = useState<PipelineStageInfo[]>([]);
  const [experiments, setExperiments] = useState<ExperimentRecord[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    Promise.allSettled([
      api.hardware(),
      api.datasetSummary(),
      api.pipelineStages(),
      api.experiments(),
    ]).then(([hwRes, sumRes, stgRes, expRes]) => {
      if (hwRes.status === "fulfilled") setHardware(hwRes.value);
      else setError(String(hwRes.reason));
      if (sumRes.status === "fulfilled") setSummary(sumRes.value);
      if (stgRes.status === "fulfilled") setStages(stgRes.value);
      if (expRes.status === "fulfilled") setExperiments(expRes.value);
    });
  }, []);

  const completedCount = stages.filter((s) => s.status === "completed").length;

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Wheat Disease Research Overview</h1>
          <p className="page-subtitle">
            End-to-end interactive ML workbench — real backend execution, zero mocked outputs.
          </p>
        </div>
        <div className="controls-row" style={{ marginBottom: 0 }}>
          <button className="btn btn-primary" onClick={() => onNavigate("pipeline")}>
            Open Pipeline Explorer
          </button>
          <button className="btn" onClick={() => onNavigate("preprocessing")}>
            Open 14-Stage Preprocessor
          </button>
        </div>
      </div>

      {error && <div className="error-banner">{error}</div>}

      <div className="grid-4">
        <div className="card">
          <div className="metric-label">Valid Raw Images</div>
          <div className="metric-value">
            {summary ? summary.valid_images_count.toLocaleString() : "—"}
          </div>
          <div className="metric-foot">
            {summary
              ? `${summary.detected_class_folder_count} classes • ${summary.corrupted_files_count} corrupted`
              : "Run inspection stage"}
          </div>
        </div>
        <div className="card">
          <div className="metric-label">Pipeline Stages</div>
          <div className="metric-value">
            {completedCount}/{stages.length || 8}
          </div>
          <div className="metric-foot">Completed stages tracked in experiments/</div>
        </div>
        <div className="card">
          <div className="metric-label">Compute Device</div>
          <div className="metric-value" style={{ fontSize: "1.1rem" }}>
            {hardware?.hardware.cuda_available
              ? hardware.hardware.gpu_name ?? "CUDA GPU"
              : "CPU"}
          </div>
          <div className="metric-foot">
            {hardware
              ? `PyTorch ${hardware.hardware.torch_version} • ${hardware.hardware.cpu_count_logical} threads`
              : "Loading hardware..."}
          </div>
        </div>
        <div className="card">
          <div className="metric-label">WSL2 Memory</div>
          <div className="metric-value">
            {hardware?.hardware.ram_total_gb
              ? `${hardware.hardware.ram_total_gb} GB`
              : "—"}
          </div>
          <div className="metric-foot">
            {hardware?.hardware.gpu_total_vram_mb
              ? `${hardware.hardware.gpu_total_vram_mb} MiB VRAM`
              : "CPU-safe defaults active"}
          </div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <h3 className="card-title">Pipeline Stage Readiness</h3>
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>Stage</th>
                  <th>Status</th>
                  <th>Duration</th>
                </tr>
              </thead>
              <tbody>
                {stages.map((st) => (
                  <tr key={st.stage_key}>
                    <td className="mono">{st.stage_number}</td>
                    <td>{st.stage_name}</td>
                    <td>
                      <span className={`badge badge-${st.status}`}>{st.status}</span>
                    </td>
                    <td className="mono">
                      {st.duration_seconds != null ? `${st.duration_seconds}s` : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="card">
          <h3 className="card-title">Recent Recorded Experiments</h3>
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Experiment ID</th>
                  <th>Stage</th>
                  <th>Status</th>
                  <th>Duration</th>
                </tr>
              </thead>
              <tbody>
                {experiments.slice(0, 8).map((exp) => (
                  <tr key={exp.experiment_id}>
                    <td className="mono">{exp.experiment_id}</td>
                    <td>{exp.stage}</td>
                    <td>
                      <span className={`badge badge-${exp.status}`}>{exp.status}</span>
                    </td>
                    <td className="mono">
                      {exp.duration_seconds != null ? `${exp.duration_seconds}s` : "—"}
                    </td>
                  </tr>
                ))}
                {experiments.length === 0 && (
                  <tr>
                    <td colSpan={4}>No experiments recorded yet.</td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
