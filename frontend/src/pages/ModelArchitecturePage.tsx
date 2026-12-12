import { useEffect, useState } from "react";
import { api } from "../api";
import type { ModelArchitectureSummary, ModelBenchmarkEntry } from "../types";

export function ModelArchitecturePage() {
  const [models, setModels] = useState<ModelBenchmarkEntry[]>([]);
  const [archKey, setArchKey] = useState<string>("multitask_unet");
  const [freezeEncoder, setFreezeEncoder] = useState<boolean>(false);
  const [summary, setSummary] = useState<ModelArchitectureSummary | null>(null);
  const [layerFilter, setLayerFilter] = useState<string>("");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .listModels()
      .then((res) => setModels(res.architectures))
      .catch((err) => setError(err instanceof Error ? err.message : String(err)));
  }, []);

  useEffect(() => {
    setError(null);
    api
      .modelArchitecture(archKey, freezeEncoder)
      .then(setSummary)
      .catch((err) => setError(err instanceof Error ? err.message : String(err)));
  }, [archKey, freezeEncoder]);

  const filteredLayers =
    summary?.layers.filter(
      (l) =>
        !layerFilter ||
        l.layer_name.toLowerCase().includes(layerFilter.toLowerCase()) ||
        l.layer_type.toLowerCase().includes(layerFilter.toLowerCase())
    ) ?? [];

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Model Architecture Explorer</h1>
          <p className="page-subtitle">
            Hook-verified layer shapes, parameter counts, skip connections, and baseline-vs-proposed comparisons.
          </p>
        </div>
      </div>

      {error && <div className="error-banner">{error}</div>}

      <div className="card" style={{ marginBottom: 16 }}>
        <h3 className="card-title">Baseline vs Proposed Model Comparison (BS=8, 256×256)</h3>
        <div className="table-scroll">
          <table className="data-table mono">
            <thead>
              <tr>
                <th>Architecture</th>
                <th>Total Params</th>
                <th>CPU Fwd+Bwd (ms)</th>
                <th>RTX A500 CUDA (ms)</th>
                <th>Peak VRAM (MB)</th>
              </tr>
            </thead>
            <tbody>
              {models.map((m) => (
                <tr key={m.arch_key}>
                  <td>{m.label}</td>
                  <td>{m.benchmark?.params.total_params.toLocaleString() ?? "—"}</td>
                  <td>{m.benchmark?.cpu_fwd_bwd_bs8_ms ?? "—"}</td>
                  <td>{m.benchmark?.cuda_fwd_bwd_bs8_ms ?? "—"}</td>
                  <td>{m.benchmark?.cuda_peak_vram_mb_bs8 ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="card" style={{ marginBottom: 16 }}>
        <div className="controls-row" style={{ marginBottom: 0 }}>
          <select
            className="select"
            value={archKey}
            onChange={(e) => setArchKey(e.target.value)}
          >
            {models.map((m) => (
              <option key={m.arch_key} value={m.arch_key}>
                {m.label}
              </option>
            ))}
          </select>
          <label className="mono">
            <input
              type="checkbox"
              checked={freezeEncoder}
              onChange={(e) => setFreezeEncoder(e.target.checked)}
            />{" "}
            Freeze EfficientNet-B0 Backbone (Stage 1 Transfer Learning)
          </label>
        </div>
      </div>

      {summary && (
        <>
          <div className="grid-4">
            <div className="card">
              <div className="metric-label">Total Parameters</div>
              <div className="metric-value">
                {summary.parameter_summary.total_params.toLocaleString()}
              </div>
              <div className="metric-foot">
                Trainable: {summary.parameter_summary.trainable_params.toLocaleString()}
              </div>
            </div>
            <div className="card">
              <div className="metric-label">Frozen Parameters</div>
              <div className="metric-value">
                {summary.parameter_summary.frozen_params.toLocaleString()}
              </div>
              <div className="metric-foot">
                Encoder {summary.encoder_frozen ? "FROZEN" : "TRAINABLE"}
              </div>
            </div>
            <div className="card">
              <div className="metric-label">Classification Output</div>
              <div className="metric-value" style={{ fontSize: "1.2rem" }}>
                [{summary.classification_output_shape.join(", ")}]
              </div>
              <div className="metric-foot">9-class raw logits</div>
            </div>
            <div className="card">
              <div className="metric-label">Segmentation Output</div>
              <div className="metric-value" style={{ fontSize: "1.2rem" }}>
                {summary.segmentation_output_shape
                  ? `[${summary.segmentation_output_shape.join(", ")}]`
                  : "Disabled"}
              </div>
              <div className="metric-foot">
                {summary.supports_segmentation ? "Enhanced U-Net decoder" : "Classification-only"}
              </div>
            </div>
          </div>

          <div className="card" style={{ marginBottom: 16 }}>
            <h3 className="card-title">Multi-Scale Pipeline Flow</h3>
            <div className="controls-row" style={{ flexWrap: "wrap" }}>
              <span className="badge badge-not_run">Input [1, 3, 256, 256]</span>
              <span>→</span>
              <span className="badge badge-completed">
                EfficientNet-B0 Encoder (C1..C5)
              </span>
              {archKey !== "efficientnet_b0" && (
                <>
                  <span>→</span>
                  <span className="badge badge-running">CBAM Attention (C3, C4, C5)</span>
                </>
              )}
              <span>→</span>
              <span className="badge badge-completed">
                GAP + Linear Head [{summary.classification_output_shape.join(", ")}]
              </span>
              {summary.supports_segmentation && (
                <>
                  <span>+</span>
                  <span className="badge badge-completed">
                    Enhanced U-Net Decoder [1, 1, 256, 256]
                  </span>
                </>
              )}
            </div>
            {summary.skip_connections.length > 0 && (
              <div className="mono" style={{ marginTop: 8 }}>
                Skip Connections:{" "}
                {summary.skip_connections
                  .map((s) => `${s.from} → ${s.to}`)
                  .join(" | ")}
              </div>
            )}
          </div>

          <div className="card">
            <div className="controls-row" style={{ justifyContent: "space-between" }}>
              <h3 className="card-title" style={{ margin: 0 }}>
                Instrumented Layer Graph ({filteredLayers.length} modules)
              </h3>
              <input
                className="input"
                placeholder="Filter by layer name or type..."
                value={layerFilter}
                onChange={(e) => setLayerFilter(e.target.value)}
              />
            </div>
            <div className="table-scroll" style={{ maxHeight: 420, overflowY: "auto" }}>
              <table className="data-table mono">
                <thead>
                  <tr>
                    <th>Layer Name</th>
                    <th>Type</th>
                    <th>Input Shape</th>
                    <th>Output Shape</th>
                    <th>Params</th>
                    <th>Trainable</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredLayers.map((l, idx) => (
                    <tr key={`${l.layer_name}-${idx}`}>
                      <td>{l.layer_name}</td>
                      <td>{l.layer_type}</td>
                      <td>{JSON.stringify(l.input_shapes)}</td>
                      <td>{JSON.stringify(l.output_shapes)}</td>
                      <td>{l.total_params.toLocaleString()}</td>
                      <td>
                        {l.trainable === null
                          ? "—"
                          : l.trainable
                          ? "Yes"
                          : "Frozen"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
