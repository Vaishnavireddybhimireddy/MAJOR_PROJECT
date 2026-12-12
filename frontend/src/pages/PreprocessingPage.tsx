import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api";
import { TensorSliceInspector } from "../components/TensorSliceInspector";
import type { ImageManifestItem, PreprocessingTraceResponse } from "../types";

export function PreprocessingPage({
  initialImageId,
}: {
  initialImageId: string | null;
}) {
  const [samples, setSamples] = useState<ImageManifestItem[]>([]);
  const [imageId, setImageId] = useState<string>(initialImageId ?? "");
  const [targetSize, setTargetSize] = useState<number>(256);
  const [trace, setTrace] = useState<PreprocessingTraceResponse | null>(null);
  const [activeStageNum, setActiveStageNum] = useState<number>(1);
  const [selectedChannel, setSelectedChannel] = useState<number>(0);
  const [showTensorValues, setShowTensorValues] = useState<boolean>(true);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .datasetImages({ page: 1, page_size: 20 })
      .then((res) => {
        setSamples(res.items);
        if (!imageId && res.items.length > 0) {
          setImageId(res.items[0].image_id);
        }
      })
      .catch((err) => setError(err instanceof Error ? err.message : String(err)));
  }, []);

  useEffect(() => {
    if (initialImageId) {
      setImageId(initialImageId);
    }
  }, [initialImageId]);

  const runTrace = async (idToTrace: string) => {
    if (!idToTrace) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.tracePreprocessing(idToTrace, targetSize);
      setTrace(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (imageId) {
      runTrace(imageId);
    }
  }, [imageId]);

  const stage = trace?.stages.find((s) => s.stage_number === activeStageNum) ?? trace?.stages[0];

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">14-Stage Image Preprocessing Visualizer</h1>
          <p className="page-subtitle">
            Inspect every actual backend transformation from Pillow EXIF load to normalized (3, 256, 256) float32 tensor.
          </p>
        </div>
      </div>

      <div className="card" style={{ marginBottom: 16 }}>
        <div className="controls-row" style={{ marginBottom: 0 }}>
          <select
            className="select"
            value={imageId}
            onChange={(e) => setImageId(e.target.value)}
            style={{ minWidth: 280 }}
          >
            {samples.map((s) => (
              <option key={s.image_id} value={s.image_id}>
                {s.class_display} — {s.filename} ({s.width}×{s.height}, {s.color_mode})
              </option>
            ))}
            {imageId && !samples.some((s) => s.image_id === imageId) && (
              <option value={imageId}>{imageId}</option>
            )}
          </select>

          <input
            className="input mono"
            style={{ minWidth: 260, flex: 1 }}
            value={imageId}
            onChange={(e) => setImageId(e.target.value)}
            placeholder="Or enter exact image_id (e.g. Brown Rust/00000609.jpg)"
          />

          <label className="mono">
            Target:{" "}
            <select
              className="select"
              value={targetSize}
              onChange={(e) => setTargetSize(Number(e.target.value))}
            >
              <option value={256}>256×256</option>
              <option value={128}>128×128</option>
            </select>
          </label>

          <button className="btn btn-primary" onClick={() => runTrace(imageId)} disabled={loading}>
            {loading ? "Tracing..." : "Run 14-Stage Trace"}
          </button>
        </div>
      </div>

      {error && <div className="error-banner">{error}</div>}

      {trace && stage && (
        <div className="stage-layout">
          <div className="stage-list">
            {trace.stages.map((st) => (
              <button
                key={st.stage_number}
                className={`stage-item-btn ${st.stage_number === stage.stage_number ? "active" : ""}`}
                onClick={() => setActiveStageNum(st.stage_number)}
              >
                <span>
                  <span className="mono">{String(st.stage_number).padStart(2, "0")}.</span>{" "}
                  {st.stage_name}
                </span>
                <span className="badge badge-not_run">{st.kind}</span>
              </button>
            ))}
          </div>

          <div className="card">
            <div className="page-header" style={{ marginBottom: 12 }}>
              <div>
                <h2 style={{ margin: 0 }}>
                  Stage {stage.stage_number}: {stage.stage_name}
                </h2>
                <p className="page-subtitle">{stage.description}</p>
              </div>
              <span className="badge badge-completed">{stage.duration_ms} ms</span>
            </div>

            {stage.kind === "image" && (
              <>
                <div className="grid-4">
                  <div className="card" style={{ background: "#f8fafc" }}>
                    <div className="metric-label">Dimensions</div>
                    <div className="metric-value" style={{ fontSize: "1.2rem" }}>
                      {stage.stats.width}×{stage.stats.height}
                    </div>
                  </div>
                  <div className="card" style={{ background: "#f8fafc" }}>
                    <div className="metric-label">Color Mode</div>
                    <div className="metric-value" style={{ fontSize: "1.2rem" }}>
                      {stage.stats.mode}
                    </div>
                  </div>
                  <div className="card" style={{ background: "#f8fafc" }}>
                    <div className="metric-label">Format</div>
                    <div className="metric-value" style={{ fontSize: "1.2rem" }}>
                      {stage.stats.format}
                    </div>
                  </div>
                  <div className="card" style={{ background: "#f8fafc" }}>
                    <div className="metric-label">Class</div>
                    <div className="metric-value" style={{ fontSize: "1rem" }}>
                      {trace.class_display}
                    </div>
                  </div>
                </div>

                <div className="grid-2">
                  {stage.image_url && (
                    <div className="preview-box">
                      <span className="metric-label">Stage Output Image</span>
                      <img src={stage.image_url} alt={stage.stage_name} />
                    </div>
                  )}
                  {stage.padding_overlay_url && (
                    <div className="preview-box">
                      <span className="metric-label">
                        Padding Region Overlay (Amber = ImageNet Mean Pad)
                      </span>
                      <img src={stage.padding_overlay_url} alt="Padding Overlay" />
                    </div>
                  )}
                </div>
              </>
            )}

            {stage.kind === "tensor" && stage.stats.shape && (
              <>
                <div className="grid-4">
                  <div className="card" style={{ background: "#f8fafc" }}>
                    <div className="metric-label">Shape</div>
                    <div className="metric-value" style={{ fontSize: "1.15rem" }}>
                      [{stage.stats.shape.join(", ")}]
                    </div>
                  </div>
                  <div className="card" style={{ background: "#f8fafc" }}>
                    <div className="metric-label">Dtype & Device</div>
                    <div className="metric-value" style={{ fontSize: "1rem" }}>
                      {stage.stats.dtype}
                    </div>
                    <div className="metric-foot">{stage.stats.device}</div>
                  </div>
                  <div className="card" style={{ background: "#f8fafc" }}>
                    <div className="metric-label">Min / Max</div>
                    <div className="metric-value" style={{ fontSize: "1rem" }}>
                      {stage.stats.min} / {stage.stats.max}
                    </div>
                    <div className="metric-foot">
                      mean {stage.stats.mean} • std {stage.stats.std}
                    </div>
                  </div>
                  <div className="card" style={{ background: "#f8fafc" }}>
                    <div className="metric-label">Memory</div>
                    <div className="metric-value" style={{ fontSize: "1.15rem" }}>
                      {((stage.stats.memory_bytes ?? 0) / 1024).toFixed(1)} KB
                    </div>
                    <div className="metric-foot">
                      {stage.stats.numel?.toLocaleString()} elements
                    </div>
                  </div>
                </div>

                {stage.stats.channel_stats && (
                  <div className="table-scroll" style={{ marginBottom: 14 }}>
                    <table className="data-table mono">
                      <thead>
                        <tr>
                          <th>Channel</th>
                          <th>Min</th>
                          <th>Max</th>
                          <th>Mean</th>
                          <th>Std</th>
                        </tr>
                      </thead>
                      <tbody>
                        {stage.stats.channel_stats.map((cs) => (
                          <tr key={cs.channel}>
                            <td>
                              {cs.channel} ({["R", "G", "B"][cs.channel] ?? "Ch"})
                            </td>
                            <td>{cs.min}</td>
                            <td>{cs.max}</td>
                            <td>{cs.mean}</td>
                            <td>{cs.std}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}

                {stage.channel_urls.length > 0 && (
                  <div className="card" style={{ marginBottom: 14, background: "#f8fafc" }}>
                    <div className="controls-row">
                      <span className="metric-label">Channel Visualization</span>
                      {[0, 1, 2].map((ch) => (
                        <button
                          key={ch}
                          className={`btn ${selectedChannel === ch ? "btn-primary" : ""}`}
                          onClick={() => setSelectedChannel(ch)}
                        >
                          Channel {ch} ({["R", "G", "B"][ch]})
                        </button>
                      ))}
                    </div>
                    <div className="preview-box">
                      <img
                        src={stage.channel_urls[selectedChannel]}
                        alt={`Channel ${selectedChannel}`}
                      />
                    </div>
                  </div>
                )}

                <div className="card" style={{ marginBottom: 14 }}>
                  <div className="controls-row">
                    <span className="metric-label">Actual Numerical Tensor Values (Paginated)</span>
                    <button
                      className="btn"
                      onClick={() => setShowTensorValues((v) => !v)}
                    >
                      {showTensorValues ? "Hide Values" : "Expand Values"}
                    </button>
                  </div>
                  {showTensorValues && (
                    <TensorSliceInspector
                      traceId={trace.trace_id}
                      stageNumber={stage.stage_number}
                      shape={stage.stats.shape}
                    />
                  )}
                </div>
              </>
            )}

            <div style={{ marginTop: 12 }}>
              <div className="metric-label" style={{ marginBottom: 6 }}>
                Stage Parameters
              </div>
              <pre className="log-box" style={{ maxHeight: 150 }}>
                {JSON.stringify(stage.parameters, null, 2)}
              </pre>
            </div>

            {stage.stage_number >= 13 && (
              <div className="grid-2" style={{ marginTop: 16, marginBottom: 0 }}>
                <div className="card">
                  <h4 className="card-title">Before Normalization ([0, 1])</h4>
                  <div style={{ width: "100%", height: 220 }}>
                    <ResponsiveContainer>
                      <BarChart data={trace.histogram_before_norm}>
                        <CartesianGrid strokeDasharray="3 3" />
                        <XAxis dataKey="bin_label" fontSize={10} />
                        <YAxis />
                        <Tooltip />
                        <Legend />
                        <Bar dataKey="r" fill="#ef4444" name="R" />
                        <Bar dataKey="g" fill="#22c55e" name="G" />
                        <Bar dataKey="b" fill="#3b82f6" name="B" />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
                <div className="card">
                  <h4 className="card-title">After ImageNet Normalization</h4>
                  <div style={{ width: "100%", height: 220 }}>
                    <ResponsiveContainer>
                      <BarChart data={trace.histogram_after_norm}>
                        <CartesianGrid strokeDasharray="3 3" />
                        <XAxis dataKey="bin_label" fontSize={10} />
                        <YAxis />
                        <Tooltip />
                        <Legend />
                        <Bar dataKey="r" fill="#ef4444" name="R" />
                        <Bar dataKey="g" fill="#22c55e" name="G" />
                        <Bar dataKey="b" fill="#3b82f6" name="B" />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
