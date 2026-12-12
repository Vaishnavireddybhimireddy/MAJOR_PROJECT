import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api";
import type { PredictionResponse, TrainingRunSummary } from "../types";

export function PredictionStudioPage() {
  const [runs, setRuns] = useState<TrainingRunSummary[]>([]);
  const [checkpointPath, setCheckpointPath] = useState<string>("");
  const [file, setFile] = useState<File | null>(null);
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .trainingRuns()
      .then((res) => {
        setRuns(res);
        if (res.length > 0 && res[0].best_checkpoint) {
          setCheckpointPath(res[0].best_checkpoint);
        }
      })
      .catch((err) => setError(err instanceof Error ? err.message : String(err)));
  }, []);

  const handlePredict = async () => {
    if (!file || !checkpointPath) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.predictImage(file, checkpointPath, "auto");
      setPrediction(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Prediction & Grad-CAM Explainability Studio</h1>
          <p className="page-subtitle">
            Upload a wheat leaf image to inspect preprocessing, 9-class probabilities, Grad-CAM focus, and supervised segmentation.
          </p>
        </div>
      </div>

      <div className="card" style={{ marginBottom: 16 }}>
        <div className="controls-row" style={{ marginBottom: 0 }}>
          <input
            type="file"
            accept="image/*"
            className="input"
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          />
          <select
            className="select"
            value={checkpointPath}
            onChange={(e) => setCheckpointPath(e.target.value)}
            style={{ minWidth: 280 }}
          >
            {runs
              .filter((r) => r.best_checkpoint)
              .map((r) => (
                <option key={r.run_id} value={r.best_checkpoint!}>
                  {r.run_id} ({r.arch_key}, seg_supervised={String(r.segmentation_supervised)})
                </option>
              ))}
          </select>
          <button
            className="btn btn-primary"
            onClick={handlePredict}
            disabled={loading || !file || !checkpointPath}
          >
            {loading ? "Running Inference..." : "Predict & Explain"}
          </button>
        </div>
      </div>

      {error && <div className="error-banner">{error}</div>}

      {prediction && (
        <>
          <div className="grid-4">
            <div className="card">
              <div className="metric-label">Predicted Disease</div>
              <div className="metric-value" style={{ fontSize: "1.2rem" }}>
                {prediction.predicted_display}
              </div>
              <div className="metric-foot">{prediction.arch_key}</div>
            </div>
            <div className="card">
              <div className="metric-label">Top Confidence</div>
              <div className="metric-value">{(prediction.confidence * 100).toFixed(2)}%</div>
              <div className="metric-foot">
                Input: {prediction.original_size[0]}×{prediction.original_size[1]} ({prediction.original_mode})
              </div>
            </div>
            <div className="card">
              <div className="metric-label">Segmentation Supervision</div>
              <div className="metric-value" style={{ fontSize: "1.1rem" }}>
                {prediction.segmentation_supervised ? "SUPERVISED" : "NOT TRAINED"}
              </div>
              <div className="metric-foot">
                {prediction.segmentation_metrics
                  ? `FG ${prediction.segmentation_metrics.foreground_percentage}%`
                  : "Withheld safely"}
              </div>
            </div>
            <div className="card">
              <div className="metric-label">Model Uncertainty Note</div>
              <div className="metric-foot" style={{ marginTop: 6 }}>
                {prediction.uncertainty_notice}
              </div>
            </div>
          </div>

          {prediction.segmentation_notice && (
            <div className="card" style={{ marginBottom: 16, background: "#fef3c7" }}>
              <strong>Segmentation Notice:</strong> {prediction.segmentation_notice}
            </div>
          )}

          <div className="grid-2">
            <div className="card">
              <h3 className="card-title">Visual Inference & Grad-CAM</h3>
              <div className="grid-2" style={{ marginBottom: 0 }}>
                <div className="preview-box">
                  <span className="metric-label">Original Upload</span>
                  <img src={prediction.artifacts.original_url} alt="Original" />
                </div>
                <div className="preview-box">
                  <span className="metric-label">Preprocessed 256×256</span>
                  <img src={prediction.artifacts.preprocessed_url} alt="Preprocessed" />
                </div>
                <div className="preview-box">
                  <span className="metric-label">Grad-CAM Heatmap</span>
                  <img src={prediction.artifacts.gradcam_heatmap_url} alt="Grad-CAM Heatmap" />
                </div>
                <div className="preview-box">
                  <span className="metric-label">Grad-CAM Overlay</span>
                  <img src={prediction.artifacts.gradcam_overlay_url} alt="Grad-CAM Overlay" />
                </div>
                {prediction.segmentation_mask_url && prediction.segmentation_overlay_url && (
                  <>
                    <div className="preview-box">
                      <span className="metric-label">Predicted Lesion Mask</span>
                      <img src={prediction.segmentation_mask_url} alt="Segmentation Mask" />
                    </div>
                    <div className="preview-box">
                      <span className="metric-label">Segmentation Overlay</span>
                      <img src={prediction.segmentation_overlay_url} alt="Segmentation Overlay" />
                    </div>
                  </>
                )}
              </div>
            </div>

            <div className="card">
              <h3 className="card-title">9-Class Probability Distribution</h3>
              <div style={{ width: "100%", height: 340 }}>
                <ResponsiveContainer>
                  <BarChart
                    layout="vertical"
                    data={prediction.class_probabilities.map((p) => ({
                      name: p.class_display,
                      pct: Number((p.probability * 100).toFixed(2)),
                    }))}
                    margin={{ left: 95 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis type="number" domain={[0, 100]} unit="%" />
                    <YAxis type="category" dataKey="name" fontSize={11} width={140} />
                    <Tooltip />
                    <Bar dataKey="pct" fill="#0f766e" radius={[0, 4, 4, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
