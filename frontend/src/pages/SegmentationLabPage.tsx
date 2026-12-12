import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import type {
  SegmentationCompareResponse,
  SegmentationResearchSummary,
  SegmentationSampleItem,
} from "../types";

export function SegmentationLabPage() {
  const [summary, setSummary] = useState<SegmentationResearchSummary | null>(null);
  const [samples, setSamples] = useState<SegmentationSampleItem[]>([]);
  const [selectedId, setSelectedId] = useState<string>("");
  const [comparison, setComparison] = useState<SegmentationCompareResponse | null>(null);
  const [labAThresh, setLabAThresh] = useState<number>(128);
  const [satMin, setSatMin] = useState<number>(35);
  const [brushMode, setBrushMode] = useState<"draw" | "erase">("draw");
  const [brushSize, setBrushSize] = useState<number>(10);
  const [notes, setNotes] = useState<string>("");
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const maskCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const drawingRef = useRef<boolean>(false);

  const loadSummaryAndSamples = () => {
    api
      .segmentationSummary()
      .then(setSummary)
      .catch((err) => setError(err instanceof Error ? err.message : String(err)));
    api
      .segmentationSamples({ page: 1, page_size: 45 })
      .then((res) => {
        setSamples(res.items);
        if (!selectedId && res.items.length > 0) {
          setSelectedId(res.items[0].image_id);
        }
      })
      .catch((err) => setError(err instanceof Error ? err.message : String(err)));
  };

  useEffect(() => {
    loadSummaryAndSamples();
  }, []);

  const runCompare = async (imgId: string) => {
    if (!imgId) return;
    setError(null);
    setMessage(null);
    try {
      const res = await api.segmentationCompare({
        image_id: imgId,
        lab_a_thresh: labAThresh,
        sat_min: satMin,
      });
      setComparison(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  useEffect(() => {
    if (selectedId) {
      runCompare(selectedId);
    }
  }, [selectedId]);

  // Render original image + active mask onto interactive annotation canvas
  const seedEditorFromMaskUrl = (maskUrl: string | null) => {
    if (!comparison || !canvasRef.current || !maskCanvasRef.current) return;
    const dispCtx = canvasRef.current.getContext("2d");
    const mCtx = maskCanvasRef.current.getContext("2d");
    if (!dispCtx || !mCtx) return;

    mCtx.fillStyle = "#000000";
    mCtx.fillRect(0, 0, 256, 256);

    const drawComposite = () => {
      const bgImg = new Image();
      bgImg.crossOrigin = "anonymous";
      bgImg.onload = () => {
        dispCtx.clearRect(0, 0, 256, 256);
        dispCtx.drawImage(bgImg, 0, 0, 256, 256);
        // Tint foreground mask pixels in green on display canvas
        const mData = mCtx.getImageData(0, 0, 256, 256);
        const dData = dispCtx.getImageData(0, 0, 256, 256);
        for (let i = 0; i < mData.data.length; i += 4) {
          if (mData.data[i] > 127) {
            dData.data[i] = Math.round(dData.data[i] * 0.5 + 16 * 0.5);
            dData.data[i + 1] = Math.round(dData.data[i + 1] * 0.5 + 185 * 0.5);
            dData.data[i + 2] = Math.round(dData.data[i + 2] * 0.5 + 129 * 0.5);
          }
        }
        dispCtx.putImageData(dData, 0, 0);
      };
      bgImg.src = comparison.original_url;
    };

    if (!maskUrl) {
      drawComposite();
      return;
    }

    const maskImg = new Image();
    maskImg.crossOrigin = "anonymous";
    maskImg.onload = () => {
      mCtx.drawImage(maskImg, 0, 0, 256, 256);
      drawComposite();
    };
    maskImg.src = maskUrl;
  };

  useEffect(() => {
    if (!comparison) return;
    const initialMask =
      comparison.verified_mask_url ?? comparison.algorithms[0]?.mask_url ?? null;
    seedEditorFromMaskUrl(initialMask);
  }, [comparison]);

  const paintAt = (clientX: number, clientY: number) => {
    if (!canvasRef.current || !maskCanvasRef.current || !comparison) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const x = ((clientX - rect.left) / rect.width) * 256;
    const y = ((clientY - rect.top) / rect.height) * 256;

    const mCtx = maskCanvasRef.current.getContext("2d");
    if (!mCtx) return;
    mCtx.fillStyle = brushMode === "draw" ? "#ffffff" : "#000000";
    mCtx.beginPath();
    mCtx.arc(x, y, brushSize / 2, 0, Math.PI * 2);
    mCtx.fill();

    // Update live visual overlay immediately
    const dispCtx = canvasRef.current.getContext("2d");
    if (!dispCtx) return;
    const bgImg = new Image();
    bgImg.crossOrigin = "anonymous";
    bgImg.onload = () => {
      dispCtx.drawImage(bgImg, 0, 0, 256, 256);
      const mData = mCtx.getImageData(0, 0, 256, 256);
      const dData = dispCtx.getImageData(0, 0, 256, 256);
      for (let i = 0; i < mData.data.length; i += 4) {
        if (mData.data[i] > 127) {
          dData.data[i] = Math.round(dData.data[i] * 0.5 + 16 * 0.5);
          dData.data[i + 1] = Math.round(dData.data[i + 1] * 0.5 + 185 * 0.5);
          dData.data[i + 2] = Math.round(dData.data[i + 2] * 0.5 + 129 * 0.5);
        }
      }
      dispCtx.putImageData(dData, 0, 0);
    };
    bgImg.src = comparison.original_url;
  };

  const handleSave = async (
    status: "verified" | "rejected",
    emptyHealthy = false
  ) => {
    if (!comparison || !maskCanvasRef.current) return;
    setError(null);
    setMessage(null);
    try {
      const maskDataUrl = emptyHealthy
        ? undefined
        : maskCanvasRef.current.toDataURL("image/png");
      const res = await api.segmentationSaveMask({
        image_id: comparison.image_id,
        status,
        mask_data_url: maskDataUrl,
        empty_healthy_mask: emptyHealthy,
        notes,
      });
      setMessage(
        `Saved ${res.image_id} as ${res.mask_status} (mask_verified=${res.mask_verified}).`
      );
      loadSummaryAndSamples();
      runCompare(comparison.image_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Segmentation Lab & Weak-Supervision Review</h1>
          <p className="page-subtitle">
            Compare candidate mask generators visually and manually verify or correct masks before model supervision.
          </p>
        </div>
      </div>

      {error && <div className="error-banner">{error}</div>}
      {message && (
        <div className="card" style={{ marginBottom: 14, background: "#f0fdfa" }}>
          {message}
        </div>
      )}

      {summary && (
        <div className="grid-4">
          <div className="card">
            <div className="metric-label">Research Subset</div>
            <div className="metric-value">{summary.total_sampled}</div>
            <div className="metric-foot">{summary.classes_covered} classes (~20/class)</div>
          </div>
          <div className="card">
            <div className="metric-label">Manually Verified Ground Truth</div>
            <div className="metric-value" style={{ color: "#15803d" }}>
              {summary.verified_count}
            </div>
            <div className="metric-foot">Eligible for segmentation loss</div>
          </div>
          <div className="card">
            <div className="metric-label">Unverified Generated</div>
            <div className="metric-value" style={{ color: "#d97706" }}>
              {summary.unverified_generated_count}
            </div>
            <div className="metric-foot">NEVER treated as ground truth</div>
          </div>
          <div className="card">
            <div className="metric-label">Healthy False-Positive Rate</div>
            <div className="metric-value">{summary.healthy_mean_fg_pct_unverified}%</div>
            <div className="metric-foot">
              vs {summary.diseased_mean_fg_pct_unverified}% diseased (unverified HSV/LAB)
            </div>
          </div>
        </div>
      )}

      <div className="card" style={{ marginBottom: 16 }}>
        <div className="controls-row" style={{ marginBottom: 0 }}>
          <select
            className="select"
            value={selectedId}
            onChange={(e) => setSelectedId(e.target.value)}
            style={{ minWidth: 300 }}
          >
            {samples.map((s) => (
              <option key={s.image_id} value={s.image_id}>
                [{s.mask_verified ? "VERIFIED" : s.mask_status.toUpperCase()}] {s.class_display} —{" "}
                {s.image_id}
              </option>
            ))}
          </select>

          <label className="mono">
            LAB a* thresh:{" "}
            <input
              type="number"
              className="input"
              style={{ width: 76 }}
              min={100}
              max={160}
              value={labAThresh}
              onChange={(e) => setLabAThresh(Number(e.target.value))}
            />
          </label>
          <label className="mono">
            Sat min:{" "}
            <input
              type="number"
              className="input"
              style={{ width: 76 }}
              min={0}
              max={120}
              value={satMin}
              onChange={(e) => setSatMin(Number(e.target.value))}
            />
          </label>
          <button className="btn btn-primary" onClick={() => runCompare(selectedId)}>
            Re-run Algorithms
          </button>
        </div>
      </div>

      {comparison && (
        <>
          <div className="card" style={{ marginBottom: 16 }}>
            <div className="page-header" style={{ marginBottom: 10 }}>
              <div>
                <h3 className="card-title" style={{ marginBottom: 2 }}>
                  {comparison.class_display} — {comparison.image_id}
                </h3>
                <span className="metric-foot">
                  Current status: <strong>{comparison.mask_status}</strong> | Ground truth verified:{" "}
                  <strong>{comparison.mask_verified ? "YES" : "NO"}</strong>
                </span>
              </div>
              <span
                className={`badge ${
                  comparison.mask_verified ? "badge-completed" : "badge-running"
                }`}
              >
                {comparison.mask_verified
                  ? "MANUALLY VERIFIED GROUND TRUTH"
                  : "UNVERIFIED CANDIDATES ONLY"}
              </span>
            </div>

            <div className="grid-2" style={{ marginBottom: 0 }}>
              {comparison.algorithms.map((algo) => (
                <div key={algo.algorithm_key} className="card" style={{ background: "#f8fafc" }}>
                  <div className="controls-row" style={{ justifyContent: "space-between" }}>
                    <strong className="mono">{algo.algorithm_key}</strong>
                    <span className="badge badge-not_run">
                      {algo.execution_ms} ms • FG {algo.metrics.foreground_percentage}%
                    </span>
                  </div>
                  <div className="grid-2" style={{ marginBottom: 8 }}>
                    <div className="preview-box">
                      <span className="metric-label">Binary Mask (256×256)</span>
                      <img src={algo.mask_url} alt={`${algo.algorithm_key} mask`} />
                    </div>
                    <div className="preview-box">
                      <span className="metric-label">Overlay</span>
                      <img src={algo.overlay_url} alt={`${algo.algorithm_key} overlay`} />
                    </div>
                  </div>
                  <div className="metric-foot mono">
                    FG: {algo.metrics.foreground_pixels.toLocaleString()} px | BG:{" "}
                    {algo.metrics.background_pixels.toLocaleString()} px | Params:{" "}
                    {JSON.stringify(algo.parameters)}
                  </div>
                  <button
                    className="btn"
                    style={{ marginTop: 8 }}
                    onClick={() => seedEditorFromMaskUrl(algo.mask_url)}
                  >
                    Load into Manual Mask Editor
                  </button>
                </div>
              ))}
            </div>
          </div>

          <div className="card">
            <h3 className="card-title">Manual Mask Inspection & Annotation Editor (256×256)</h3>
            <div className="grid-2" style={{ marginBottom: 0 }}>
              <div className="preview-box">
                <span className="metric-label">
                  Interactive Brush Canvas (Green = Verified Lesion Foreground)
                </span>
                <canvas
                  ref={canvasRef}
                  width={256}
                  height={256}
                  style={{
                    width: 280,
                    height: 280,
                    border: "2px solid #0f766e",
                    borderRadius: 6,
                    cursor: "crosshair",
                  }}
                  onMouseDown={(e) => {
                    drawingRef.current = true;
                    paintAt(e.clientX, e.clientY);
                  }}
                  onMouseMove={(e) => {
                    if (drawingRef.current) paintAt(e.clientX, e.clientY);
                  }}
                  onMouseUp={() => {
                    drawingRef.current = false;
                  }}
                  onMouseLeave={() => {
                    drawingRef.current = false;
                  }}
                />
                <canvas ref={maskCanvasRef} width={256} height={256} style={{ display: "none" }} />
              </div>

              <div>
                <div className="controls-row">
                  <button
                    className={`btn ${brushMode === "draw" ? "btn-primary" : ""}`}
                    onClick={() => setBrushMode("draw")}
                  >
                    Draw Lesion
                  </button>
                  <button
                    className={`btn ${brushMode === "erase" ? "btn-primary" : ""}`}
                    onClick={() => setBrushMode("erase")}
                  >
                    Erase Background
                  </button>
                  <label className="mono">
                    Brush:{" "}
                    <input
                      type="number"
                      className="input"
                      style={{ width: 68 }}
                      min={2}
                      max={40}
                      value={brushSize}
                      onChange={(e) => setBrushSize(Number(e.target.value))}
                    />
                  </label>
                  <button className="btn" onClick={() => seedEditorFromMaskUrl(null)}>
                    Clear to Empty Mask
                  </button>
                </div>

                <input
                  className="input"
                  style={{ width: "100%", marginBottom: 12 }}
                  placeholder="Optional verification notes..."
                  value={notes}
                  onChange={(e) => setNotes(e.target.value)}
                />

                <div className="controls-row">
                  <button
                    className="btn btn-primary"
                    onClick={() => handleSave("verified", false)}
                  >
                    Approve & Save Verified Ground Truth
                  </button>
                  <button
                    className="btn"
                    onClick={() => handleSave("verified", true)}
                  >
                    Verify Empty Mask (Healthy)
                  </button>
                  <button
                    className="btn"
                    style={{ color: "#b91c1c" }}
                    onClick={() => handleSave("rejected", false)}
                  >
                    Reject Candidate
                  </button>
                </div>

                {comparison.verified_overlay_url && (
                  <div className="preview-box" style={{ marginTop: 10 }}>
                    <span className="metric-label">
                      Saved Verified Ground Truth (FG{" "}
                      {comparison.verified_metrics?.foreground_percentage}%)
                    </span>
                    <img src={comparison.verified_overlay_url} alt="Verified mask overlay" />
                  </div>
                )}
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
