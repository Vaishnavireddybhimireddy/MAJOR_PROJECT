import { useEffect, useState } from "react";
import { api } from "../api";
import type { AugmentationPreviewResponse, ImageManifestItem } from "../types";

export function AugmentationLabPage() {
  const [samples, setSamples] = useState<ImageManifestItem[]>([]);
  const [imageId, setImageId] = useState<string>("");
  const [rotationAngle, setRotationAngle] = useState<number>(18);
  const [brightnessDelta, setBrightnessDelta] = useState<number>(0.15);
  const [contrastDelta, setContrastDelta] = useState<number>(0.15);
  const [saturationDelta, setSaturationDelta] = useState<number>(15);
  const [seed, setSeed] = useState<number>(42);
  const [preview, setPreview] = useState<AugmentationPreviewResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .datasetImages({ split: "train", page: 1, page_size: 20 })
      .then((res) => {
        setSamples(res.items);
        if (res.items.length > 0) {
          setImageId(res.items[0].image_id);
        }
      })
      .catch((err) => setError(err instanceof Error ? err.message : String(err)));
  }, []);

  const runPreview = async () => {
    if (!imageId) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.previewAugmentations({
        image_id: imageId,
        rotation_angle: rotationAngle,
        brightness_delta: brightnessDelta,
        contrast_delta: contrastDelta,
        saturation_delta: saturationDelta,
        seed,
      });
      setPreview(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (imageId) {
      runPreview();
    }
  }, [imageId]);

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Data Augmentation Lab</h1>
          <p className="page-subtitle">
            Leaf-preserving Albumentations previews generated on the backend (hue shifts disabled; train split only).
          </p>
        </div>
      </div>

      <div className="card" style={{ marginBottom: 16 }}>
        <div className="controls-row">
          <select
            className="select"
            value={imageId}
            onChange={(e) => setImageId(e.target.value)}
            style={{ minWidth: 280 }}
          >
            {samples.map((s) => (
              <option key={s.image_id} value={s.image_id}>
                {s.class_display} — {s.filename} ({s.split ?? "unsplit"})
              </option>
            ))}
          </select>

          <label className="mono">
            Rotate (°):{" "}
            <input
              type="number"
              className="input"
              style={{ width: 78 }}
              min={-45}
              max={45}
              value={rotationAngle}
              onChange={(e) => setRotationAngle(Number(e.target.value))}
            />
          </label>
          <label className="mono">
            Brightness:{" "}
            <input
              type="number"
              step="0.05"
              className="input"
              style={{ width: 78 }}
              min={-0.4}
              max={0.4}
              value={brightnessDelta}
              onChange={(e) => setBrightnessDelta(Number(e.target.value))}
            />
          </label>
          <label className="mono">
            Contrast:{" "}
            <input
              type="number"
              step="0.05"
              className="input"
              style={{ width: 78 }}
              min={-0.4}
              max={0.4}
              value={contrastDelta}
              onChange={(e) => setContrastDelta(Number(e.target.value))}
            />
          </label>
          <label className="mono">
            Sat Δ:{" "}
            <input
              type="number"
              className="input"
              style={{ width: 78 }}
              min={-40}
              max={40}
              value={saturationDelta}
              onChange={(e) => setSaturationDelta(Number(e.target.value))}
            />
          </label>
          <label className="mono">
            Seed:{" "}
            <input
              type="number"
              className="input"
              style={{ width: 78 }}
              value={seed}
              onChange={(e) => setSeed(Number(e.target.value))}
            />
          </label>
          <button className="btn btn-primary" onClick={runPreview} disabled={loading}>
            {loading ? "Generating..." : "Apply & Preview"}
          </button>
        </div>

        {preview && (
          <div className="metric-foot">
            <strong>Policy:</strong> {preview.training_only_policy} (Image split:{" "}
            <span className="mono">{preview.assigned_split ?? "unknown"}</span>)
          </div>
        )}
      </div>

      {error && <div className="error-banner">{error}</div>}

      {preview && (
        <div className="gallery-grid" style={{ gridTemplateColumns: "repeat(auto-fill, minmax(240px, 1fr))" }}>
          {preview.variants.map((v) => (
            <div key={v.variant_key} className="thumb-card">
              <img
                src={v.image_url}
                alt={v.label}
                style={{ width: "100%", height: 220, objectFit: "contain", background: "#f8fafc" }}
              />
              <div className="thumb-body">
                <strong>{v.label}</strong>
                <pre className="mono" style={{ margin: 0, whiteSpace: "pre-wrap", fontSize: "0.74rem" }}>
                  {JSON.stringify(v.parameters)}
                </pre>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
