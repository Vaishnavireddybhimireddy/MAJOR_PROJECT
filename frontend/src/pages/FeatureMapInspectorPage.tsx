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
import type {
  FeatureMapChannelsResponse,
  FeatureMapExtractResponse,
  FeatureTensorSliceResponse,
  ImageManifestItem,
} from "../types";

export function FeatureMapInspectorPage() {
  const [samples, setSamples] = useState<ImageManifestItem[]>([]);
  const [imageId, setImageId] = useState<string>("");
  const [archKey, setArchKey] = useState<string>("multitask_unet");
  const [pretrained, setPretrained] = useState<boolean>(true);
  const [extract, setExtract] = useState<FeatureMapExtractResponse | null>(null);
  const [selectedLayerKey, setSelectedLayerKey] = useState<string>("c3");
  const [compareLayerKey, setCompareLayerKey] = useState<string>("c5");
  const [channelsData, setChannelsData] = useState<FeatureMapChannelsResponse | null>(null);
  const [channelPage, setChannelPage] = useState<number>(1);
  const [sliceChannel, setSliceChannel] = useState<number>(0);
  const [rowStart, setRowStart] = useState<number>(0);
  const [colStart, setColStart] = useState<number>(0);
  const [sliceData, setSliceData] = useState<FeatureTensorSliceResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .datasetImages({ page: 1, page_size: 16 })
      .then((res) => {
        setSamples(res.items);
        if (res.items.length > 0) setImageId(res.items[0].image_id);
      })
      .catch((err) => setError(err instanceof Error ? err.message : String(err)));
  }, []);

  const runExtraction = async () => {
    if (!imageId) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.extractFeatureMaps({
        arch_key: archKey,
        image_id: imageId,
        pretrained,
        device_preference: "auto",
      });
      setExtract(res);
      setChannelPage(1);
      setSliceChannel(0);
      setRowStart(0);
      setColStart(0);
      if (!res.layers.some((l) => l.layer_key === selectedLayerKey)) {
        setSelectedLayerKey(res.layers[0]?.layer_key ?? "input");
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (imageId) runExtraction();
  }, [imageId]);

  const activeLayer = extract?.layers.find((l) => l.layer_key === selectedLayerKey);
  const compareLayer = extract?.layers.find((l) => l.layer_key === compareLayerKey);

  useEffect(() => {
    if (!extract || !activeLayer) return;
    if (activeLayer.ndim === 3 || activeLayer.ndim === 4) {
      api
        .featureMapChannels(extract.session_id, activeLayer.layer_key, channelPage, 12)
        .then(setChannelsData)
        .catch(() => setChannelsData(null));
    } else {
      setChannelsData(null);
    }

    api
      .featureMapSlice({
        session_id: extract.session_id,
        layer_key: activeLayer.layer_key,
        batch_idx: 0,
        channel: sliceChannel,
        row_start: rowStart,
        row_count: 10,
        col_start: colStart,
        col_count: 10,
      })
      .then(setSliceData)
      .catch(() => setSliceData(null));
  }, [extract, activeLayer?.layer_key, channelPage, sliceChannel, rowStart, colStart]);

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Tensor & Feature Map Inspector</h1>
          <p className="page-subtitle">
            Inspect actual intermediate 1D/2D/3D/4D PyTorch activations, channel heatmaps, and paginated values.
          </p>
        </div>
      </div>

      <div className="card" style={{ marginBottom: 16 }}>
        <div className="controls-row" style={{ marginBottom: 0 }}>
          <select
            className="select"
            value={archKey}
            onChange={(e) => setArchKey(e.target.value)}
          >
            <option value="efficientnet_b0">EfficientNet-B0 Baseline</option>
            <option value="efficientnet_b0_cbam">EfficientNet-B0 + CBAM</option>
            <option value="multitask_unet">EfficientNet-B0 + CBAM + Enhanced U-Net</option>
          </select>

          <select
            className="select"
            value={imageId}
            onChange={(e) => setImageId(e.target.value)}
            style={{ minWidth: 260 }}
          >
            {samples.map((s) => (
              <option key={s.image_id} value={s.image_id}>
                {s.class_display} — {s.filename}
              </option>
            ))}
          </select>

          <label className="mono">
            <input
              type="checkbox"
              checked={pretrained}
              onChange={(e) => setPretrained(e.target.checked)}
            />{" "}
            ImageNet Pretrained
          </label>

          <button className="btn btn-primary" onClick={runExtraction} disabled={loading}>
            {loading ? "Running Forward Pass..." : "Run Forward Pass"}
          </button>
        </div>
      </div>

      {error && <div className="error-banner">{error}</div>}

      {extract && activeLayer && (
        <div className="stage-layout">
          <div className="stage-list">
            {extract.layers.map((l) => (
              <button
                key={l.layer_key}
                className={`stage-item-btn ${l.layer_key === activeLayer.layer_key ? "active" : ""}`}
                onClick={() => {
                  setSelectedLayerKey(l.layer_key);
                  setChannelPage(1);
                  setSliceChannel(0);
                  setRowStart(0);
                  setColStart(0);
                }}
              >
                <span className="mono">{l.layer_key}</span>
                <span className="badge badge-not_run">
                  {l.ndim}D [{l.shape.join("×")}]
                </span>
              </button>
            ))}
          </div>

          <div>
            <div className="grid-4">
              <div className="card">
                <div className="metric-label">Shape ({activeLayer.ndim}D)</div>
                <div className="metric-value" style={{ fontSize: "1.1rem" }}>
                  [{activeLayer.shape.join(", ")}]
                </div>
                <div className="metric-foot">
                  {activeLayer.dtype} • {extract.device_used}
                </div>
              </div>
              <div className="card">
                <div className="metric-label">Range (Min / Max)</div>
                <div className="metric-value" style={{ fontSize: "1.1rem" }}>
                  {activeLayer.min} / {activeLayer.max}
                </div>
                <div className="metric-foot">
                  mean {activeLayer.mean} • std {activeLayer.std}
                </div>
              </div>
              <div className="card">
                <div className="metric-label">Elements</div>
                <div className="metric-value" style={{ fontSize: "1.1rem" }}>
                  {activeLayer.numel.toLocaleString()}
                </div>
                <div className="metric-foot">
                  {(activeLayer.memory_bytes / 1024).toFixed(1)} KB
                </div>
              </div>
              <div className="card">
                <div className="metric-label">Compare With Layer</div>
                <select
                  className="select"
                  style={{ width: "100%", marginTop: 6 }}
                  value={compareLayerKey}
                  onChange={(e) => setCompareLayerKey(e.target.value)}
                >
                  {extract.layers.map((l) => (
                    <option key={l.layer_key} value={l.layer_key}>
                      {l.layer_key} [{l.shape.join("×")}]
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div className="grid-2">
              <div className="card">
                <h3 className="card-title">Activation Distribution: {activeLayer.layer_key}</h3>
                <div style={{ width: "100%", height: 220 }}>
                  <ResponsiveContainer>
                    <BarChart data={activeLayer.histogram}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="bin_label" fontSize={10} />
                      <YAxis />
                      <Tooltip />
                      <Bar dataKey="count" fill="#0f766e" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
              {compareLayer && (
                <div className="card">
                  <h3 className="card-title">
                    Comparison Distribution: {compareLayer.layer_key}
                  </h3>
                  <div style={{ width: "100%", height: 220 }}>
                    <ResponsiveContainer>
                      <BarChart data={compareLayer.histogram}>
                        <CartesianGrid strokeDasharray="3 3" />
                        <XAxis dataKey="bin_label" fontSize={10} />
                        <YAxis />
                        <Tooltip />
                        <Bar dataKey="count" fill="#d97706" />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}
            </div>

            {channelsData && (
              <div className="card" style={{ marginBottom: 16 }}>
                <div className="controls-row" style={{ justifyContent: "space-between" }}>
                  <h3 className="card-title" style={{ margin: 0 }}>
                    Channel Feature Maps ({channelsData.total_channels} channels)
                  </h3>
                  <div className="controls-row" style={{ marginBottom: 0 }}>
                    <button
                      className="btn"
                      disabled={channelPage <= 1}
                      onClick={() => setChannelPage((p) => p - 1)}
                    >
                      Prev
                    </button>
                    <span className="mono">
                      Page {channelPage}/{channelsData.total_pages}
                    </span>
                    <button
                      className="btn"
                      disabled={channelPage >= channelsData.total_pages}
                      onClick={() => setChannelPage((p) => p + 1)}
                    >
                      Next
                    </button>
                  </div>
                </div>
                <div className="gallery-grid">
                  {channelsData.channels.map((ch) => (
                    <div key={ch.channel_idx} className="thumb-card">
                      <img
                        src={ch.heatmap_url}
                        alt={`Ch ${ch.channel_idx}`}
                        style={{ width: "100%", height: 130, objectFit: "contain", background: "#0f172a" }}
                      />
                      <div className="thumb-body mono">
                        <strong>Ch {ch.channel_idx}</strong>
                        <span>
                          [{ch.min}, {ch.max}]
                        </span>
                        <button
                          className="btn"
                          style={{ padding: "3px 6px" }}
                          onClick={() => setSliceChannel(ch.channel_idx)}
                        >
                          Inspect Slice
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {sliceData && (
              <div className="card">
                <div className="controls-row">
                  <strong className="mono">
                    Paginated Tensor Values ({sliceData.ndim}D {JSON.stringify(sliceData.shape)})
                  </strong>
                  {sliceData.ndim >= 3 && (
                    <label className="mono">
                      Channel:{" "}
                      <input
                        type="number"
                        className="input"
                        style={{ width: 70 }}
                        min={0}
                        value={sliceChannel}
                        onChange={(e) => setSliceChannel(Math.max(0, Number(e.target.value)))}
                      />
                    </label>
                  )}
                  <label className="mono">
                    Row:{" "}
                    <input
                      type="number"
                      className="input"
                      style={{ width: 70 }}
                      min={0}
                      value={rowStart}
                      onChange={(e) => setRowStart(Math.max(0, Number(e.target.value)))}
                    />
                  </label>
                  <label className="mono">
                    Col:{" "}
                    <input
                      type="number"
                      className="input"
                      style={{ width: 70 }}
                      min={0}
                      value={colStart}
                      onChange={(e) => setColStart(Math.max(0, Number(e.target.value)))}
                    />
                  </label>
                </div>
                <div className="table-scroll">
                  <table className="data-table mono">
                    <thead>
                      <tr>
                        <th>r\c</th>
                        {Array.from({ length: sliceData.col_count }, (_, i) => (
                          <th key={i}>{sliceData.col_start + i}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {sliceData.values.map((rowVals, rIdx) => (
                        <tr key={rIdx}>
                          <th>{sliceData.row_start + rIdx}</th>
                          {rowVals.map((v, cIdx) => (
                            <td key={cIdx}>{v.toFixed(4)}</td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
