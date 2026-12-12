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
import type { DatasetSummary, PaginatedImagesResponse } from "../types";

export function DatasetExplorerPage({
  onInspectImage,
}: {
  onInspectImage: (imageId: string) => void;
}) {
  const [summary, setSummary] = useState<DatasetSummary | null>(null);
  const [gallery, setGallery] = useState<PaginatedImagesResponse | null>(null);
  const [classFilter, setClassFilter] = useState<string>("");
  const [splitFilter, setSplitFilter] = useState<string>("");
  const [search, setSearch] = useState<string>("");
  const [page, setPage] = useState<number>(1);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .datasetSummary()
      .then(setSummary)
      .catch((err) => setError(err instanceof Error ? err.message : String(err)));
  }, []);

  useEffect(() => {
    api
      .datasetImages({
        class_folder: classFilter || undefined,
        split: splitFilter || undefined,
        search: search || undefined,
        page,
        page_size: 18,
      })
      .then(setGallery)
      .catch((err) => setError(err instanceof Error ? err.message : String(err)));
  }, [classFilter, splitFilter, search, page]);

  const classChartData = summary
    ? Object.entries(summary.class_counts).map(([name, count]) => ({
        name: summary.class_display_names[name] ?? name,
        count,
      }))
    : [];

  const extChartData = summary
    ? Object.entries(summary.extension_counts).map(([name, count]) => ({ name, count }))
    : [];

  const modeChartData = summary
    ? Object.entries(summary.color_mode_counts).map(([name, count]) => ({ name, count }))
    : [];

  const resolutionData = summary?.dimension_stats.top_resolutions ?? [];

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Dataset Explorer</h1>
          <p className="page-subtitle">
            Verified statistics from original_image_manifest.csv and paginated image gallery.
          </p>
        </div>
      </div>

      {error && <div className="error-banner">{error}</div>}

      {summary && (
        <>
          <div className="grid-4">
            <div className="card">
              <div className="metric-label">Total Valid Images</div>
              <div className="metric-value">{summary.valid_images_count.toLocaleString()}</div>
              <div className="metric-foot">Scanned: {summary.total_files_scanned.toLocaleString()}</div>
            </div>
            <div className="card">
              <div className="metric-label">Classes Detected</div>
              <div className="metric-value">{summary.detected_class_folder_count}</div>
              <div className="metric-foot">
                Missing: {summary.missing_class_folders.length}
              </div>
            </div>
            <div className="card">
              <div className="metric-label">Corrupted Files</div>
              <div className="metric-value">{summary.corrupted_files_count}</div>
              <div className="metric-foot">EXIF warnings: {summary.exif_warnings_count}</div>
            </div>
            <div className="card">
              <div className="metric-label">Median Dimensions</div>
              <div className="metric-value" style={{ fontSize: "1.2rem" }}>
                {Math.round(summary.dimension_stats.width.median)}×
                {Math.round(summary.dimension_stats.height.median)}
              </div>
              <div className="metric-foot">
                Max {Math.round(summary.dimension_stats.width.max)}×
                {Math.round(summary.dimension_stats.height.max)}
              </div>
            </div>
          </div>

          <div className="grid-2">
            <div className="card">
              <h3 className="card-title">Class Distribution (Raw Dataset)</h3>
              <div style={{ width: "100%", height: 280 }}>
                <ResponsiveContainer>
                  <BarChart data={classChartData} margin={{ bottom: 55 }}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis dataKey="name" angle={-28} textAnchor="end" interval={0} fontSize={11} />
                    <YAxis />
                    <Tooltip />
                    <Bar dataKey="count" fill="#0f766e" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="card">
              <h3 className="card-title">Top Image Resolutions</h3>
              <div style={{ width: "100%", height: 280 }}>
                <ResponsiveContainer>
                  <BarChart data={resolutionData.slice(0, 10)} margin={{ bottom: 50 }}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis dataKey="resolution" angle={-30} textAnchor="end" interval={0} fontSize={11} />
                    <YAxis />
                    <Tooltip />
                    <Bar dataKey="count" fill="#d97706" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          <div className="grid-2">
            <div className="card">
              <h3 className="card-title">File Formats</h3>
              <div style={{ width: "100%", height: 220 }}>
                <ResponsiveContainer>
                  <BarChart data={extChartData}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis dataKey="name" />
                    <YAxis />
                    <Tooltip />
                    <Bar dataKey="count" fill="#0284c7" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
            <div className="card">
              <h3 className="card-title">Color Modes</h3>
              <div style={{ width: "100%", height: 220 }}>
                <ResponsiveContainer>
                  <BarChart data={modeChartData}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis dataKey="name" />
                    <YAxis />
                    <Tooltip />
                    <Bar dataKey="count" fill="#7c3aed" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </>
      )}

      <div className="card">
        <h3 className="card-title">Paginated Sample Gallery</h3>
        <div className="controls-row">
          <select
            className="select"
            value={classFilter}
            onChange={(e) => {
              setClassFilter(e.target.value);
              setPage(1);
            }}
          >
            <option value="">All Classes</option>
            {summary &&
              Object.keys(summary.class_counts).map((cls) => (
                <option key={cls} value={cls}>
                  {summary.class_display_names[cls] ?? cls}
                </option>
              ))}
          </select>

          <select
            className="select"
            value={splitFilter}
            onChange={(e) => {
              setSplitFilter(e.target.value);
              setPage(1);
            }}
          >
            <option value="">All Splits</option>
            <option value="train">train</option>
            <option value="val">val</option>
            <option value="test">test</option>
          </select>

          <input
            className="input"
            placeholder="Filter by filename or path..."
            value={search}
            onChange={(e) => {
              setSearch(e.target.value);
              setPage(1);
            }}
          />

          {gallery && (
            <span className="mono">
              Showing page {gallery.page}/{gallery.total_pages} ({gallery.total.toLocaleString()} matches)
            </span>
          )}
        </div>

        <div className="gallery-grid">
          {gallery?.items.map((item) => (
            <div key={item.image_id} className="thumb-card">
              <img className="thumb-img" src={item.thumbnail_url} alt={item.filename} loading="lazy" />
              <div className="thumb-body">
                <strong>{item.class_display}</strong>
                <span className="mono" title={item.image_id}>
                  {item.filename}
                </span>
                <span className="metric-foot">
                  {item.width}×{item.height} • {item.color_mode} {item.split ? `• ${item.split}` : ""}
                </span>
                <button
                  className="btn btn-primary"
                  style={{ marginTop: 4, justifyContent: "center", padding: "5px 8px" }}
                  onClick={() => onInspectImage(item.image_id)}
                >
                  Inspect 14 Stages
                </button>
              </div>
            </div>
          ))}
        </div>

        {gallery && gallery.total_pages > 1 && (
          <div className="controls-row" style={{ marginTop: 14, marginBottom: 0 }}>
            <button
              className="btn"
              disabled={page <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
            >
              Previous
            </button>
            <button
              className="btn"
              disabled={page >= gallery.total_pages}
              onClick={() => setPage((p) => p + 1)}
            >
              Next
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
