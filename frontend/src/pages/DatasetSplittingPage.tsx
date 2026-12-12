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
import type { SplittingSummaryResponse } from "../types";

export function DatasetSplittingPage() {
  const [data, setData] = useState<SplittingSummaryResponse | null>(null);
  const [seed, setSeed] = useState<number>(42);
  const [confirmOverwrite, setConfirmOverwrite] = useState<boolean>(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = () => {
    api
      .splittingSummary()
      .then(setData)
      .catch((err) => setError(err instanceof Error ? err.message : String(err)));
  };

  useEffect(() => {
    load();
  }, []);

  const handleResplit = async () => {
    setError(null);
    setStatusMsg(null);
    try {
      const task = await api.triggerSplit(seed, confirmOverwrite);
      setStatusMsg(`Split job queued (${task.task_id}). Refreshing shortly...`);
      setTimeout(load, 1500);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const chartData = data
    ? Object.entries(data.split.class_split_distribution).map(([cls, row]) => ({
        name: cls.replace("  ", " "),
        train: row.train,
        val: row.val,
        test: row.test,
      }))
    : [];

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Dataset Splitting & Class Imbalance</h1>
          <p className="page-subtitle">
            Reproducible 70/10/20 group-aware stratified splits (zero leakage across connected components).
          </p>
        </div>
      </div>

      {error && <div className="error-banner">{error}</div>}
      {statusMsg && (
        <div className="card" style={{ marginBottom: 14, background: "#f0fdfa" }}>
          {statusMsg}
        </div>
      )}

      {data && (
        <>
          <div className="grid-4">
            <div className="card">
              <div className="metric-label">Train Split</div>
              <div className="metric-value">{data.split.split_counts["train"]?.toLocaleString()}</div>
              <div className="metric-foot">
                {data.split.split_percentages["train"]}% •{" "}
                {data.split.split_group_counts["train"]} groups
              </div>
            </div>
            <div className="card">
              <div className="metric-label">Validation Split</div>
              <div className="metric-value">{data.split.split_counts["val"]?.toLocaleString()}</div>
              <div className="metric-foot">
                {data.split.split_percentages["val"]}% •{" "}
                {data.split.split_group_counts["val"]} groups
              </div>
            </div>
            <div className="card">
              <div className="metric-label">Test Split (Holdout)</div>
              <div className="metric-value">{data.split.split_counts["test"]?.toLocaleString()}</div>
              <div className="metric-foot">
                {data.split.split_percentages["test"]}% •{" "}
                {data.split.split_group_counts["test"]} groups
              </div>
            </div>
            <div className="card">
              <div className="metric-label">Leakage Check</div>
              <div className="metric-value" style={{ fontSize: "1.2rem" }}>
                {data.split.integrity.zero_overlaps ? "ZERO OVERLAP" : "FAILED"}
              </div>
              <div className="metric-foot">Seed {data.split.seed}</div>
            </div>
          </div>

          <div className="card" style={{ marginBottom: 16 }}>
            <h3 className="card-title">Class Distribution Across Splits</h3>
            <div style={{ width: "100%", height: 320 }}>
              <ResponsiveContainer>
                <BarChart data={chartData} margin={{ bottom: 55 }}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="name" angle={-26} textAnchor="end" interval={0} fontSize={11} />
                  <YAxis />
                  <Tooltip />
                  <Legend />
                  <Bar dataKey="train" stackId="a" fill="#0f766e" name="Train (70%)" />
                  <Bar dataKey="val" stackId="a" fill="#d97706" name="Val (10%)" />
                  <Bar dataKey="test" stackId="a" fill="#334155" name="Test (20%)" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {data.class_imbalance && (
            <div className="card" style={{ marginBottom: 16 }}>
              <h3 className="card-title">
                Inverse-Frequency Loss Weights ({data.class_imbalance.imbalance_ratio_max_min}× ratio)
              </h3>
              <p className="page-subtitle" style={{ marginBottom: 10 }}>
                {data.class_imbalance.rationale}
              </p>
              <div className="table-scroll">
                <table className="data-table mono">
                  <thead>
                    <tr>
                      <th>Class</th>
                      <th>Train</th>
                      <th>Val</th>
                      <th>Test</th>
                      <th>Inverse-Freq Weight</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(data.split.class_split_distribution).map(([cls, row]) => (
                      <tr key={cls}>
                        <td>{cls.replace("  ", " ")}</td>
                        <td>{row.train}</td>
                        <td>{row.val}</td>
                        <td>{row.test}</td>
                        <td>{data.class_imbalance?.class_weights[cls]?.toFixed(4) ?? "—"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          <div className="card">
            <h3 className="card-title">Re-Split Protection</h3>
            <div className="controls-row" style={{ marginBottom: 0 }}>
              <label className="mono">
                Seed:{" "}
                <input
                  type="number"
                  className="input"
                  style={{ width: 90 }}
                  value={seed}
                  onChange={(e) => setSeed(Number(e.target.value))}
                />
              </label>
              <label className="mono">
                <input
                  type="checkbox"
                  checked={confirmOverwrite}
                  onChange={(e) => setConfirmOverwrite(e.target.checked)}
                />{" "}
                I explicitly confirm overwriting the finalized split manifests
              </label>
              <button className="btn btn-primary" onClick={handleResplit}>
                Re-run Group Stratified Split
              </button>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
