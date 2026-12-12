import { useEffect, useState } from "react";
import { api } from "../api";
import type { ExperimentRecord } from "../types";

export function ExperimentsPage() {
  const [experiments, setExperiments] = useState<ExperimentRecord[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .experiments()
      .then(setExperiments)
      .catch((err) => setError(err instanceof Error ? err.message : String(err)));
  }, []);

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Experiment History</h1>
          <p className="page-subtitle">
            Reproducible execution log stored under experiments/*/experiment.json.
          </p>
        </div>
      </div>

      {error && <div className="error-banner">{error}</div>}

      <div className="card">
        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>Experiment ID</th>
                <th>Stage</th>
                <th>Status</th>
                <th>Dataset Version</th>
                <th>Duration</th>
                <th>Timestamp (UTC)</th>
                <th>Results</th>
              </tr>
            </thead>
            <tbody>
              {experiments.map((exp) => (
                <tr key={exp.experiment_id}>
                  <td className="mono">{exp.experiment_id}</td>
                  <td>{exp.stage}</td>
                  <td>
                    <span className={`badge badge-${exp.status}`}>{exp.status}</span>
                  </td>
                  <td className="mono">{exp.dataset_version}</td>
                  <td className="mono">
                    {exp.duration_seconds != null ? `${exp.duration_seconds}s` : "—"}
                  </td>
                  <td className="mono">{exp.timestamp}</td>
                  <td className="mono">{JSON.stringify(exp.results)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
