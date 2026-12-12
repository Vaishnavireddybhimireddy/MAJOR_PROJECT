import { useEffect, useState } from "react";
import { api } from "../api";
import type { EvaluationReport, TrainingRunSummary } from "../types";

export function ModelEvaluationPage() {
  const [runs, setRuns] = useState<TrainingRunSummary[]>([]);
  const [evals, setEvals] = useState<EvaluationReport[]>([]);
  const [selectedCkpt, setSelectedCkpt] = useState<string>("");
  const [split, setSplit] = useState<"val" | "test">("val");
  const [allowTestEval, setAllowTestEval] = useState<boolean>(false);
  const [smokeLimit, setSmokeLimit] = useState<string>("50");
  const [running, setRunning] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const loadAll = () => {
    api.trainingRuns().then((res) => {
      setRuns(res);
      if (!selectedCkpt && res.length > 0 && res[0].best_checkpoint) {
        setSelectedCkpt(res[0].best_checkpoint);
      }
    });
    api.evaluationResults().then(setEvals).catch(() => {});
  };

  useEffect(() => {
    loadAll();
  }, []);

  const handleRunEval = async () => {
    if (!selectedCkpt) return;
    setRunning(true);
    setError(null);
    try {
      await api.runEvaluation({
        checkpoint_path: selectedCkpt,
        split,
        allow_test_eval: allowTestEval,
        batch_size: 8,
        smoke_test_limit: smokeLimit ? Number(smokeLimit) : null,
        device_preference: "auto",
      });
      loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunning(false);
    }
  };

  const latest = evals[0];

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Model Evaluation</h1>
          <p className="page-subtitle">
            Independent classification & segmentation metrics, confusion matrices, and per-class reports.
          </p>
        </div>
      </div>

      {error && <div className="error-banner">{error}</div>}

      <div className="card" style={{ marginBottom: 16 }}>
        <div className="controls-row" style={{ marginBottom: 0 }}>
          <select
            className="select"
            value={selectedCkpt}
            onChange={(e) => setSelectedCkpt(e.target.value)}
            style={{ minWidth: 280 }}
          >
            {runs
              .filter((r) => r.best_checkpoint)
              .map((r) => (
                <option key={r.run_id} value={r.best_checkpoint!}>
                  {r.run_id} ({r.arch_key}, best F1={r.best_val_macro_f1.toFixed(3)})
                </option>
              ))}
          </select>

          <select
            className="select"
            value={split}
            onChange={(e) => setSplit(e.target.value as "val" | "test")}
          >
            <option value="val">Validation Split</option>
            <option value="test">Holdout Test Split</option>
          </select>

          {split === "test" && (
            <label className="mono">
              <input
                type="checkbox"
                checked={allowTestEval}
                onChange={(e) => setAllowTestEval(e.target.checked)}
              />{" "}
              Confirm final holdout test evaluation
            </label>
          )}

          <label className="mono">
            Limit (blank=full):{" "}
            <input
              type="number"
              className="input"
              style={{ width: 80 }}
              value={smokeLimit}
              onChange={(e) => setSmokeLimit(e.target.value)}
            />
          </label>

          <button
            className="btn btn-primary"
            onClick={handleRunEval}
            disabled={running || !selectedCkpt}
          >
            {running ? "Evaluating..." : "Run Evaluation"}
          </button>
        </div>
      </div>

      {latest && (
        <>
          <div className="grid-4">
            <div className="card">
              <div className="metric-label">Accuracy ({latest.split})</div>
              <div className="metric-value">{(latest.classification.accuracy * 100).toFixed(2)}%</div>
              <div className="metric-foot">{latest.samples_evaluated} samples</div>
            </div>
            <div className="card">
              <div className="metric-label">Macro F1 / Weighted F1</div>
              <div className="metric-value" style={{ fontSize: "1.2rem" }}>
                {latest.classification.macro_f1.toFixed(4)} /{" "}
                {latest.classification.weighted_f1.toFixed(4)}
              </div>
              <div className="metric-foot">
                P {latest.classification.macro_precision.toFixed(3)} • R{" "}
                {latest.classification.macro_recall.toFixed(3)}
              </div>
            </div>
            <div className="card">
              <div className="metric-label">Segmentation Dice / IoU</div>
              <div className="metric-value" style={{ fontSize: "1.2rem" }}>
                {latest.segmentation.dice !== null
                  ? `${latest.segmentation.dice} / ${latest.segmentation.iou}`
                  : "N/A"}
              </div>
              <div className="metric-foot">
                {latest.segmentation.evaluated_masks} verified masks evaluated
              </div>
            </div>
            <div className="card">
              <div className="metric-label">Architecture</div>
              <div className="metric-value" style={{ fontSize: "1.1rem" }}>
                {latest.arch_key}
              </div>
              <div className="metric-foot">{latest.device}</div>
            </div>
          </div>

          <div className="grid-2">
            <div className="preview-box">
              <span className="metric-label">Confusion Matrix</span>
              <img src={latest.plots.confusion_matrix} alt="Confusion Matrix" style={{ maxHeight: 420 }} />
            </div>
            <div className="preview-box">
              <span className="metric-label">Per-Class Precision / Recall / F1</span>
              <img src={latest.plots.per_class_f1} alt="Per-Class Metrics" style={{ maxHeight: 420 }} />
            </div>
          </div>

          <div className="card">
            <h3 className="card-title">Per-Class Classification Report</h3>
            <div className="table-scroll">
              <table className="data-table mono">
                <thead>
                  <tr>
                    <th>Class</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>F1-Score</th>
                    <th>Support</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(latest.classification.per_class).map(([cls, row]) => (
                    <tr key={cls}>
                      <td>{row.display_name}</td>
                      <td>{row.precision.toFixed(4)}</td>
                      <td>{row.recall.toFixed(4)}</td>
                      <td>{row.f1.toFixed(4)}</td>
                      <td>{row.support}</td>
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
