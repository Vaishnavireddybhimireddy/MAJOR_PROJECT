import { useEffect, useState } from "react";
import { api } from "../api";
import type { PipelineStageInfo, TaskStatusResponse } from "../types";

export function PipelineExplorerPage() {
  const [stages, setStages] = useState<PipelineStageInfo[]>([]);
  const [selectedKey, setSelectedKey] = useState<string>("dataset_inspection");
  const [paramText, setParamText] = useState<string>("{}");
  const [activeTask, setActiveTask] = useState<TaskStatusResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadStages = () => {
    api
      .pipelineStages()
      .then((data) => {
        setStages(data);
        if (data.length > 0 && !data.some((s) => s.stage_key === selectedKey)) {
          setSelectedKey(data[0].stage_key);
        }
      })
      .catch((err) => setError(err instanceof Error ? err.message : String(err)));
  };

  useEffect(() => {
    loadStages();
  }, []);

  const selected = stages.find((s) => s.stage_key === selectedKey) ?? stages[0];

  useEffect(() => {
    if (!selected) return;
    if (selected.stage_key === "duplicate_detection") {
      setParamText(JSON.stringify({ phash_threshold: 6, max_workers: 4 }, null, 2));
    } else if (selected.stage_key === "dataset_splitting") {
      setParamText(JSON.stringify({ seed: 42, force: false }, null, 2));
    } else if (selected.stage_key === "preprocessing_benchmark") {
      setParamText(JSON.stringify({ sample_per_bucket: 5 }, null, 2));
    } else {
      setParamText("{}");
    }
  }, [selected?.stage_key]);

  const handleRun = async (stageKey: string) => {
    setError(null);
    let parsed: Record<string, unknown> = {};
    try {
      parsed = JSON.parse(paramText || "{}");
    } catch {
      setError("Parameters must be valid JSON.");
      return;
    }

    try {
      const task = await api.runStage(stageKey, parsed);
      setActiveTask(task);

      const wsProto = window.location.protocol === "https:" ? "wss" : "ws";
      const ws = new WebSocket(`${wsProto}://${window.location.host}/ws/tasks/${task.task_id}`);
      ws.onmessage = (ev) => {
        const update = JSON.parse(ev.data) as TaskStatusResponse;
        setActiveTask(update);
        if (update.status === "completed" || update.status === "failed") {
          loadStages();
        }
      };
      ws.onerror = () => {
        const timer = setInterval(async () => {
          try {
            const latest = await api.taskStatus(task.task_id);
            setActiveTask(latest);
            if (latest.status === "completed" || latest.status === "failed") {
              clearInterval(timer);
              loadStages();
            }
          } catch {
            clearInterval(timer);
          }
        }, 800);
      };
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const downloadOutputJson = (stage: PipelineStageInfo) => {
    const blob = new Blob([JSON.stringify(stage.summary_metrics, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${stage.stage_key}_summary.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Pipeline Explorer</h1>
          <p className="page-subtitle">
            Inspect dependencies, parameters, execution duration, logs, and actual outputs for every stage.
          </p>
        </div>
        <button className="btn" onClick={loadStages}>
          Refresh Stages
        </button>
      </div>

      {error && <div className="error-banner">{error}</div>}

      <div className="stage-layout">
        <div className="stage-list">
          {stages.map((st) => (
            <button
              key={st.stage_key}
              className={`stage-item-btn ${st.stage_key === selected?.stage_key ? "active" : ""}`}
              onClick={() => setSelectedKey(st.stage_key)}
            >
              <span>
                <span className="mono">{st.stage_number}.</span> {st.stage_name}
              </span>
              <span className={`badge badge-${st.status}`}>{st.status}</span>
            </button>
          ))}
        </div>

        {selected && (
          <div className="card">
            <div className="page-header" style={{ marginBottom: 12 }}>
              <div>
                <h2 style={{ margin: 0 }}>
                  Stage {selected.stage_number}: {selected.stage_name}
                </h2>
                <p className="page-subtitle">{selected.purpose}</p>
              </div>
              <span className={`badge badge-${selected.status}`}>{selected.status}</span>
            </div>

            <div className="grid-2" style={{ marginBottom: 12 }}>
              <div className="card" style={{ background: "#f8fafc" }}>
                <div className="metric-label">Inputs</div>
                <ul className="mono" style={{ paddingLeft: 18, margin: "6px 0 0" }}>
                  {selected.inputs.map((inp) => (
                    <li key={inp}>{inp}</li>
                  ))}
                </ul>
              </div>
              <div className="card" style={{ background: "#f8fafc" }}>
                <div className="metric-label">Outputs</div>
                <ul className="mono" style={{ paddingLeft: 18, margin: "6px 0 0" }}>
                  {selected.outputs.map((out) => (
                    <li key={out}>{out}</li>
                  ))}
                </ul>
              </div>
            </div>

            <div className="controls-row">
              <span className="mono">
                Last run: {selected.last_run_at ?? "Never"} | Duration:{" "}
                {selected.duration_seconds != null ? `${selected.duration_seconds}s` : "—"}
              </span>
            </div>

            {selected.error && (
              <div className="error-banner">Last Error: {selected.error}</div>
            )}

            <div style={{ marginBottom: 12 }}>
              <div className="metric-label" style={{ marginBottom: 6 }}>
                Run Parameters (JSON)
              </div>
              <textarea
                className="input mono"
                rows={4}
                style={{ width: "100%" }}
                value={paramText}
                onChange={(e) => setParamText(e.target.value)}
                disabled={!selected.implemented}
              />
            </div>

            <div className="controls-row">
              <button
                className="btn btn-primary"
                disabled={!selected.implemented || selected.status === "running"}
                onClick={() => handleRun(selected.stage_key)}
              >
                {selected.implemented ? "Execute Stage" : "Planned in Upcoming Step"}
              </button>
              {Object.keys(selected.summary_metrics).length > 0 && (
                <button className="btn" onClick={() => downloadOutputJson(selected)}>
                  Download Stage Output JSON
                </button>
              )}
            </div>

            {activeTask && activeTask.stage_key === selected.stage_key && (
              <div style={{ marginTop: 14 }}>
                <div className="metric-label" style={{ marginBottom: 6 }}>
                  Live Execution Logs ({activeTask.status})
                </div>
                <div className="log-box">{activeTask.logs.join("\n")}</div>
              </div>
            )}

            {Object.keys(selected.summary_metrics).length > 0 && (
              <div style={{ marginTop: 14 }}>
                <div className="metric-label" style={{ marginBottom: 6 }}>
                  Actual Stage Output Summary
                </div>
                <pre className="log-box" style={{ maxHeight: 320 }}>
                  {JSON.stringify(selected.summary_metrics, null, 2)}
                </pre>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
