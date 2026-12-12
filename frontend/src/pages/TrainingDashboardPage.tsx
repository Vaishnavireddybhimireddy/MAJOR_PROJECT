import { useEffect, useState } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api";
import type { HardwareResponse, TrainingRunSummary, TrainingTaskStatus } from "../types";

export function TrainingDashboardPage() {
  const [runs, setRuns] = useState<TrainingRunSummary[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string>("");
  const [hardware, setHardware] = useState<HardwareResponse | null>(null);
  const [activeTask, setActiveTask] = useState<TrainingTaskStatus | null>(null);

  const [archKey, setArchKey] = useState("multitask_unet");
  const [epochs, setEpochs] = useState(2);
  const [batchSize, setBatchSize] = useState(8);
  const [lr, setLr] = useState(0.0003);
  const [encoderLr, setEncoderLr] = useState(0.0001);
  const [freezeEpochs, setFreezeEpochs] = useState(1);
  const [devicePref, setDevicePref] = useState("auto");
  const [smokeTest, setSmokeTest] = useState(true);
  const [resumeFrom, setResumeFrom] = useState("");
  const [error, setError] = useState<string | null>(null);

  const loadRuns = () => {
    api
      .trainingRuns()
      .then((res) => {
        setRuns(res);
        if (!selectedRunId && res.length > 0) setSelectedRunId(res[0].run_id);
      })
      .catch((err) => setError(err instanceof Error ? err.message : String(err)));
  };

  useEffect(() => {
    loadRuns();
    api.hardware().then(setHardware).catch(() => {});
  }, []);

  const handleStart = async () => {
    setError(null);
    try {
      const task = await api.startTraining({
        arch_key: archKey,
        epochs,
        batch_size: batchSize,
        lr,
        encoder_lr: encoderLr,
        freeze_encoder_epochs: freezeEpochs,
        device_preference: devicePref,
        smoke_test: smokeTest,
        resume_from: resumeFrom || null,
      });
      setActiveTask(task);

      const wsProto = window.location.protocol === "https:" ? "wss" : "ws";
      const ws = new WebSocket(`${wsProto}://${window.location.host}/ws/training/${task.task_id}`);
      ws.onmessage = (ev) => {
        const update = JSON.parse(ev.data) as TrainingTaskStatus;
        setActiveTask(update);
        if (update.status === "completed" || update.status === "failed") {
          loadRuns();
        }
      };
      ws.onerror = () => {
        const timer = setInterval(async () => {
          try {
            const latest = await api.trainingTaskStatus(task.task_id);
            setActiveTask(latest);
            if (latest.status === "completed" || latest.status === "failed") {
              clearInterval(timer);
              loadRuns();
            }
          } catch {
            clearInterval(timer);
          }
        }, 1000);
      };
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const selectedRun = runs.find((r) => r.run_id === selectedRunId) ?? runs[0];
  const chartHistory =
    activeTask && activeTask.history.length > 0
      ? activeTask.history
      : selectedRun?.history ?? [];

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Training Dashboard</h1>
          <p className="page-subtitle">
            Launch smoke tests or full runs, monitor live loss/F1 curves, and resume from saved checkpoints.
          </p>
        </div>
      </div>

      {error && <div className="error-banner">{error}</div>}

      <div className="grid-4">
        <div className="card">
          <div className="metric-label">Compute Resource</div>
          <div className="metric-value" style={{ fontSize: "1.1rem" }}>
            {hardware?.hardware.cuda_available
              ? hardware.hardware.gpu_name ?? "CUDA"
              : "CPU"}
          </div>
          <div className="metric-foot">
            {hardware?.hardware.gpu_total_vram_mb
              ? `${hardware.hardware.gpu_total_vram_mb} MiB VRAM`
              : "CPU-only"}
          </div>
        </div>
        <div className="card">
          <div className="metric-label">Saved Runs</div>
          <div className="metric-value">{runs.length}</div>
          <div className="metric-foot">Checkpoints persisted under checkpoints/</div>
        </div>
        <div className="card">
          <div className="metric-label">Active / Selected F1</div>
          <div className="metric-value">
            {selectedRun ? selectedRun.best_val_macro_f1.toFixed(4) : "—"}
          </div>
          <div className="metric-foot">Best validation macro F1</div>
        </div>
        <div className="card">
          <div className="metric-label">Live Task</div>
          <div className="metric-value" style={{ fontSize: "1.1rem" }}>
            {activeTask ? `${activeTask.current_epoch}/${activeTask.total_epochs}` : "Idle"}
          </div>
          <div className="metric-foot">{activeTask?.status ?? "Ready"}</div>
        </div>
      </div>

      <div className="card" style={{ marginBottom: 16 }}>
        <h3 className="card-title">Launch Training / Resume Checkpoint</h3>
        <div className="controls-row">
          <select className="select" value={archKey} onChange={(e) => setArchKey(e.target.value)}>
            <option value="efficientnet_b0">EfficientNet-B0 Baseline</option>
            <option value="efficientnet_b0_cbam">EfficientNet-B0 + CBAM</option>
            <option value="multitask_unet">EfficientNet-B0 + CBAM + Enhanced U-Net</option>
          </select>
          <label className="mono">
            Epochs:{" "}
            <input
              type="number"
              className="input"
              style={{ width: 68 }}
              min={1}
              max={100}
              value={epochs}
              onChange={(e) => setEpochs(Number(e.target.value))}
            />
          </label>
          <label className="mono">
            Batch:{" "}
            <input
              type="number"
              className="input"
              style={{ width: 68 }}
              min={1}
              max={64}
              value={batchSize}
              onChange={(e) => setBatchSize(Number(e.target.value))}
            />
          </label>
          <label className="mono">
            LR:{" "}
            <input
              type="number"
              step="0.0001"
              className="input"
              style={{ width: 92 }}
              value={lr}
              onChange={(e) => setLr(Number(e.target.value))}
            />
          </label>
          <label className="mono">
            Enc LR:{" "}
            <input
              type="number"
              step="0.00005"
              className="input"
              style={{ width: 92 }}
              value={encoderLr}
              onChange={(e) => setEncoderLr(Number(e.target.value))}
            />
          </label>
          <label className="mono">
            Freeze Epochs:{" "}
            <input
              type="number"
              className="input"
              style={{ width: 68 }}
              min={0}
              value={freezeEpochs}
              onChange={(e) => setFreezeEpochs(Number(e.target.value))}
            />
          </label>
          <select className="select" value={devicePref} onChange={(e) => setDevicePref(e.target.value)}>
            <option value="auto">auto (GPU if available)</option>
            <option value="cuda">cuda</option>
            <option value="cpu">cpu</option>
          </select>
        </div>

        <div className="controls-row" style={{ marginBottom: 0 }}>
          <label className="mono">
            <input
              type="checkbox"
              checked={smokeTest}
              onChange={(e) => setSmokeTest(e.target.checked)}
            />{" "}
            Lightweight Smoke-Test Mode (32 train / 16 val)
          </label>
          <select
            className="select"
            value={resumeFrom}
            onChange={(e) => setResumeFrom(e.target.value)}
          >
            <option value="">Fresh Training (No Resume)</option>
            {runs
              .filter((r) => r.latest_checkpoint)
              .map((r) => (
                <option key={r.run_id} value={r.latest_checkpoint!}>
                  Resume: {r.run_id} (ep {r.epochs_completed})
                </option>
              ))}
          </select>
          <button
            className="btn btn-primary"
            onClick={handleStart}
            disabled={activeTask?.status === "running"}
          >
            {activeTask?.status === "running" ? "Training Running..." : "Start Training"}
          </button>
        </div>
      </div>

      {activeTask && (
        <div className="card" style={{ marginBottom: 16 }}>
          <h3 className="card-title">Live Training Logs ({activeTask.status})</h3>
          <div className="log-box">{activeTask.logs.join("\n")}</div>
        </div>
      )}

      <div className="card" style={{ marginBottom: 16 }}>
        <div className="controls-row" style={{ justifyContent: "space-between" }}>
          <h3 className="card-title" style={{ margin: 0 }}>
            Epoch Metrics Curve
          </h3>
          <select
            className="select"
            value={selectedRunId}
            onChange={(e) => setSelectedRunId(e.target.value)}
          >
            {runs.map((r) => (
              <option key={r.run_id} value={r.run_id}>
                {r.run_id} ({r.arch_key}, {r.epochs_completed} ep)
              </option>
            ))}
          </select>
        </div>

        {chartHistory.length > 0 ? (
          <div className="grid-2" style={{ marginBottom: 0 }}>
            <div style={{ width: "100%", height: 260 }}>
              <ResponsiveContainer>
                <LineChart data={chartHistory}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="epoch" />
                  <YAxis />
                  <Tooltip />
                  <Legend />
                  <Line type="monotone" dataKey="train_loss" stroke="#0f766e" name="Train Loss" />
                  <Line type="monotone" dataKey="val_loss" stroke="#d97706" name="Val Loss" />
                </LineChart>
              </ResponsiveContainer>
            </div>
            <div style={{ width: "100%", height: 260 }}>
              <ResponsiveContainer>
                <LineChart data={chartHistory}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="epoch" />
                  <YAxis domain={[0, 1]} />
                  <Tooltip />
                  <Legend />
                  <Line type="monotone" dataKey="val_acc" stroke="#0284c7" name="Val Accuracy" />
                  <Line type="monotone" dataKey="val_macro_f1" stroke="#15803d" name="Val Macro F1" />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        ) : (
          <div className="metric-foot">Select or start a training run to view loss/F1 curves.</div>
        )}
      </div>
    </div>
  );
}
