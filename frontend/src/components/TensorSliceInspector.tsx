import { useEffect, useState } from "react";
import { api } from "../api";
import type { TensorSliceResponse } from "../types";

interface Props {
  traceId: string;
  stageNumber: number;
  shape: number[];
}

export function TensorSliceInspector({ traceId, stageNumber, shape }: Props) {
  const [channel, setChannel] = useState(0);
  const [rowStart, setRowStart] = useState(0);
  const [colStart, setColStart] = useState(0);
  const [windowSize, setWindowSize] = useState(12);
  const [slice, setSlice] = useState<TensorSliceResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const height = stageNumber >= 13 ? shape[1] : shape[0];
  const width = stageNumber >= 13 ? shape[2] : shape[1];

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    api
      .tensorSlice({
        trace_id: traceId,
        stage_number: stageNumber,
        channel,
        row_start: rowStart,
        row_count: windowSize,
        col_start: colStart,
        col_count: windowSize,
      })
      .then((res) => {
        if (active) setSlice(res);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [traceId, stageNumber, channel, rowStart, colStart, windowSize]);

  return (
    <div style={{ marginTop: 14 }}>
      <div className="controls-row">
        <label className="mono">
          Channel:{" "}
          <select
            className="select"
            value={channel}
            onChange={(e) => setChannel(Number(e.target.value))}
          >
            <option value={0}>0 (R)</option>
            <option value={1}>1 (G)</option>
            <option value={2}>2 (B)</option>
          </select>
        </label>
        <label className="mono">
          Row start:{" "}
          <input
            type="number"
            className="input"
            style={{ width: 82 }}
            min={0}
            max={Math.max(0, height - 1)}
            value={rowStart}
            onChange={(e) => setRowStart(Math.max(0, Number(e.target.value)))}
          />
        </label>
        <label className="mono">
          Col start:{" "}
          <input
            type="number"
            className="input"
            style={{ width: 82 }}
            min={0}
            max={Math.max(0, width - 1)}
            value={colStart}
            onChange={(e) => setColStart(Math.max(0, Number(e.target.value)))}
          />
        </label>
        <label className="mono">
          Window:{" "}
          <select
            className="select"
            value={windowSize}
            onChange={(e) => setWindowSize(Number(e.target.value))}
          >
            <option value={8}>8×8</option>
            <option value={12}>12×12</option>
            <option value={16}>16×16</option>
          </select>
        </label>
        <button
          className="btn"
          onClick={() => setRowStart(Math.max(0, rowStart - windowSize))}
          disabled={rowStart <= 0}
        >
          ↑ Prev Rows
        </button>
        <button
          className="btn"
          onClick={() => setRowStart(Math.min(height - 1, rowStart + windowSize))}
          disabled={rowStart + windowSize >= height}
        >
          ↓ Next Rows
        </button>
        <button
          className="btn"
          onClick={() => setColStart(Math.max(0, colStart - windowSize))}
          disabled={colStart <= 0}
        >
          ← Prev Cols
        </button>
        <button
          className="btn"
          onClick={() => setColStart(Math.min(width - 1, colStart + windowSize))}
          disabled={colStart + windowSize >= width}
        >
          → Next Cols
        </button>
      </div>

      {error && <div className="error-banner">{error}</div>}
      {loading && <div className="metric-foot">Loading tensor slice from backend...</div>}

      {slice && (
        <div className="table-scroll">
          <table className="data-table mono">
            <thead>
              <tr>
                <th>row\col</th>
                {Array.from({ length: slice.col_count }, (_, idx) => (
                  <th key={idx}>{slice.col_start + idx}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {slice.values.map((rowVals, rIdx) => (
                <tr key={rIdx}>
                  <th>{slice.row_start + rIdx}</th>
                  {rowVals.map((val, cIdx) => (
                    <td key={cIdx}>
                      {stageNumber === 10 ? val.toFixed(0) : val.toFixed(4)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
