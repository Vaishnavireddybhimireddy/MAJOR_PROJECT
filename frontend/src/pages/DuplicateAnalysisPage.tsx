import { useEffect, useState } from "react";
import { api } from "../api";
import type {
  DuplicateSummary,
  ExactDuplicateGroup,
  NearDuplicatePair,
} from "../types";

export function DuplicateAnalysisPage() {
  const [summary, setSummary] = useState<DuplicateSummary | null>(null);
  const [mode, setMode] = useState<"near" | "exact">("near");
  const [statusFilter, setStatusFilter] = useState<string>("");
  const [crossOnly, setCrossOnly] = useState<boolean>(false);
  const [page, setPage] = useState<number>(1);
  const [nearData, setNearData] = useState<{
    total: number;
    total_pages: number;
    items: NearDuplicatePair[];
  } | null>(null);
  const [exactData, setExactData] = useState<{
    total_groups: number;
    total_pages: number;
    groups: ExactDuplicateGroup[];
  } | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .duplicatesSummary()
      .then(setSummary)
      .catch((err) => setError(err instanceof Error ? err.message : String(err)));
  }, []);

  const loadList = () => {
    setError(null);
    if (mode === "near") {
      api
        .nearDuplicates({
          status: statusFilter || undefined,
          cross_class_only: crossOnly,
          page,
          page_size: 10,
        })
        .then(setNearData)
        .catch((err) => setError(err instanceof Error ? err.message : String(err)));
    } else {
      api
        .exactDuplicates(page, 10)
        .then(setExactData)
        .catch((err) => setError(err instanceof Error ? err.message : String(err)));
    }
  };

  useEffect(() => {
    loadList();
  }, [mode, statusFilter, crossOnly, page]);

  const handleDecision = async (
    pairId: string,
    decision: "confirmed" | "uncertain" | "rejected"
  ) => {
    try {
      await api.recordDuplicateDecision(pairId, decision);
      loadList();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Duplicate & Near-Duplicate Analysis</h1>
          <p className="page-subtitle">
            Inspect SHA-256 exact matches, pHash Hamming distances, cross-class conflicts, and manual review decisions.
          </p>
        </div>
      </div>

      {error && <div className="error-banner">{error}</div>}

      {summary && (
        <div className="grid-4">
          <div className="card">
            <div className="metric-label">Exact Dedup Removed</div>
            <div className="metric-value">{summary.exact_duplicate_copies_removed.toLocaleString()}</div>
            <div className="metric-foot">
              {summary.same_class_exact_duplicate_groups} same-class groups
            </div>
          </div>
          <div className="card">
            <div className="metric-label">Cross-Class Conflicts Held</div>
            <div className="metric-value">
              {(summary.exclusion_counts["cross_class_exact_conflict_pending_review"] ?? 0) +
                summary.cross_class_near_duplicate_images_held}
            </div>
            <div className="metric-foot">
              {summary.cross_class_exact_conflict_groups} exact groups +{" "}
              {summary.cross_class_near_duplicate_images_held} near-dup imgs
            </div>
          </div>
          <div className="card">
            <div className="metric-label">pHash Pairs (dist ≤ {summary.phash_threshold})</div>
            <div className="metric-value">{summary.near_duplicate_pairs_total.toLocaleString()}</div>
            <div className="metric-foot">
              Confirmed {summary.near_duplicate_status_counts["confirmed"] ?? 0} • Uncertain{" "}
              {summary.near_duplicate_status_counts["uncertain"] ?? 0}
            </div>
          </div>
          <div className="card">
            <div className="metric-label">Final Grouped Images</div>
            <div className="metric-value">{summary.final_grouped_images_count.toLocaleString()}</div>
            <div className="metric-foot">
              {summary.total_connected_component_groups.toLocaleString()} connected groups
            </div>
          </div>
        </div>
      )}

      <div className="card">
        <div className="controls-row">
          <button
            className={`btn ${mode === "near" ? "btn-primary" : ""}`}
            onClick={() => {
              setMode("near");
              setPage(1);
            }}
          >
            Perceptual Hash Pairs (pHash)
          </button>
          <button
            className={`btn ${mode === "exact" ? "btn-primary" : ""}`}
            onClick={() => {
              setMode("exact");
              setPage(1);
            }}
          >
            Exact SHA-256 Groups
          </button>

          {mode === "near" && (
            <>
              <select
                className="select"
                value={statusFilter}
                onChange={(e) => {
                  setStatusFilter(e.target.value);
                  setPage(1);
                }}
              >
                <option value="">All Review Statuses</option>
                <option value="confirmed">confirmed</option>
                <option value="uncertain">uncertain</option>
                <option value="rejected">rejected</option>
                <option value="pending_cross_class_review">pending_cross_class_review</option>
              </select>
              <label className="mono">
                <input
                  type="checkbox"
                  checked={crossOnly}
                  onChange={(e) => {
                    setCrossOnly(e.target.checked);
                    setPage(1);
                  }}
                />{" "}
                Cross-class only
              </label>
            </>
          )}
        </div>

        {mode === "near" && nearData && (
          <>
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              {nearData.items.map((pair) => (
                <div key={pair.pair_id} className="card" style={{ background: "#f8fafc" }}>
                  <div className="controls-row" style={{ justifyContent: "space-between" }}>
                    <span className="mono">
                      Hamming Distance: <strong>{pair.hamming_distance}</strong> | Cross-Class:{" "}
                      <strong>{pair.is_cross_class ? "YES" : "No"}</strong>
                    </span>
                    <span className={`badge badge-${pair.review_status === "confirmed" ? "completed" : pair.review_status === "rejected" ? "failed" : "running"}`}>
                      {pair.review_status}
                    </span>
                  </div>
                  <div className="grid-2" style={{ marginBottom: 8 }}>
                    <div className="preview-box">
                      <img src={pair.image_url_a} alt={pair.image_id_a} style={{ maxHeight: 180 }} />
                      <div className="mono">{pair.image_id_a}</div>
                      <div className="metric-foot">pHash: {pair.phash_a}</div>
                    </div>
                    <div className="preview-box">
                      <img src={pair.image_url_b} alt={pair.image_id_b} style={{ maxHeight: 180 }} />
                      <div className="mono">{pair.image_id_b}</div>
                      <div className="metric-foot">pHash: {pair.phash_b}</div>
                    </div>
                  </div>
                  <div className="controls-row" style={{ marginBottom: 0 }}>
                    <button
                      className="btn"
                      onClick={() => handleDecision(pair.pair_id, "confirmed")}
                    >
                      Mark Confirmed
                    </button>
                    <button
                      className="btn"
                      onClick={() => handleDecision(pair.pair_id, "uncertain")}
                    >
                      Mark Uncertain (Keep Grouped)
                    </button>
                    <button
                      className="btn"
                      onClick={() => handleDecision(pair.pair_id, "rejected")}
                    >
                      Reject Match (Unlink)
                    </button>
                  </div>
                </div>
              ))}
            </div>
            <div className="controls-row" style={{ marginTop: 14, marginBottom: 0 }}>
              <button className="btn" disabled={page <= 1} onClick={() => setPage((p) => p - 1)}>
                Previous
              </button>
              <span className="mono">
                Page {page} / {nearData.total_pages || 1} ({nearData.total} pairs)
              </span>
              <button
                className="btn"
                disabled={page >= nearData.total_pages}
                onClick={() => setPage((p) => p + 1)}
              >
                Next
              </button>
            </div>
          </>
        )}

        {mode === "exact" && exactData && (
          <>
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              {exactData.groups.map((grp) => (
                <div key={grp.exact_group_id} className="card" style={{ background: "#f8fafc" }}>
                  <div className="controls-row" style={{ justifyContent: "space-between" }}>
                    <span className="mono">
                      <strong>{grp.exact_group_id}</strong> • SHA-256:{" "}
                      {grp.sha256.slice(0, 18)}... ({grp.group_size} copies)
                    </span>
                    <span className={`badge ${grp.is_cross_class ? "badge-failed" : "badge-completed"}`}>
                      {grp.is_cross_class ? "Cross-Class Conflict" : "Same-Class Exact"}
                    </span>
                  </div>
                  <div className="gallery-grid">
                    {grp.members.map((m) => (
                      <div key={m.image_id} className="thumb-card">
                        <img className="thumb-img" src={m.image_url} alt={m.filename} loading="lazy" />
                        <div className="thumb-body">
                          <strong>{m.class_display}</strong>
                          <span className="mono">{m.image_id}</span>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              ))}
            </div>
            <div className="controls-row" style={{ marginTop: 14, marginBottom: 0 }}>
              <button className="btn" disabled={page <= 1} onClick={() => setPage((p) => p - 1)}>
                Previous
              </button>
              <span className="mono">
                Page {page} / {exactData.total_pages || 1} ({exactData.total_groups} groups)
              </span>
              <button
                className="btn"
                disabled={page >= exactData.total_pages}
                onClick={() => setPage((p) => p + 1)}
              >
                Next
              </button>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
