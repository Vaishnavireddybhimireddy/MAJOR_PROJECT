"""Exact (SHA-256) and perceptual (pHash) duplicate detection with group-aware tracking."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import imagehash
import pandas as pd
from PIL import Image, ImageOps

from src.config import (
    EXPERIMENTS_DIR,
    MANIFESTS_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    ensure_output_dirs,
)
from src.utils.experiments import ExperimentTracker, write_json_atomic


def compute_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hex digest by streaming file chunks."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def compute_phash_for_path(file_path_str: str) -> tuple[str, str | None, str | None]:
    """Compute perceptual hash (pHash) after EXIF transpose and RGB conversion."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with Image.open(file_path_str) as img:
                if img.format == "JPEG":
                    img.draft("RGB", (256, 256))
                img = ImageOps.exif_transpose(img).convert("RGB")
                phash_hex = str(imagehash.phash(img))
        return file_path_str, phash_hex, None
    except Exception as exc:
        return file_path_str, None, f"{type(exc).__name__}: {exc}"


def hamming_distance_64(a: int, b: int) -> int:
    """Compute Hamming distance between two 64-bit integer hashes."""
    return (a ^ b).bit_count()


class BKTree:
    """Burkhard-Keller tree for fast Hamming-distance similarity search."""

    def __init__(self) -> None:
        self.root: list[Any] | None = None

    def add(self, value: int) -> None:
        if self.root is None:
            self.root = [value, {}]
            return
        node = self.root
        while True:
            dist = hamming_distance_64(value, node[0])
            if dist == 0:
                return
            children: dict[int, list[Any]] = node[1]
            if dist not in children:
                children[dist] = [value, {}]
                return
            node = children[dist]

    def search(self, value: int, threshold: int) -> list[tuple[int, int]]:
        results: list[tuple[int, int]] = []
        if self.root is None:
            return results
        stack = [self.root]
        while stack:
            node = stack.pop()
            dist = hamming_distance_64(value, node[0])
            if dist <= threshold:
                results.append((node[0], dist))
            low = dist - threshold
            high = dist + threshold
            for edge_dist, child in node[1].items():
                if low <= edge_dist <= high:
                    stack.append(child)
        return results


class UnionFind:
    """Disjoint-set structure for connected-component grouping."""

    def __init__(self, items: list[str]) -> None:
        self.parent: dict[str, str] = {item: item for item in items}
        self.rank: dict[str, int] = {item: 0 for item in items}

    def find(self, item: str) -> str:
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != root:
            nxt = self.parent[item]
            self.parent[item] = root
            item = nxt
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def make_pair_id(image_id_a: str, image_id_b: str) -> str:
    """Create canonical order-independent pair identifier."""
    a, b = sorted((image_id_a, image_id_b))
    return f"{a}||{b}"


def _load_manual_decisions(decisions_path: Path | None) -> dict[str, dict[str, str]]:
    """Load optional manual duplicate review decisions keyed by pair_id or sha256."""
    if decisions_path is None or not decisions_path.exists():
        return {}
    df = pd.read_csv(decisions_path)
    decisions: dict[str, dict[str, str]] = {}
    for _, row in df.iterrows():
        key = str(row.get("key", "")).strip()
        if not key:
            continue
        decisions[key] = {
            "decision": str(row.get("decision", "")).strip().lower(),
            "chosen_class": str(row.get("chosen_class", "")).strip(),
            "chosen_image_id": str(row.get("chosen_image_id", "")).strip(),
            "notes": str(row.get("notes", "")).strip(),
        }
    return decisions


def _compute_all_sha256(
    manifest_df: pd.DataFrame, project_root: Path
) -> dict[str, list[dict[str, Any]]]:
    """Group manifest rows by SHA-256 digest."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in manifest_df.to_dict(orient="records"):
        abs_path = project_root / str(row["rel_path"])
        sha = compute_sha256(abs_path)
        row["sha256"] = sha
        groups[sha].append(row)
    return groups


def _compute_all_phashes(
    records: list[dict[str, Any]],
    project_root: Path,
    max_workers: int,
) -> dict[str, str | None]:
    """Compute pHashes for retained candidate images using bounded parallelism."""
    abs_paths = [str(project_root / str(rec["rel_path"])) for rec in records]
    path_to_id = {
        str(project_root / str(rec["rel_path"])): str(rec["image_id"]) for rec in records
    }
    id_to_phash: dict[str, str | None] = {}

    if max_workers <= 1 or len(abs_paths) < 32:
        for p in abs_paths:
            _, phash_hex, _ = compute_phash_for_path(p)
            id_to_phash[path_to_id[p]] = phash_hex
        return id_to_phash

    workers = min(max_workers, os.cpu_count() or 2)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for p, phash_hex, _ in pool.map(compute_phash_for_path, abs_paths, chunksize=32):
            id_to_phash[path_to_id[p]] = phash_hex
    return id_to_phash


def run_duplicate_detection(
    original_manifest_path: Path = MANIFESTS_DIR / "original_image_manifest.csv",
    manifests_dir: Path = MANIFESTS_DIR,
    reports_dir: Path = REPORTS_DIR,
    experiments_dir: Path = EXPERIMENTS_DIR,
    project_root: Path = PROJECT_ROOT,
    phash_threshold: int = 6,
    decisions_path: Path | None = None,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Execute SHA-256 exact deduplication, pHash near-duplicate analysis, and grouping."""
    if not original_manifest_path.exists():
        raise FileNotFoundError(
            f"Original manifest not found at {original_manifest_path}. Run dataset inspection first."
        )

    manifests_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    default_decisions_file = manifests_dir / "duplicate_review_decisions.csv"
    active_decisions_path = decisions_path or default_decisions_file

    tracker = ExperimentTracker(base_dir=experiments_dir)
    exp = tracker.create_experiment(
        stage="duplicate_detection",
        dataset_version="raw_v1",
        config={
            "original_manifest_path": str(original_manifest_path),
            "phash_threshold": phash_threshold,
            "decisions_path": str(active_decisions_path),
            "max_workers": max_workers,
        },
    )

    try:
        manifest_df = pd.read_csv(original_manifest_path)
        manual_decisions = _load_manual_decisions(active_decisions_path)
        sha_groups = _compute_all_sha256(manifest_df, project_root=project_root)

        exact_dup_rows: list[dict[str, Any]] = []
        cross_class_conflict_rows: list[dict[str, Any]] = []
        excluded_rows: list[dict[str, Any]] = []
        clean_candidates: list[dict[str, Any]] = []

        exact_group_counter = 0
        same_class_exact_groups = 0
        cross_class_exact_groups = 0
        exact_copies_removed = 0

        for sha, items in sorted(sha_groups.items(), key=lambda kv: kv[0]):
            items_sorted = sorted(items, key=lambda r: str(r["image_id"]))
            classes = sorted({str(r["class_folder"]) for r in items_sorted})
            is_dup = len(items_sorted) > 1
            is_cross_class = len(classes) > 1

            if is_dup:
                exact_group_counter += 1
                group_label = f"exact_{exact_group_counter:04d}"
                for item in items_sorted:
                    exact_dup_rows.append(
                        {
                            "exact_group_id": group_label,
                            "sha256": sha,
                            "group_size": len(items_sorted),
                            "is_cross_class": is_cross_class,
                            "image_id": item["image_id"],
                            "rel_path": item["rel_path"],
                            "filename": item["filename"],
                            "class_folder": item["class_folder"],
                            "class_display": item["class_display"],
                        }
                    )

            if is_cross_class:
                decision_entry = manual_decisions.get(sha, {})
                decision = decision_entry.get("decision", "pending_review")
                chosen_id = decision_entry.get("chosen_image_id", "")
                if decision == "resolved" and chosen_id:
                    chosen_items = [r for r in items_sorted if r["image_id"] == chosen_id]
                    if chosen_items:
                        rep = dict(chosen_items[0])
                        rep["duplicate_copies_removed"] = len(items_sorted) - 1
                        clean_candidates.append(rep)
                        for other in items_sorted:
                            if other["image_id"] != chosen_id:
                                excluded_rows.append(
                                    {
                                        "image_id": other["image_id"],
                                        "rel_path": other["rel_path"],
                                        "class_folder": other["class_folder"],
                                        "sha256": sha,
                                        "exclusion_reason": "cross_class_exact_resolved_other",
                                    }
                                )
                        continue

                cross_class_exact_groups += 1
                for item in items_sorted:
                    conflict_row = {
                        "conflict_type": "exact_sha256",
                        "conflict_key": sha,
                        "distance": 0,
                        "classes_involved": "|".join(classes),
                        "review_status": "pending_review",
                        "image_id": item["image_id"],
                        "rel_path": item["rel_path"],
                        "class_folder": item["class_folder"],
                        "class_display": item["class_display"],
                        "sha256": sha,
                    }
                    cross_class_conflict_rows.append(conflict_row)
                    excluded_rows.append(
                        {
                            "image_id": item["image_id"],
                            "rel_path": item["rel_path"],
                            "class_folder": item["class_folder"],
                            "sha256": sha,
                            "exclusion_reason": "cross_class_exact_conflict_pending_review",
                        }
                    )
            else:
                if is_dup:
                    same_class_exact_groups += 1
                    exact_copies_removed += len(items_sorted) - 1
                rep = dict(items_sorted[0])
                rep["duplicate_copies_removed"] = len(items_sorted) - 1
                clean_candidates.append(rep)
                for dup_copy in items_sorted[1:]:
                    excluded_rows.append(
                        {
                            "image_id": dup_copy["image_id"],
                            "rel_path": dup_copy["rel_path"],
                            "class_folder": dup_copy["class_folder"],
                            "sha256": sha,
                            "exclusion_reason": "exact_duplicate_same_class",
                        }
                    )

        # Compute pHashes for all exact-deduplicated candidates.
        id_to_phash = _compute_all_phashes(
            clean_candidates, project_root=project_root, max_workers=max_workers
        )
        for rec in clean_candidates:
            rec["phash"] = id_to_phash.get(str(rec["image_id"]))

        clean_df = pd.DataFrame(clean_candidates)

        # Build BK-tree over integer pHashes.
        hash_to_records: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for rec in clean_candidates:
            phash_hex = rec.get("phash")
            if phash_hex:
                hash_to_records[int(phash_hex, 16)].append(rec)

        tree = BKTree()
        for h_val in hash_to_records:
            tree.add(h_val)

        near_dup_pairs: list[dict[str, Any]] = []
        seen_pair_ids: set[str] = set()
        cross_class_near_image_ids: set[str] = set()

        for h_val in sorted(hash_to_records.keys()):
            matches = tree.search(h_val, phash_threshold)
            for matched_val, dist in matches:
                if matched_val < h_val:
                    continue
                recs_a = hash_to_records[h_val]
                recs_b = hash_to_records[matched_val]
                for ra in recs_a:
                    for rb in recs_b:
                        if ra["image_id"] >= rb["image_id"]:
                            continue
                        pid = make_pair_id(str(ra["image_id"]), str(rb["image_id"]))
                        if pid in seen_pair_ids:
                            continue
                        seen_pair_ids.add(pid)
                        is_cross = ra["class_folder"] != rb["class_folder"]
                        manual = manual_decisions.get(pid, {})
                        manual_decision = manual.get("decision", "")

                        if manual_decision in {"confirmed", "uncertain", "rejected"}:
                            status = manual_decision
                        elif is_cross:
                            status = "pending_cross_class_review"
                        elif dist == 0:
                            status = "confirmed"
                        else:
                            status = "uncertain"

                        pair_row = {
                            "pair_id": pid,
                            "image_id_a": ra["image_id"],
                            "image_id_b": rb["image_id"],
                            "rel_path_a": ra["rel_path"],
                            "rel_path_b": rb["rel_path"],
                            "class_a": ra["class_folder"],
                            "class_b": rb["class_folder"],
                            "phash_a": ra["phash"],
                            "phash_b": rb["phash"],
                            "hamming_distance": int(dist),
                            "is_cross_class": is_cross,
                            "review_status": status,
                        }
                        near_dup_pairs.append(pair_row)

                        if is_cross and status != "rejected":
                            cross_class_near_image_ids.add(str(ra["image_id"]))
                            cross_class_near_image_ids.add(str(rb["image_id"]))
                            cross_class_conflict_rows.append(
                                {
                                    "conflict_type": "near_duplicate_phash",
                                    "conflict_key": pid,
                                    "distance": int(dist),
                                    "classes_involved": "|".join(
                                        sorted({str(ra["class_folder"]), str(rb["class_folder"])})
                                    ),
                                    "review_status": status,
                                    "image_id": ra["image_id"],
                                    "rel_path": ra["rel_path"],
                                    "class_folder": ra["class_folder"],
                                    "class_display": ra["class_display"],
                                    "sha256": ra["sha256"],
                                }
                            )
                            cross_class_conflict_rows.append(
                                {
                                    "conflict_type": "near_duplicate_phash",
                                    "conflict_key": pid,
                                    "distance": int(dist),
                                    "classes_involved": "|".join(
                                        sorted({str(ra["class_folder"]), str(rb["class_folder"])})
                                    ),
                                    "review_status": status,
                                    "image_id": rb["image_id"],
                                    "rel_path": rb["rel_path"],
                                    "class_folder": rb["class_folder"],
                                    "class_display": rb["class_display"],
                                    "sha256": rb["sha256"],
                                }
                            )

        # Hold unresolved cross-class near-duplicate images out of final grouped manifest
        # so conflicting labels are never automatically retained without manual review.
        final_records: list[dict[str, Any]] = []
        for rec in clean_candidates:
            img_id = str(rec["image_id"])
            if img_id in cross_class_near_image_ids:
                excluded_rows.append(
                    {
                        "image_id": img_id,
                        "rel_path": rec["rel_path"],
                        "class_folder": rec["class_folder"],
                        "sha256": rec["sha256"],
                        "exclusion_reason": "cross_class_near_duplicate_pending_review",
                    }
                )
            else:
                final_records.append(dict(rec))

        # Connected components over non-rejected near-duplicate pairs to prevent split leakage.
        final_ids = [str(r["image_id"]) for r in final_records]
        final_id_set = set(final_ids)
        uf = UnionFind(final_ids)
        uncertain_ids: set[str] = set()
        degree_map: dict[str, int] = defaultdict(int)

        for pair in near_dup_pairs:
            if pair["review_status"] == "rejected":
                continue
            a, b = str(pair["image_id_a"]), str(pair["image_id_b"])
            if a in final_id_set and b in final_id_set:
                uf.union(a, b)
                degree_map[a] += 1
                degree_map[b] += 1
                if pair["review_status"] == "uncertain":
                    uncertain_ids.add(a)
                    uncertain_ids.add(b)

        root_to_members: dict[str, list[str]] = defaultdict(list)
        for img_id in final_ids:
            root_to_members[uf.find(img_id)].append(img_id)

        sorted_roots = sorted(
            root_to_members.keys(), key=lambda r: min(root_to_members[r])
        )
        root_to_group_id = {
            root: f"grp_{idx:05d}" for idx, root in enumerate(sorted_roots, start=1)
        }

        for rec in final_records:
            img_id = str(rec["image_id"])
            root = uf.find(img_id)
            rec["group_id"] = root_to_group_id[root]
            rec["group_size"] = len(root_to_members[root])
            rec["near_dup_degree"] = degree_map.get(img_id, 0)
            rec["has_uncertain_match"] = img_id in uncertain_ids

        final_df = pd.DataFrame(final_records)
        exact_df = pd.DataFrame(
            exact_dup_rows,
            columns=[
                "exact_group_id",
                "sha256",
                "group_size",
                "is_cross_class",
                "image_id",
                "rel_path",
                "filename",
                "class_folder",
                "class_display",
            ],
        )
        near_df = pd.DataFrame(
            near_dup_pairs,
            columns=[
                "pair_id",
                "image_id_a",
                "image_id_b",
                "rel_path_a",
                "rel_path_b",
                "class_a",
                "class_b",
                "phash_a",
                "phash_b",
                "hamming_distance",
                "is_cross_class",
                "review_status",
            ],
        )
        conflicts_df = pd.DataFrame(
            cross_class_conflict_rows,
            columns=[
                "conflict_type",
                "conflict_key",
                "distance",
                "classes_involved",
                "review_status",
                "image_id",
                "rel_path",
                "class_folder",
                "class_display",
                "sha256",
            ],
        )
        excluded_df = pd.DataFrame(
            excluded_rows,
            columns=[
                "image_id",
                "rel_path",
                "class_folder",
                "sha256",
                "exclusion_reason",
            ],
        )

        # Save all required manifests and reports.
        clean_manifest_path = manifests_dir / "cleaned_image_manifest.csv"
        grouped_manifest_path = manifests_dir / "final_grouped_manifest.csv"
        excluded_manifest_path = manifests_dir / "excluded_images_manifest.csv"
        exact_report_path = reports_dir / "exact_duplicates_report.csv"
        near_report_path = reports_dir / "near_duplicates_report.csv"
        conflicts_report_path = reports_dir / "cross_class_conflicts.csv"
        summary_json_path = reports_dir / "duplicate_detection_summary.json"
        summary_md_path = reports_dir / "duplicate_detection_report.md"

        clean_df.to_csv(clean_manifest_path, index=False)
        final_df.to_csv(grouped_manifest_path, index=False)
        excluded_df.to_csv(excluded_manifest_path, index=False)
        exact_df.to_csv(exact_report_path, index=False)
        near_df.to_csv(near_report_path, index=False)
        conflicts_df.to_csv(conflicts_report_path, index=False)

        near_status_counts = (
            {str(k): int(v) for k, v in near_df["review_status"].value_counts().items()}
            if not near_df.empty
            else {}
        )
        exclusion_counts = (
            {str(k): int(v) for k, v in excluded_df["exclusion_reason"].value_counts().items()}
            if not excluded_df.empty
            else {}
        )
        final_class_counts = (
            {
                str(k): int(v)
                for k, v in final_df["class_folder"].value_counts().sort_index().items()
            }
            if not final_df.empty
            else {}
        )

        multi_image_groups = sum(
            1 for members in root_to_members.values() if len(members) > 1
        )
        max_group_size = max(
            (len(members) for members in root_to_members.values()), default=0
        )

        summary: dict[str, Any] = {
            "experiment_id": exp.experiment_id,
            "input_valid_images": len(manifest_df),
            "unique_sha256_hashes": len(sha_groups),
            "same_class_exact_duplicate_groups": same_class_exact_groups,
            "cross_class_exact_conflict_groups": cross_class_exact_groups,
            "exact_duplicate_copies_removed": exact_copies_removed,
            "cleaned_candidates_after_exact_dedup": len(clean_df),
            "phash_threshold": phash_threshold,
            "near_duplicate_pairs_total": len(near_df),
            "near_duplicate_status_counts": near_status_counts,
            "cross_class_near_duplicate_images_held": len(cross_class_near_image_ids),
            "final_grouped_images_count": len(final_df),
            "total_connected_component_groups": len(root_to_members),
            "multi_image_connected_groups": multi_image_groups,
            "max_connected_group_size": max_group_size,
            "exclusion_counts": exclusion_counts,
            "final_class_counts": final_class_counts,
            "accounting_check_passed": (
                len(final_df) + len(excluded_df) == len(manifest_df)
            ),
            "artifacts": {
                "cleaned_image_manifest": str(
                    clean_manifest_path.relative_to(project_root)
                ),
                "final_grouped_manifest": str(
                    grouped_manifest_path.relative_to(project_root)
                ),
                "excluded_images_manifest": str(
                    excluded_manifest_path.relative_to(project_root)
                ),
                "exact_duplicates_report": str(
                    exact_report_path.relative_to(project_root)
                ),
                "near_duplicates_report": str(
                    near_report_path.relative_to(project_root)
                ),
                "cross_class_conflicts_report": str(
                    conflicts_report_path.relative_to(project_root)
                ),
            },
        }

        write_json_atomic(summary_json_path, summary)
        summary_md_path.write_text(
            _build_duplicate_markdown(summary), encoding="utf-8"
        )

        tracker.complete_experiment(
            exp.experiment_id,
            results={
                "input_valid_images": summary["input_valid_images"],
                "cleaned_candidates_after_exact_dedup": summary[
                    "cleaned_candidates_after_exact_dedup"
                ],
                "final_grouped_images_count": summary["final_grouped_images_count"],
                "near_duplicate_pairs_total": summary["near_duplicate_pairs_total"],
                "total_connected_component_groups": summary[
                    "total_connected_component_groups"
                ],
                "accounting_check_passed": summary["accounting_check_passed"],
            },
        )
        return summary
    except Exception as exc:
        tracker.fail_experiment(exp.experiment_id, str(exc))
        raise


def _build_duplicate_markdown(summary: dict[str, Any]) -> str:
    """Format duplicate detection summary as markdown report."""
    lines = [
        "# Duplicate Detection & Grouping Report",
        "",
        f"- **Input Valid Images:** {summary['input_valid_images']}",
        f"- **Unique SHA-256 Hashes:** {summary['unique_sha256_hashes']}",
        f"- **Same-Class Exact Duplicate Groups:** {summary['same_class_exact_duplicate_groups']}",
        f"- **Exact Duplicate Copies Removed:** {summary['exact_duplicate_copies_removed']}",
        f"- **Cross-Class Exact Conflict Groups Held:** {summary['cross_class_exact_conflict_groups']}",
        f"- **Candidates After Exact Dedup:** {summary['cleaned_candidates_after_exact_dedup']}",
        f"- **pHash Hamming Threshold:** {summary['phash_threshold']}",
        f"- **Near-Duplicate Pairs Found:** {summary['near_duplicate_pairs_total']}",
        f"- **Cross-Class Near-Duplicate Images Held:** {summary['cross_class_near_duplicate_images_held']}",
        f"- **Final Grouped Images:** {summary['final_grouped_images_count']}",
        f"- **Connected Component Groups:** {summary['total_connected_component_groups']} "
        f"({summary['multi_image_connected_groups']} multi-image groups, max size {summary['max_connected_group_size']})",
        f"- **Accounting Check (Final + Excluded == Input):** {summary['accounting_check_passed']}",
        "",
        "## Final Class Counts",
        "",
        "| Class Folder | Count |",
        "| --- | ---: |",
    ]
    for cls_name, cnt in summary["final_class_counts"].items():
        lines.append(f"| `{cls_name}` | {cnt} |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    """CLI entrypoint for duplicate detection."""
    parser = argparse.ArgumentParser(
        description="Run SHA-256 and pHash duplicate detection."
    )
    parser.add_argument("--threshold", type=int, default=6)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--decisions", type=Path, default=None)
    args = parser.parse_args()
    ensure_output_dirs()
    summary = run_duplicate_detection(
        phash_threshold=args.threshold,
        max_workers=args.workers,
        decisions_path=args.decisions,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
