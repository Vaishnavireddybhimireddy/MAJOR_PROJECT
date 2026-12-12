"""Structured experiment storage and atomic JSON persistence."""

from __future__ import annotations

import json
import os
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import EXPERIMENTS_DIR
from src.utils.reproducibility import get_dependency_versions, get_hardware_info


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically via a temporary file in the target directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.stem}_", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=False)
            handle.write("\n")
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


@dataclass
class ExperimentRecord:
    """Serializable metadata and outcome for a pipeline or training execution."""

    experiment_id: str
    stage: str
    timestamp: str
    status: str
    dataset_version: str
    model_architecture: str
    config: dict[str, Any] = field(default_factory=dict)
    hyperparameters: dict[str, Any] = field(default_factory=dict)
    results: dict[str, Any] = field(default_factory=dict)
    duration_seconds: float | None = None
    checkpoint_refs: list[str] = field(default_factory=list)
    hardware_info: dict[str, Any] = field(default_factory=dict)
    dependency_versions: dict[str, str] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert record to a JSON-serializable dictionary."""
        return asdict(self)


class ExperimentTracker:
    """Manages persistent experiment directories under experiments/<experiment_id>/."""

    METADATA_FILENAME = "experiment.json"

    def __init__(self, base_dir: Path = EXPERIMENTS_DIR) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._start_times: dict[str, float] = {}

    @staticmethod
    def generate_id(prefix: str = "exp") -> str:
        """Create a sortable UTC timestamped experiment identifier."""
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        short_hex = uuid.uuid4().hex[:6]
        safe_prefix = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in prefix)
        return f"{safe_prefix}_{stamp}_{short_hex}"

    def _record_path(self, experiment_id: str) -> Path:
        return self.base_dir / experiment_id / self.METADATA_FILENAME

    def create_experiment(
        self,
        stage: str,
        dataset_version: str = "raw_v1",
        model_architecture: str = "none",
        config: dict[str, Any] | None = None,
        hyperparameters: dict[str, Any] | None = None,
        experiment_id: str | None = None,
    ) -> ExperimentRecord:
        """Create and persist a new running experiment record."""
        exp_id = experiment_id or self.generate_id(prefix=stage)
        self._start_times[exp_id] = time.perf_counter()
        record = ExperimentRecord(
            experiment_id=exp_id,
            stage=stage,
            timestamp=datetime.now(timezone.utc).isoformat(),
            status="running",
            dataset_version=dataset_version,
            model_architecture=model_architecture,
            config=config or {},
            hyperparameters=hyperparameters or {},
            hardware_info=get_hardware_info(),
            dependency_versions=get_dependency_versions(),
        )
        write_json_atomic(self._record_path(exp_id), record.to_dict())
        return record

    def complete_experiment(
        self,
        experiment_id: str,
        results: dict[str, Any] | None = None,
        checkpoint_refs: list[str] | None = None,
    ) -> ExperimentRecord:
        """Mark an existing experiment completed with measured results."""
        record = self.load_experiment(experiment_id)
        record.status = "completed"
        record.results = results or {}
        if checkpoint_refs is not None:
            record.checkpoint_refs = checkpoint_refs
        record.duration_seconds = self._elapsed_seconds(experiment_id)
        record.error = None
        write_json_atomic(self._record_path(experiment_id), record.to_dict())
        return record

    def fail_experiment(self, experiment_id: str, error: str) -> ExperimentRecord:
        """Mark an existing experiment failed and capture its error message."""
        record = self.load_experiment(experiment_id)
        record.status = "failed"
        record.error = error
        record.duration_seconds = self._elapsed_seconds(experiment_id)
        write_json_atomic(self._record_path(experiment_id), record.to_dict())
        return record

    def _elapsed_seconds(self, experiment_id: str) -> float | None:
        start = self._start_times.pop(experiment_id, None)
        if start is None:
            return None
        return round(time.perf_counter() - start, 4)

    def load_experiment(self, experiment_id: str) -> ExperimentRecord:
        """Load a persisted experiment record by ID."""
        path = self._record_path(experiment_id)
        if not path.exists():
            raise FileNotFoundError(f"Experiment {experiment_id!r} not found at {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        return ExperimentRecord(**data)

    def list_experiments(self) -> list[ExperimentRecord]:
        """List all persisted experiment records ordered newest-first by timestamp."""
        records: list[ExperimentRecord] = []
        if not self.base_dir.exists():
            return records
        for child in self.base_dir.iterdir():
            meta_file = child / self.METADATA_FILENAME
            if child.is_dir() and meta_file.exists():
                records.append(self.load_experiment(child.name))
        records.sort(key=lambda rec: rec.timestamp, reverse=True)
        return records
