"""Data contracts for reconciliation outcomes, state snapshots, and audit reports."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from cathode_eff_batch.shift_chain_linker import ChainPreview, SegmentAppendResult


@dataclass(frozen=True)
class ReconciliationReport:
    """Complete pre/post reduction reconciliation result for one submitted batch."""

    batch_id: str
    shift_id: str
    shift_seq: int
    policy_version: str
    commit_status: str
    accepted: bool
    idempotent_replay: bool
    decision_reason: str
    total_slots: int
    valid_count: int
    padding_slots: int
    sentinel_slots: int
    future_window_slots: int
    quarantined_cells: int
    shorted_cell_ids: tuple[str, ...]
    parity_delta: float
    raw_amp_mean: float
    raw_amp_std: float
    raw_voltage_mean: float
    raw_voltage_std: float
    step_count: int
    weights: tuple[float, ...]
    bias: float
    lock_rev: int
    payload_digest: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize reconciliation report into JSON-compatible dictionary."""
        data = asdict(self)
        data["shorted_cell_ids"] = list(self.shorted_cell_ids)
        data["weights"] = list(self.weights)
        return data


@dataclass(frozen=True)
class ChainAppendOutcome:
    """Result of appending a segment: preview plus the auto-seal commit when triggered."""

    append: SegmentAppendResult
    preview: ChainPreview
    commit_report: "ReconciliationReport | None"

    def to_dict(self) -> dict[str, Any]:
        """Serialize chain append outcome to dictionary."""
        return {
            "append": self.append.to_dict(),
            "preview": self.preview.to_dict(),
            "commit_report": self.commit_report.to_dict() if self.commit_report is not None else None,
        }


@dataclass(frozen=True)
class StateSummary:
    """Snapshot of active policy, model checkpoint, and commit counters."""

    active_policy: dict[str, Any]
    checkpoint: dict[str, Any]
    lock_rev: int
    active_shift_seq: int
    commit_counts: dict[str, int]
    chain_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        """Serialize state summary to dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class AuditSummary:
    """Audit trail containing commits, short-cell events, and retracted batches."""

    active_policy_version: str
    lock_rev: int
    recent_commits: list[dict[str, Any]]
    retracted_batches: list[str]
    quarantine_events: list[dict[str, Any]]
    max_observed_parity_delta: float
    voided_chains: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Serialize audit summary to dictionary."""
        return asdict(self)
