"""Contracts for cross-shift segmented continuation and breakpoint-resume links."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

CHAIN_OPEN = "open"
CHAIN_SEALED = "sealed"
CHAIN_VOID = "void"

DECISION_PENDING = "pending"
DECISION_READY = "ready_to_seal"


@dataclass(frozen=True)
class SegmentAppendResult:
    """Outcome of appending one busbar-bank segment to a shift chain."""

    chain_id: str
    segment_id: str
    segment_seq: int
    busbar_bank: str
    accepted_records: int
    dropped_duplicates: int
    idempotent_replay: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize append outcome to dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class ChainPreview:
    """Early-warning efficiency preview and system seal decision for a shift chain."""

    chain_id: str
    shift_id: str
    shift_seq: int
    policy_version: str
    status: str
    expected_banks: tuple[str, ...]
    arrived_banks: tuple[str, ...]
    missing_banks: tuple[str, ...]
    coverage_ratio: float
    segment_count: int
    received_segment_ids: tuple[str, ...]
    stored_records: int
    dedup_dropped: int
    valid_count: int
    labeled_count: int
    mean_loss: float | None
    raw_amp_mean: float
    raw_amp_std: float
    raw_voltage_mean: float
    raw_voltage_std: float
    decision: str
    decision_reason: str
    sealed_batch_id: str | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize preview to a JSON-compatible dictionary."""
        data = asdict(self)
        for key in ("expected_banks", "arrived_banks", "missing_banks", "received_segment_ids"):
            data[key] = list(getattr(self, key))
        return data
