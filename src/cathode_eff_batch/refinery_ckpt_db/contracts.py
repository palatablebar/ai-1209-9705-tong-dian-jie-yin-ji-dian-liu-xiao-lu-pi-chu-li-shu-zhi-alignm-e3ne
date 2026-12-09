"""Data contracts and exceptions for the refinery checkpoint and policy ledger."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

DEFAULT_WEIGHTS: tuple[float, ...] = (0.35, -0.45, 0.20, 0.15, 0.10)
DEFAULT_BIAS = 96.4


class OptimisticLockError(RuntimeError):
    """Raised when a commit carries an outdated expected lock revision."""


class StalePolicyError(RuntimeError):
    """Raised when a batch or checkpoint targets an inactive or rolled-back policy."""


class IdempotencyConflictError(RuntimeError):
    """Raised when a batch_id is reused with a mismatched payload digest."""


class PolicyNotFoundError(KeyError):
    """Raised when a requested policy version does not exist in the ledger."""


class ChainNotFoundError(KeyError):
    """Raised when a shift chain identifier is unknown to the ledger."""


class ChainConflictError(RuntimeError):
    """Raised when a chain or segment mutation violates idempotency or lifecycle state."""


class ChainIncompleteError(RuntimeError):
    """Raised when sealing is attempted before all expected busbar banks reported."""


@dataclass(frozen=True)
class PolicyVersion:
    """Versioned electrolyte normalization, stepper, and short-cell arbitration policy."""

    version_id: str
    seq_no: int
    amp_baseline: float
    amp_scale: float
    voltage_baseline_mv: float
    voltage_scale_mv: float
    acid_ref_gpl: float
    cu_ref_gpl: float
    temp_ref_c: float
    l2_lambda: float
    learning_rate: float
    lr_decay: float
    grad_clip_norm: float
    short_voltage_mv: float
    short_amp_ratio: float
    parity_tol: float
    status: str = "active"
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize policy version to dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class CheckpointSnapshot:
    """Persisted cathode current efficiency model checkpoint bound to a policy version."""

    snapshot_id: int
    policy_version: str
    step_count: int
    weights: tuple[float, ...]
    bias: float
    accum_digest: str
    lock_rev: int
    is_active: bool
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize checkpoint snapshot to dictionary."""
        data = asdict(self)
        data["weights"] = list(self.weights)
        return data


@dataclass(frozen=True)
class BatchCommitRecord:
    """Idempotent batch commit ledger entry."""

    batch_id: str
    shift_id: str
    shift_seq: int
    policy_version: str
    payload_digest: str
    valid_count: int
    quarantined_cells: int
    parity_delta: float
    commit_status: str
    snapshot_id: int | None
    lock_rev: int
    created_at: str
    idempotent_replay: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize batch commit entry to dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class QuarantineEventRecord:
    """Recorded short-circuit or parity anomaly event."""

    event_id: int
    batch_id: str
    cell_id: str
    policy_version: str
    reason: str
    measured_voltage_mv: float
    amp_ratio: float
    created_at: str


@dataclass(frozen=True)
class LedgerState:
    """Current global ledger head state."""

    active_policy_version: str
    lock_rev: int
    active_shift_seq: int


@dataclass(frozen=True)
class RollbackResult:
    """Outcome of a policy version rollback and stale batch freeze."""

    target_version: str
    rolled_back_versions: tuple[str, ...]
    frozen_batch_ids: tuple[str, ...]
    restored_snapshot: CheckpointSnapshot
    new_lock_rev: int
    voided_chain_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ShiftChainRecord:
    """Persisted cross-shift segmented continuation chain header."""

    chain_id: str
    shift_id: str
    shift_seq: int
    policy_version: str
    status: str
    expected_banks: tuple[str, ...]
    batch_size: int
    anchor_snapshot_id: int
    anchor_step: int
    anchor_lock_rev: int
    anchor_weights: tuple[float, ...]
    anchor_bias: float
    sealed_batch_id: str | None
    created_at: str
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize chain header to dictionary."""
        data = asdict(self)
        data["expected_banks"] = list(self.expected_banks)
        data["anchor_weights"] = list(self.anchor_weights)
        return data


@dataclass(frozen=True)
class ChainSegmentRecord:
    """Persisted segment of a shift continuation chain (breakpoint-resume unit)."""

    chain_id: str
    segment_id: str
    segment_seq: int
    busbar_bank: str
    payload_digest: str
    record_count: int
    dropped_count: int
    records_json: str
    created_at: str
