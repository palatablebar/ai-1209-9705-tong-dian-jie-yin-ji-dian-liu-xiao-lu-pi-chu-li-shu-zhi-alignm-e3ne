"""Contracts and parity distance helpers for short-circuit cell arbitration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from cathode_eff_batch.amp_weight_stepper import StepOutcome
from cathode_eff_batch.busbar_shard_agg import MergedBankStats


@dataclass(frozen=True)
class ShortCellFlag:
    """Isolated electrolytic cell exhibiting short-circuit electrical signature."""

    batch_id: str
    sample_id: str
    cell_id: str
    busbar_bank: str
    measured_voltage_mv: float
    measured_amp: float
    amp_ratio: float
    reason: str


@dataclass(frozen=True)
class BatchArbitrationResult:
    """Final quarantine and commit eligibility decision for a reconciled batch."""

    batch_id: str
    policy_version: str
    commit_status: str
    accepted: bool
    parity_delta: float
    shorted_cells: tuple[ShortCellFlag, ...]
    shorted_ratio: float
    decision_reason: str


def compute_stats_parity_delta(
    reference_stats: MergedBankStats,
    sharded_stats: MergedBankStats,
    reference_step: StepOutcome | None = None,
    sharded_step: StepOutcome | None = None,
) -> float:
    """Compute maximum absolute numerical deviation across moments and updated weights."""
    if reference_stats.valid_count != sharded_stats.valid_count:
        return float("inf")

    deltas: list[float] = [
        abs(reference_stats.raw_amp_mean - sharded_stats.raw_amp_mean),
        abs(reference_stats.raw_amp_std - sharded_stats.raw_amp_std),
        abs(reference_stats.raw_voltage_mean - sharded_stats.raw_voltage_mean),
        abs(reference_stats.raw_voltage_std - sharded_stats.raw_voltage_std),
    ]
    for a, b in zip(reference_stats.feature_means, sharded_stats.feature_means):
        deltas.append(abs(a - b))
    for a, b in zip(reference_stats.feature_variances, sharded_stats.feature_variances):
        deltas.append(abs(a - b))

    if reference_step is not None and sharded_step is not None:
        deltas.append(abs(reference_step.new_bias - sharded_step.new_bias))
        deltas.append(abs(reference_step.clipped_grad_norm - sharded_step.clipped_grad_norm))
        for wa, wb in zip(reference_step.new_weights, sharded_step.new_weights):
            deltas.append(abs(wa - wb))

    return max(deltas) if deltas else 0.0
