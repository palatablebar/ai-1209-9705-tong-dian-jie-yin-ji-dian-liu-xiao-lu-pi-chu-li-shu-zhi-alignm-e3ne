"""Contracts and feature scaling kernels for electrolyte telemetry normalization."""

from __future__ import annotations

from dataclasses import dataclass
import math

from cathode_eff_batch.refinery_ckpt_db import PolicyVersion
from cathode_eff_batch.tankhouse_ingest import CellTelemetry, is_sentinel_reading

FEATURE_NAMES: tuple[str, ...] = (
    "amp_dev",
    "volt_dev",
    "acid_dev",
    "cu_dev",
    "temp_dev",
)
ACID_SCALE_GPL = 25.0
CU_SCALE_GPL = 10.0
TEMP_SCALE_C = 5.0
ZERO_FEATURES: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)


class NormalizationPolicyError(ValueError):
    """Raised when normalization receives an invalid or inactive policy configuration."""


@dataclass(frozen=True)
class NormalizedSample:
    """Policy-bound normalized sample with explicit zero-masking for invalid slots."""

    sample_id: str
    cell_id: str
    busbar_bank: str
    shift_seq: int
    policy_version: str
    valid_mask: float
    exclusion_reason: str
    features: tuple[float, ...]
    raw_amp: float
    raw_voltage_mv: float
    target_eff_pct: float | None


@dataclass(frozen=True)
class MaskBreakdown:
    """Counts of valid vs masked-out telemetry records within a shard."""

    total_slots: int
    valid_slots: int
    padding_slots: int
    sentinel_slots: int
    future_window_slots: int


@dataclass(frozen=True)
class NormalizedShard:
    """Normalized shard tagged with policy version and slot masking summary."""

    shard_id: str
    batch_id: str
    busbar_bank: str
    shift_seq: int
    policy_version: str
    samples: tuple[NormalizedSample, ...]
    mask_stats: MaskBreakdown


def has_dead_sensor(record: CellTelemetry) -> bool:
    """Return True if any required physical reading is non-finite or a sentinel value."""
    readings = (
        record.cathode_amp,
        record.cell_voltage_mv,
        record.acid_gpl,
        record.cu_gpl,
        record.electrolyte_temp_c,
    )
    if any(is_sentinel_reading(val) for val in readings):
        return True
    if record.target_eff_pct is not None and not math.isfinite(record.target_eff_pct):
        return True
    if record.target_eff_pct is not None and record.target_eff_pct <= -9000.0:
        return True
    return False


def scale_features(record: CellTelemetry, policy: PolicyVersion) -> tuple[float, ...]:
    """Center and scale cell electrical and electrolyte features under the given policy."""
    if policy.amp_scale <= 0.0 or policy.voltage_scale_mv <= 0.0:
        raise NormalizationPolicyError("Policy amp_scale and voltage_scale_mv must be positive")
    amp_dev = (record.cathode_amp - policy.amp_baseline) / policy.amp_scale
    volt_dev = (record.cell_voltage_mv - policy.voltage_baseline_mv) / policy.voltage_scale_mv
    acid_dev = (record.acid_gpl - policy.acid_ref_gpl) / ACID_SCALE_GPL
    cu_dev = (record.cu_gpl - policy.cu_ref_gpl) / CU_SCALE_GPL
    temp_dev = (record.electrolyte_temp_c - policy.temp_ref_c) / TEMP_SCALE_C
    return (amp_dev, volt_dev, acid_dev, cu_dev, temp_dev)
