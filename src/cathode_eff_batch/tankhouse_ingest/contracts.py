"""Typed contracts and validation helpers for electrolytic cell batch ingestion."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any, Mapping

SENTINEL_CUTOFF = -9000.0


class IngestError(ValueError):
    """Raised when an incoming cell telemetry record violates schema invariants."""


@dataclass(frozen=True)
class CellTelemetry:
    """Single electrolytic cell sample captured during a tankhouse rectifier shift."""

    sample_id: str
    cell_id: str
    busbar_bank: str
    shift_id: str
    shift_seq: int
    is_padding: bool
    cathode_amp: float
    cell_voltage_mv: float
    acid_gpl: float
    cu_gpl: float
    electrolyte_temp_c: float
    target_eff_pct: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize telemetry record into a deterministic dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class BatchShard:
    """Bounded micro-batch or busbar-bank shard prepared for downstream scaling."""

    shard_id: str
    batch_id: str
    busbar_bank: str
    shift_seq: int
    records: tuple[CellTelemetry, ...]
    padding_count: int
    future_window_count: int


@dataclass(frozen=True)
class IngestManifest:
    """Summary metadata describing an ingested tankhouse batch and its shard split."""

    batch_id: str
    shift_id: str
    max_shift_seq: int
    total_records: int
    active_records: int
    padding_records: int
    future_window_records: int
    bank_counts: dict[str, int]
    payload_digest: str
    shards: tuple[BatchShard, ...]


def is_sentinel_reading(value: float) -> bool:
    """Return True if a sensor measurement is non-finite or carries a dead-probe sentinel."""
    return (not math.isfinite(value)) or value <= SENTINEL_CUTOFF


def _require_non_empty_str(raw: Mapping[str, Any], key: str) -> str:
    val = raw.get(key)
    if not isinstance(val, str) or not val.strip():
        raise IngestError(f"Field '{key}' must be a non-empty string")
    return val.strip()


def _coerce_float(raw: Mapping[str, Any], key: str, allow_none: bool = False) -> float | None:
    val = raw.get(key)
    if val is None:
        if allow_none:
            return None
        raise IngestError(f"Field '{key}' cannot be None")
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise IngestError(f"Field '{key}' must be numeric")
    return float(val)


def build_telemetry(raw: CellTelemetry | Mapping[str, Any]) -> CellTelemetry:
    """Validate and coerce a raw mapping or CellTelemetry instance into a typed record."""
    if isinstance(raw, CellTelemetry):
        if not raw.sample_id.strip() or not raw.cell_id.strip():
            raise IngestError("sample_id and cell_id must be non-empty")
        if raw.shift_seq < 0:
            raise IngestError("shift_seq must be non-negative")
        return raw

    if not isinstance(raw, Mapping):
        raise IngestError("Telemetry payload must be a mapping or CellTelemetry")

    sample_id = _require_non_empty_str(raw, "sample_id")
    cell_id = _require_non_empty_str(raw, "cell_id")
    busbar_bank = _require_non_empty_str(raw, "busbar_bank")
    shift_id = _require_non_empty_str(raw, "shift_id")

    shift_seq_raw = raw.get("shift_seq")
    if isinstance(shift_seq_raw, bool) or not isinstance(shift_seq_raw, int) or shift_seq_raw < 0:
        raise IngestError("Field 'shift_seq' must be a non-negative integer")

    is_padding = bool(raw.get("is_padding", False))
    cathode_amp = _coerce_float(raw, "cathode_amp")
    cell_voltage_mv = _coerce_float(raw, "cell_voltage_mv")
    acid_gpl = _coerce_float(raw, "acid_gpl")
    cu_gpl = _coerce_float(raw, "cu_gpl")
    electrolyte_temp_c = _coerce_float(raw, "electrolyte_temp_c")
    target_eff_pct = _coerce_float(raw, "target_eff_pct", allow_none=True)

    return CellTelemetry(
        sample_id=sample_id,
        cell_id=cell_id,
        busbar_bank=busbar_bank,
        shift_id=shift_id,
        shift_seq=shift_seq_raw,
        is_padding=is_padding,
        cathode_amp=float(cathode_amp),
        cell_voltage_mv=float(cell_voltage_mv),
        acid_gpl=float(acid_gpl),
        cu_gpl=float(cu_gpl),
        electrolyte_temp_c=float(electrolyte_temp_c),
        target_eff_pct=target_eff_pct,
    )


def compute_payload_digest(records: tuple[CellTelemetry, ...] | list[CellTelemetry]) -> str:
    """Compute a permutation-invariant SHA-256 digest over canonicalized telemetry rows."""
    ordered = sorted(records, key=lambda rec: (rec.sample_id, rec.cell_id, rec.shift_seq))
    canonical_rows = [rec.to_dict() for rec in ordered]
    encoded = json.dumps(canonical_rows, sort_keys=True, separators=(",", ":"), allow_nan=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
