"""Benchmark, five-way equivalence, and fault-replay contracts with telemetry synthesis."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import random
from typing import Any

from cathode_eff_batch.tankhouse_ingest import CellTelemetry


@dataclass(frozen=True)
class EquivalenceReport:
    """Comparison across single-item, micro-batch, full-batch, permuted, and bank-sharded runs."""

    item_count: int
    valid_count: int
    micro_batch_size: int
    max_moment_diff: float
    max_weight_diff: float
    max_overall_diff: float
    tolerance: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize equivalence report to dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class BenchReport:
    """Linear latency, throughput, and tracemalloc peak memory benchmark output."""

    items: int
    batch_size: int
    elapsed_ms: float
    items_per_sec: float
    p95_batch_ms: float
    peak_kib: float
    scale_ratio: float
    linear_ok: bool
    five_way_max_diff: float
    chain_elapsed_ms: float
    chain_peak_kib: float
    chain_scale_ratio: float
    chain_linear_ok: bool
    chain_alignment_max_diff: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize benchmark report to dictionary."""
        return {
            "items": self.items,
            "batch_size": self.batch_size,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "items_per_sec": round(self.items_per_sec, 2),
            "p95_batch_ms": round(self.p95_batch_ms, 4),
            "peak_kib": round(self.peak_kib, 2),
            "scale_ratio": round(self.scale_ratio, 3),
            "linear_ok": self.linear_ok,
            "five_way_max_diff": self.five_way_max_diff,
            "chain_elapsed_ms": round(self.chain_elapsed_ms, 3),
            "chain_peak_kib": round(self.chain_peak_kib, 2),
            "chain_scale_ratio": round(self.chain_scale_ratio, 3),
            "chain_linear_ok": self.chain_linear_ok,
            "chain_alignment_max_diff": self.chain_alignment_max_diff,
        }


@dataclass(frozen=True)
class ChainAlignmentReport:
    """Segmented chain continuation versus full-shift single-shot alignment proof."""

    item_count: int
    segment_count: int
    valid_count: int
    dedup_dropped: int
    chain_weight_diff: float
    chain_stats_diff: float
    direct_weight_diff: float
    direct_stats_diff: float
    tolerance: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize chain alignment report to dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class FaultReplayReport:
    """Outcome of adversarial numerical, masking, window, and ledger fault scenarios."""

    seed: int
    scenarios: dict[str, bool]
    details: dict[str, Any]
    all_passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize fault replay report to dictionary."""
        return asdict(self)


def generate_tankhouse_batch(
    count: int,
    *,
    shift_id: str = "SHIFT-20261209-A",
    shift_seq: int = 1,
    seed: int = 42,
    include_padding: int = 0,
    include_sentinels: int = 0,
    include_shorted: int = 0,
    include_future_shift: int = 0,
    amp_dc_offset: float = 32000.0,
) -> tuple[CellTelemetry, ...]:
    """Generate synthetic copper tankhouse cell telemetry with optional fault injections."""
    rng = random.Random(seed)
    banks = ("BANK-A", "BANK-B", "BANK-C", "BANK-D")
    rows: list[CellTelemetry] = []

    for idx in range(count):
        bank = banks[idx % len(banks)]
        amp_delta = rng.uniform(-350.0, 350.0)
        volt_delta = rng.uniform(-18.0, 18.0)
        acid = 185.0 + rng.uniform(-8.0, 8.0)
        cu = 45.0 + rng.uniform(-3.0, 3.0)
        temp = 63.5 + rng.uniform(-2.0, 2.0)

        is_short = idx < include_shorted
        amp = amp_dc_offset + (13500.0 if is_short else amp_delta)
        volt = (85.0 if is_short else (280.0 + volt_delta))
        target_eff = 96.4 + 0.001 * amp_delta - 0.02 * volt_delta + 0.01 * (acid - 185.0)

        rows.append(
            CellTelemetry(
                sample_id=f"SMP-{shift_seq:03d}-{idx:05d}",
                cell_id=f"CELL-{bank[-1]}-{(idx % 60):03d}",
                busbar_bank=bank,
                shift_id=shift_id,
                shift_seq=shift_seq,
                is_padding=False,
                cathode_amp=amp,
                cell_voltage_mv=volt,
                acid_gpl=acid,
                cu_gpl=cu,
                electrolyte_temp_c=temp,
                target_eff_pct=target_eff,
            )
        )

    for s_idx in range(include_sentinels):
        rows.append(
            CellTelemetry(
                sample_id=f"SEN-{shift_seq:03d}-{s_idx:04d}",
                cell_id=f"CELL-SEN-{s_idx:03d}",
                busbar_bank=banks[s_idx % len(banks)],
                shift_id=shift_id,
                shift_seq=shift_seq,
                is_padding=False,
                cathode_amp=-9999.0,
                cell_voltage_mv=278.0,
                acid_gpl=185.0,
                cu_gpl=45.0,
                electrolyte_temp_c=63.0,
                target_eff_pct=96.0,
            )
        )

    for f_idx in range(include_future_shift):
        rows.append(
            CellTelemetry(
                sample_id=f"FUT-{shift_seq + 3:03d}-{f_idx:04d}",
                cell_id=f"CELL-FUT-{f_idx:03d}",
                busbar_bank=banks[f_idx % len(banks)],
                shift_id=f"{shift_id}-NEXT",
                shift_seq=shift_seq + 3,
                is_padding=False,
                cathode_amp=amp_dc_offset + 5000.0,
                cell_voltage_mv=330.0,
                acid_gpl=210.0,
                cu_gpl=52.0,
                electrolyte_temp_c=68.0,
                target_eff_pct=91.0,
            )
        )

    for p_idx in range(include_padding):
        rows.append(
            CellTelemetry(
                sample_id=f"PAD-{shift_seq:03d}-{p_idx:04d}",
                cell_id=f"PAD-CELL-{p_idx:03d}",
                busbar_bank="PAD-BANK",
                shift_id=shift_id,
                shift_seq=shift_seq,
                is_padding=True,
                cathode_amp=99999.0,
                cell_voltage_mv=999.0,
                acid_gpl=999.0,
                cu_gpl=999.0,
                electrolyte_temp_c=999.0,
                target_eff_pct=10.0,
            )
        )

    return tuple(rows)
