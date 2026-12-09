"""Service for short-circuit electrolytic cell isolation and parity threshold gating."""

from __future__ import annotations

from typing import Sequence

from cathode_eff_batch.amp_weight_stepper import StepOutcome
from cathode_eff_batch.busbar_shard_agg import MergedBankStats
from cathode_eff_batch.electrolyte_norm import NormalizedShard
from cathode_eff_batch.refinery_ckpt_db import PolicyVersion

from .contracts import (
    BatchArbitrationResult,
    ShortCellFlag,
    compute_stats_parity_delta,
)

SEVERE_SHORT_FACTOR = 0.6
MAX_SHORTED_BATCH_RATIO = 0.50


class ShortCellQuarantineService:
    """Detects shorted cells and blocks commits with cross-batch parity drift or stale policy."""

    def detect_shorted_cells(
        self,
        batch_id: str,
        shards: Sequence[NormalizedShard],
        bank_stats: MergedBankStats,
        policy: PolicyVersion,
    ) -> tuple[ShortCellFlag, ...]:
        """Inspect unmasked samples for low-voltage high-current short-circuit signatures."""
        if bank_stats.valid_count == 0:
            return ()
        amp_baseline = max(min(abs(bank_stats.raw_amp_mean), abs(policy.amp_baseline)), 1.0)
        flagged: list[ShortCellFlag] = []

        for shard in shards:
            for sample in shard.samples:
                if sample.valid_mask != 1.0:
                    continue
                amp_ratio = sample.raw_amp / amp_baseline
                low_voltage = sample.raw_voltage_mv <= policy.short_voltage_mv
                high_amp = amp_ratio >= policy.short_amp_ratio
                severe_drop = sample.raw_voltage_mv <= (policy.short_voltage_mv * SEVERE_SHORT_FACTOR)
                if low_voltage and (high_amp or severe_drop):
                    reason = "severe_voltage_collapse" if severe_drop and not high_amp else "short_circuit_surge"
                    flagged.append(
                        ShortCellFlag(
                            batch_id=batch_id,
                            sample_id=sample.sample_id,
                            cell_id=sample.cell_id,
                            busbar_bank=sample.busbar_bank,
                            measured_voltage_mv=sample.raw_voltage_mv,
                            measured_amp=sample.raw_amp,
                            amp_ratio=amp_ratio,
                            reason=reason,
                        )
                    )

        flagged.sort(key=lambda f: (f.sample_id, f.cell_id))
        return tuple(flagged)

    def arbitrate_batch(
        self,
        *,
        batch_id: str,
        shards: Sequence[NormalizedShard],
        sharded_stats: MergedBankStats,
        reference_stats: MergedBankStats,
        sharded_step: StepOutcome,
        reference_step: StepOutcome,
        policy: PolicyVersion,
        active_policy_version: str,
    ) -> BatchArbitrationResult:
        """Arbitrate whether a batch is safe to commit or must be quarantined."""
        if policy.status != "active" or policy.version_id != active_policy_version:
            return BatchArbitrationResult(
                batch_id=batch_id,
                policy_version=policy.version_id,
                commit_status="quarantined",
                accepted=False,
                parity_delta=0.0,
                shorted_cells=(),
                shorted_ratio=0.0,
                decision_reason="stale_policy_rejected",
            )

        parity_delta = compute_stats_parity_delta(
            reference_stats=reference_stats,
            sharded_stats=sharded_stats,
            reference_step=reference_step,
            sharded_step=sharded_step,
        )
        shorted = self.detect_shorted_cells(batch_id, shards, sharded_stats, policy)
        valid_count = max(sharded_stats.valid_count, 0)
        shorted_ratio = (len(shorted) / valid_count) if valid_count > 0 else 0.0

        if parity_delta > policy.parity_tol:
            return BatchArbitrationResult(
                batch_id=batch_id,
                policy_version=policy.version_id,
                commit_status="quarantined",
                accepted=False,
                parity_delta=parity_delta,
                shorted_cells=shorted,
                shorted_ratio=shorted_ratio,
                decision_reason="parity_tolerance_exceeded",
            )

        if valid_count > 0 and shorted_ratio > MAX_SHORTED_BATCH_RATIO:
            return BatchArbitrationResult(
                batch_id=batch_id,
                policy_version=policy.version_id,
                commit_status="quarantined",
                accepted=False,
                parity_delta=parity_delta,
                shorted_cells=shorted,
                shorted_ratio=shorted_ratio,
                decision_reason="excessive_short_circuit_rate",
            )

        return BatchArbitrationResult(
            batch_id=batch_id,
            policy_version=policy.version_id,
            commit_status="committed",
            accepted=True,
            parity_delta=parity_delta,
            shorted_cells=shorted,
            shorted_ratio=shorted_ratio,
            decision_reason="parity_and_safety_verified",
        )

    def filter_healthy_records_count(
        self,
        shards: Sequence[NormalizedShard],
        shorted_flags: Sequence[ShortCellFlag],
    ) -> int:
        """Count unmasked samples that are not flagged as shorted."""
        bad_ids = {flag.sample_id for flag in shorted_flags}
        return sum(
            1
            for shard in shards
            for s in shard.samples
            if s.valid_mask == 1.0 and s.sample_id not in bad_ids
        )
