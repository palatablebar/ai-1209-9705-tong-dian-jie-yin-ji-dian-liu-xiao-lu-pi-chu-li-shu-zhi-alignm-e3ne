"""Unit tests for shortcell_quarantine anomaly isolation and parity arbitration."""

from __future__ import annotations

import unittest

from cathode_eff_batch.amp_weight_stepper import AmpWeightStepperService
from cathode_eff_batch.busbar_shard_agg import BusbarShardAggService, MergedBankStats
from cathode_eff_batch.electrolyte_norm import ElectrolyteNormService
from cathode_eff_batch.refinery_ckpt_db import RefineryCheckpointDB
from cathode_eff_batch.shortcell_quarantine import (
    ShortCellQuarantineService,
    compute_stats_parity_delta,
)
from cathode_eff_batch.tankhouse_ingest import CellTelemetry, TankhouseIngestService


def _cell(idx: int, amp: float = 32000.0, volt: float = 280.0, is_padding: bool = False) -> CellTelemetry:
    return CellTelemetry(
        sample_id=f"SC-{idx:03d}",
        cell_id=f"CELL-{idx:03d}",
        busbar_bank="BANK-A",
        shift_id="SHIFT-1",
        shift_seq=1,
        is_padding=is_padding,
        cathode_amp=amp,
        cell_voltage_mv=volt,
        acid_gpl=185.0,
        cu_gpl=45.0,
        electrolyte_temp_c=63.5,
        target_eff_pct=96.5,
    )


class TestShortCellQuarantine(unittest.TestCase):
    def setUp(self) -> None:
        self.db = RefineryCheckpointDB(":memory:")
        self.policy = self.db.get_active_policy()
        self.ckpt = self.db.load_checkpoint(self.policy.version_id)
        self.ingest = TankhouseIngestService()
        self.norm = ElectrolyteNormService()
        self.agg = BusbarShardAggService()
        self.stepper = AmpWeightStepperService()
        self.quarantine = ShortCellQuarantineService()

    def tearDown(self) -> None:
        self.db.close()

    def _run_pipeline(self, batch_id: str, rows: list[CellTelemetry]):
        m = self.ingest.ingest_micro_batches(batch_id, rows, "SHIFT-1", 1, batch_size=3)
        shards = self.norm.normalize_manifest(m, self.policy)
        stats = self.agg.reduce_shards(shards, self.policy)
        step = self.stepper.run_shards(shards, self.policy, self.ckpt)
        return shards, stats, step

    def test_detects_short_circuit_cell_with_low_voltage_and_high_amp(self) -> None:
        rows = [_cell(i) for i in range(10)]
        rows[2] = _cell(2, amp=46000.0, volt=85.0)
        shards, stats, _ = self._run_pipeline("Q-SHORT", rows)
        flagged = self.quarantine.detect_shorted_cells("Q-SHORT", shards, stats, self.policy)
        self.assertEqual(len(flagged), 1)
        self.assertEqual(flagged[0].cell_id, "CELL-002")
        self.assertEqual(self.quarantine.filter_healthy_records_count(shards, flagged), 9)

    def test_padding_with_extreme_values_never_flagged_as_shorted(self) -> None:
        rows = [_cell(i) for i in range(5)] + [_cell(99, amp=80000.0, volt=10.0, is_padding=True)]
        shards, stats, _ = self._run_pipeline("Q-PAD", rows)
        flagged = self.quarantine.detect_shorted_cells("Q-PAD", shards, stats, self.policy)
        self.assertEqual(flagged, ())

    def test_parity_tolerance_exceeded_quarantines_batch(self) -> None:
        rows = [_cell(i, amp=32000.0 + i * 5.0) for i in range(6)]
        shards, stats, step = self._run_pipeline("Q-PAR", rows)
        drifted_stats = MergedBankStats(
            policy_version=stats.policy_version,
            shard_count=stats.shard_count,
            valid_count=stats.valid_count,
            feature_means=stats.feature_means,
            feature_variances=stats.feature_variances,
            feature_stds=stats.feature_stds,
            raw_amp_mean=stats.raw_amp_mean + 0.5,
            raw_amp_std=stats.raw_amp_std,
            raw_voltage_mean=stats.raw_voltage_mean,
            raw_voltage_std=stats.raw_voltage_std,
        )
        res = self.quarantine.arbitrate_batch(
            batch_id="Q-PAR", shards=shards, sharded_stats=drifted_stats, reference_stats=stats,
            sharded_step=step, reference_step=step, policy=self.policy, active_policy_version=self.policy.version_id,
        )
        self.assertFalse(res.accepted)
        self.assertEqual(res.commit_status, "quarantined")
        self.assertEqual(res.decision_reason, "parity_tolerance_exceeded")

    def test_excessive_shorted_ratio_quarantines_entire_batch(self) -> None:
        rows = [_cell(i, amp=47000.0, volt=70.0) for i in range(4)] + [_cell(10)]
        shards, stats, step = self._run_pipeline("Q-EX", rows)
        res = self.quarantine.arbitrate_batch(
            batch_id="Q-EX", shards=shards, sharded_stats=stats, reference_stats=stats,
            sharded_step=step, reference_step=step, policy=self.policy, active_policy_version=self.policy.version_id,
        )
        self.assertFalse(res.accepted)
        self.assertEqual(res.decision_reason, "excessive_short_circuit_rate")

    def test_stale_policy_rejected_in_arbitration(self) -> None:
        rows = [_cell(i) for i in range(4)]
        shards, stats, step = self._run_pipeline("Q-STALE", rows)
        self.db.publish_policy("pol-v2")
        stale_v1 = self.db.get_policy("pol-v1")
        res = self.quarantine.arbitrate_batch(
            batch_id="Q-STALE", shards=shards, sharded_stats=stats, reference_stats=stats,
            sharded_step=step, reference_step=step, policy=stale_v1, active_policy_version="pol-v2",
        )
        self.assertFalse(res.accepted)
        self.assertEqual(res.decision_reason, "stale_policy_rejected")

    def test_compute_stats_parity_delta_detects_count_mismatch(self) -> None:
        rows = [_cell(i) for i in range(4)]
        _, s1, _ = self._run_pipeline("Q-D1", rows)
        _, s2, _ = self._run_pipeline("Q-D2", rows[:3])
        self.assertEqual(compute_stats_parity_delta(s1, s2), float("inf"))


if __name__ == "__main__":
    unittest.main()
