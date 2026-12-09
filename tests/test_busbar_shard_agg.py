"""Unit tests for busbar_shard_agg two-pass centered variance and shard merge invariants."""

from __future__ import annotations

import random
import unittest

from cathode_eff_batch.busbar_shard_agg import (
    BusbarShardAggService,
    ShardPolicyMismatchError,
    compute_two_pass_moment,
    merge_two_moments,
)
from cathode_eff_batch.electrolyte_norm import ElectrolyteNormService
from cathode_eff_batch.refinery_ckpt_db import RefineryCheckpointDB
from cathode_eff_batch.tankhouse_ingest import CellTelemetry, TankhouseIngestService


def _make_cell(idx: int, bank: str = "BANK-A", amp: float | None = None, is_padding: bool = False) -> CellTelemetry:
    return CellTelemetry(
        sample_id=f"C-{idx:04d}",
        cell_id=f"CELL-{idx:03d}",
        busbar_bank=bank,
        shift_id="SHIFT-1",
        shift_seq=1,
        is_padding=is_padding,
        cathode_amp=(320000.0 + (idx % 7) * 0.005) if amp is None else amp,
        cell_voltage_mv=280.0 + (idx % 5) * 1.2,
        acid_gpl=185.0 + (idx % 3) * 0.8,
        cu_gpl=45.0 + (idx % 4) * 0.4,
        electrolyte_temp_c=63.5 + (idx % 2) * 0.3,
        target_eff_pct=96.5,
    )


class TestBusbarShardAgg(unittest.TestCase):
    def setUp(self) -> None:
        self.db = RefineryCheckpointDB(":memory:")
        self.policy = self.db.get_active_policy()
        self.ingest = TankhouseIngestService()
        self.norm = ElectrolyteNormService()
        self.agg = BusbarShardAggService()

    def tearDown(self) -> None:
        self.db.close()

    def test_large_dc_offset_centered_variance_avoids_cancellation(self) -> None:
        vals = [1_000_000.0 + i * 0.001 for i in range(10)]
        stat = compute_two_pass_moment(vals)
        expected_var = sum(((i - 4.5) * 0.001) ** 2 for i in range(10)) / 10.0
        self.assertAlmostEqual(stat.mean, 1_000_000.0045, places=10)
        self.assertAlmostEqual(stat.population_variance, expected_var, places=13)

    def test_merge_moments_associative_across_split_points(self) -> None:
        vals = [32000.0 + (i * 1.37) for i in range(25)]
        full = compute_two_pass_moment(vals)
        left = compute_two_pass_moment(vals[:7])
        mid = compute_two_pass_moment(vals[7:19])
        right = compute_two_pass_moment(vals[19:])
        merged = merge_two_moments(merge_two_moments(left, mid), right)
        self.assertEqual(merged.count, full.count)
        self.assertAlmostEqual(merged.mean, full.mean, places=11)
        self.assertAlmostEqual(merged.population_variance, full.population_variance, places=11)

    def test_padding_and_dead_sensors_excluded_from_moments(self) -> None:
        rows = [_make_cell(i) for i in range(6)]
        padded = rows + [_make_cell(100 + k, amp=999999.0, is_padding=True) for k in range(4)]
        m_clean = self.ingest.ingest_micro_batches("CLEAN", rows, "SHIFT-1", 1, batch_size=2)
        m_pad = self.ingest.ingest_micro_batches("PAD", padded, "SHIFT-1", 1, batch_size=3)
        s_clean = self.agg.reduce_shards(self.norm.normalize_manifest(m_clean, self.policy), self.policy)
        s_pad = self.agg.reduce_shards(self.norm.normalize_manifest(m_pad, self.policy), self.policy)
        self.assertEqual(s_clean.valid_count, s_pad.valid_count)
        self.assertAlmostEqual(s_clean.raw_amp_mean, s_pad.raw_amp_mean, places=12)
        self.assertAlmostEqual(s_clean.raw_amp_std, s_pad.raw_amp_std, places=12)

    def test_zero_variance_and_all_empty_shards_safe(self) -> None:
        uniform = [_make_cell(i, amp=32000.0) for i in range(5)]
        manifest = self.ingest.ingest_micro_batches("UNI", uniform, "SHIFT-1", 1, batch_size=2)
        n_shards = self.norm.normalize_manifest(manifest, self.policy)
        stats = self.agg.reduce_shards(n_shards, self.policy)
        self.assertAlmostEqual(stats.raw_amp_std, 0.0, places=12)
        z_rows = self.agg.standardize_active_samples(n_shards, stats)
        self.assertTrue(all(vec[0] == 0.0 for _, vec in z_rows))

        empty_stats = self.agg.merge_summaries([], expected_policy=self.policy)
        self.assertEqual(empty_stats.valid_count, 0)
        self.assertEqual(empty_stats.raw_amp_std, 0.0)

    def test_permutation_and_bank_shard_invariance(self) -> None:
        rows = [_make_cell(i, bank=("BANK-A" if i % 2 == 0 else "BANK-B")) for i in range(30)]
        shuffled = list(rows)
        random.Random(19).shuffle(shuffled)

        m_full = self.ingest.ingest_micro_batches("FULL", rows, "SHIFT-1", 1, batch_size=30)
        m_perm = self.ingest.ingest_micro_batches("PERM", shuffled, "SHIFT-1", 1, batch_size=7)
        m_bank = self.ingest.ingest_by_busbar_bank("BANK", shuffled, "SHIFT-1", 1)

        s_full = self.agg.reduce_shards(self.norm.normalize_manifest(m_full, self.policy), self.policy)
        s_perm = self.agg.reduce_shards(self.norm.normalize_manifest(m_perm, self.policy), self.policy)
        s_bank = self.agg.reduce_shards(self.norm.normalize_manifest(m_bank, self.policy), self.policy)

        self.assertAlmostEqual(s_full.raw_amp_mean, s_perm.raw_amp_mean, places=12)
        self.assertAlmostEqual(s_full.raw_amp_std, s_bank.raw_amp_std, places=12)
        for a, b in zip(s_full.feature_variances, s_bank.feature_variances):
            self.assertAlmostEqual(a, b, places=12)

    def test_cross_policy_shard_merge_rejected(self) -> None:
        rows = [_make_cell(i) for i in range(4)]
        m1 = self.ingest.ingest_micro_batches("P1", rows[:2], "SHIFT-1", 1, batch_size=2)
        s1 = self.agg.summarize_shard(self.norm.normalize_manifest(m1, self.policy)[0])

        pol2 = self.db.publish_policy("pol-v2")
        m2 = self.ingest.ingest_micro_batches("P2", rows[2:], "SHIFT-1", 1, batch_size=2)
        s2 = self.agg.summarize_shard(self.norm.normalize_manifest(m2, pol2)[0])
        with self.assertRaises(ShardPolicyMismatchError):
            self.agg.merge_summaries([s1, s2])


if __name__ == "__main__":
    unittest.main()
