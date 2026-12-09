"""Unit tests for electrolyte_norm feature scaling, sentinel filtering, and zero-masking."""

from __future__ import annotations

import unittest

from cathode_eff_batch.electrolyte_norm import (
    ElectrolyteNormService,
    NormalizationPolicyError,
    scale_features,
)
from cathode_eff_batch.refinery_ckpt_db import PolicyVersion, RefineryCheckpointDB
from cathode_eff_batch.tankhouse_ingest import CellTelemetry, TankhouseIngestService


def _make_record(
    sample_id: str,
    *,
    shift_seq: int = 1,
    is_padding: bool = False,
    amp: float = 32500.0,
    volt: float = 305.0,
    acid: float = 210.0,
    cu: float = 55.0,
    temp: float = 68.5,
) -> CellTelemetry:
    return CellTelemetry(
        sample_id=sample_id,
        cell_id=f"CELL-{sample_id}",
        busbar_bank="BANK-A",
        shift_id="SHIFT-1",
        shift_seq=shift_seq,
        is_padding=is_padding,
        cathode_amp=amp,
        cell_voltage_mv=volt,
        acid_gpl=acid,
        cu_gpl=cu,
        electrolyte_temp_c=temp,
        target_eff_pct=96.8,
    )


class TestElectrolyteNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.db = RefineryCheckpointDB(":memory:")
        self.policy = self.db.get_active_policy()
        self.ingest = TankhouseIngestService()
        self.norm = ElectrolyteNormService()

    def tearDown(self) -> None:
        self.db.close()

    def test_valid_record_centered_scaling_matches_policy(self) -> None:
        rec = _make_record("S-1")
        scaled = scale_features(rec, self.policy)
        self.assertAlmostEqual(scaled[0], 1.0, places=12)
        self.assertAlmostEqual(scaled[1], 1.0, places=12)
        self.assertAlmostEqual(scaled[2], 1.0, places=12)
        self.assertAlmostEqual(scaled[3], 1.0, places=12)
        self.assertAlmostEqual(scaled[4], 1.0, places=12)

    def test_padding_slot_receives_exact_zero_mask(self) -> None:
        pad = _make_record("PAD-1", is_padding=True, amp=99999.0, volt=999.0)
        norm = self.norm.normalize_record(pad, self.policy, max_shift_seq=1)
        self.assertEqual(norm.valid_mask, 0.0)
        self.assertEqual(norm.exclusion_reason, "padding")
        self.assertEqual(norm.features, (0.0, 0.0, 0.0, 0.0, 0.0))
        self.assertIsNone(norm.target_eff_pct)

    def test_dead_sensor_sentinel_and_nan_are_masked(self) -> None:
        sen = _make_record("SEN-1", amp=-9999.0)
        nan_rec = _make_record("NAN-1", volt=float("nan"))
        n1 = self.norm.normalize_record(sen, self.policy, max_shift_seq=1)
        n2 = self.norm.normalize_record(nan_rec, self.policy, max_shift_seq=1)
        self.assertEqual(n1.exclusion_reason, "dead_sensor")
        self.assertEqual(n2.exclusion_reason, "dead_sensor")
        self.assertEqual(n1.valid_mask, 0.0)
        self.assertEqual(n2.valid_mask, 0.0)

    def test_future_shift_window_sample_is_blocked(self) -> None:
        fut = _make_record("FUT-1", shift_seq=3, amp=50000.0)
        norm = self.norm.normalize_record(fut, self.policy, max_shift_seq=1)
        self.assertEqual(norm.valid_mask, 0.0)
        self.assertEqual(norm.exclusion_reason, "future_window")
        self.assertEqual(norm.features, (0.0, 0.0, 0.0, 0.0, 0.0))

    def test_normalize_shard_counts_breakdown_accurately(self) -> None:
        rows = [
            _make_record("V-1", shift_seq=1),
            _make_record("P-1", is_padding=True),
            _make_record("S-1", amp=-9500.0),
            _make_record("F-1", shift_seq=2),
        ]
        manifest = self.ingest.ingest_micro_batches("B-N", rows, "SHIFT-1", max_shift_seq=1, batch_size=10)
        shards = self.norm.normalize_manifest(manifest, self.policy)
        stats = shards[0].mask_stats
        self.assertEqual(stats.total_slots, 4)
        self.assertEqual(stats.valid_slots, 1)
        self.assertEqual(stats.padding_slots, 1)
        self.assertEqual(stats.sentinel_slots, 1)
        self.assertEqual(stats.future_window_slots, 1)

    def test_inactive_policy_or_zero_scale_rejected(self) -> None:
        self.db.publish_policy("pol-v2")
        stale_v1 = self.db.get_policy("pol-v1")
        manifest = self.ingest.ingest_micro_batches("B-S", [_make_record("V-2")], "SHIFT-1", max_shift_seq=1)
        with self.assertRaises(NormalizationPolicyError):
            self.norm.normalize_manifest(manifest, stale_v1)

        bad_pol = PolicyVersion(
            version_id="bad", seq_no=99, amp_baseline=0.0, amp_scale=0.0,
            voltage_baseline_mv=0.0, voltage_scale_mv=25.0, acid_ref_gpl=185.0,
            cu_ref_gpl=45.0, temp_ref_c=63.5, l2_lambda=0.01, learning_rate=0.05,
            lr_decay=0.0, grad_clip_norm=1.0, short_voltage_mv=100.0,
            short_amp_ratio=1.3, parity_tol=1e-9, status="active",
        )
        with self.assertRaises(NormalizationPolicyError):
            scale_features(_make_record("V-3"), bad_pol)


if __name__ == "__main__":
    unittest.main()
