"""Unit tests for cathode_reconciler end-to-end orchestration, rollback, and audit."""

from __future__ import annotations

import unittest

from cathode_eff_batch.amp_bench_suite import generate_tankhouse_batch
from cathode_eff_batch.cathode_reconciler import CathodeReconcilerService
from cathode_eff_batch.refinery_ckpt_db import (
    IdempotencyConflictError,
    OptimisticLockError,
    RefineryCheckpointDB,
    StalePolicyError,
)


class TestCathodeReconciler(unittest.TestCase):
    def setUp(self) -> None:
        self.db = RefineryCheckpointDB(":memory:")
        self.reconciler = CathodeReconcilerService(db=self.db)

    def tearDown(self) -> None:
        self.db.close()

    def test_end_to_end_reconciliation_commits_and_isolates_short_cells(self) -> None:
        rows = generate_tankhouse_batch(
            24, shift_id="SHIFT-1", shift_seq=1, seed=12,
            include_padding=4, include_sentinels=2, include_shorted=2, include_future_shift=2,
        )
        report = self.reconciler.process_batch(
            batch_id="REC-001", shift_id="SHIFT-1", shift_seq=1, raw_samples=rows, batch_size=5,
        )
        self.assertTrue(report.accepted)
        self.assertEqual(report.commit_status, "committed")
        self.assertEqual(report.valid_count, 24)
        self.assertEqual(report.padding_slots, 4)
        self.assertEqual(report.sentinel_slots, 2)
        self.assertEqual(report.future_window_slots, 2)
        self.assertEqual(report.quarantined_cells, 2)
        self.assertLessEqual(report.parity_delta, 1e-9)

    def test_cross_module_policy_version_propagation_and_rollback_freeze(self) -> None:
        r1 = self.reconciler.process_batch(
            batch_id="REC-V1", shift_id="SHIFT-1", shift_seq=1,
            raw_samples=generate_tankhouse_batch(12, seed=1, shift_seq=1),
        )
        self.reconciler.publish_policy("pol-v2", amp_baseline=32050.0, short_voltage_mv=115.0)
        r2 = self.reconciler.process_batch(
            batch_id="REC-V2", shift_id="SHIFT-2", shift_seq=2,
            raw_samples=generate_tankhouse_batch(12, seed=2, shift_seq=2, include_shorted=1),
        )
        self.assertEqual(r2.policy_version, "pol-v2")
        rb = self.reconciler.rollback_policy("pol-v1", reason="regression_detected")
        self.assertIn("REC-V2", rb.frozen_batch_ids)
        self.assertEqual(self.reconciler.get_state_summary().checkpoint["step_count"], r1.step_count)
        with self.assertRaises(StalePolicyError):
            self.reconciler.process_batch(
                batch_id="REC-V2-NEW", shift_id="SHIFT-2", shift_seq=2,
                raw_samples=generate_tankhouse_batch(8, seed=3, shift_seq=2), policy_version="pol-v2",
            )

    def test_optimistic_lock_enforcement(self) -> None:
        state = self.reconciler.get_state_summary()
        self.reconciler.process_batch(
            batch_id="REC-L1", shift_id="SHIFT-1", shift_seq=1,
            raw_samples=generate_tankhouse_batch(10, seed=5), expected_lock_rev=state.lock_rev,
        )
        with self.assertRaises(OptimisticLockError):
            self.reconciler.process_batch(
                batch_id="REC-L2", shift_id="SHIFT-1", shift_seq=1,
                raw_samples=generate_tankhouse_batch(10, seed=6), expected_lock_rev=state.lock_rev,
            )

    def test_idempotent_replay_and_conflict(self) -> None:
        rows = generate_tankhouse_batch(10, seed=8)
        first = self.reconciler.process_batch(batch_id="REC-IDEM", shift_id="SHIFT-1", shift_seq=1, raw_samples=rows)
        second = self.reconciler.process_batch(batch_id="REC-IDEM", shift_id="SHIFT-1", shift_seq=1, raw_samples=rows)
        self.assertFalse(first.idempotent_replay)
        self.assertTrue(second.idempotent_replay)
        with self.assertRaises(IdempotencyConflictError):
            self.reconciler.process_batch(
                batch_id="REC-IDEM", shift_id="SHIFT-1", shift_seq=1,
                raw_samples=generate_tankhouse_batch(10, seed=99),
            )

    def test_late_batch_retraction_updates_audit_summary(self) -> None:
        self.reconciler.process_batch(
            batch_id="REC-RETRACT", shift_id="SHIFT-1", shift_seq=1,
            raw_samples=generate_tankhouse_batch(10, seed=10, include_shorted=1),
        )
        self.reconciler.retract_batch("REC-RETRACT", reason="late_probe_fault")
        audit = self.reconciler.get_audit_summary()
        self.assertIn("REC-RETRACT", audit.retracted_batches)
        self.assertGreaterEqual(len(audit.quarantine_events), 2)

    def test_state_summary_commit_counters(self) -> None:
        self.reconciler.process_batch(
            batch_id="REC-C1", shift_id="SHIFT-1", shift_seq=1,
            raw_samples=generate_tankhouse_batch(10, seed=21),
        )
        summary = self.reconciler.get_state_summary()
        self.assertEqual(summary.commit_counts.get("committed"), 1)
        self.assertEqual(summary.active_policy["version_id"], "pol-v1")


if __name__ == "__main__":
    unittest.main()
