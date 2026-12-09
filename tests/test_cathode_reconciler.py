"""Unit tests for cathode_reconciler end-to-end orchestration, rollback, and audit."""

from __future__ import annotations

import unittest

from cathode_eff_batch.amp_bench_suite import generate_tankhouse_batch
from cathode_eff_batch.cathode_reconciler import CathodeReconcilerService
from cathode_eff_batch.refinery_ckpt_db import (
    ChainConflictError,
    ChainIncompleteError,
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

    def _bank_segments(self, rows) -> dict[str, list]:
        by_bank: dict[str, list] = {}
        for rec in rows:
            by_bank.setdefault(rec.busbar_bank, []).append(rec)
        return by_bank

    def test_shift_chain_auto_seal_aligns_with_full_shift_batch(self) -> None:
        rows = generate_tankhouse_batch(24, shift_id="SHIFT-7", shift_seq=7, seed=41)
        by_bank = self._bank_segments(rows)
        banks = tuple(sorted(by_bank))
        self.reconciler.open_shift_chain(
            chain_id="CHAIN-7", shift_id="SHIFT-7", shift_seq=7,
            expected_banks=banks, batch_size=5,
        )
        outcome = None
        for idx, bank in enumerate(reversed(banks)):  # out-of-order arrival
            outcome = self.reconciler.append_chain_segment(
                chain_id="CHAIN-7", segment_id=f"SEG-{bank}", segment_seq=idx,
                busbar_bank=bank, raw_samples=by_bank[bank],
            )
        self.assertIsNotNone(outcome)
        self.assertIsNotNone(outcome.commit_report)
        self.assertEqual(outcome.preview.status, "sealed")
        chain_report = outcome.commit_report

        db_direct = RefineryCheckpointDB(":memory:")
        try:
            direct = CathodeReconcilerService(db=db_direct).process_batch(
                batch_id="DIRECT-7", shift_id="SHIFT-7", shift_seq=7,
                raw_samples=rows, batch_size=5,
            )
        finally:
            db_direct.close()

        self.assertEqual(chain_report.valid_count, direct.valid_count)
        self.assertEqual(chain_report.commit_status, "committed")
        for wa, wb in zip(chain_report.weights, direct.weights):
            self.assertAlmostEqual(wa, wb, places=9)
        self.assertAlmostEqual(chain_report.bias, direct.bias, places=9)
        self.assertAlmostEqual(chain_report.raw_amp_mean, direct.raw_amp_mean, places=9)

    def test_shift_chain_segmented_vs_single_segment_bit_identical(self) -> None:
        rows = generate_tankhouse_batch(20, shift_id="SHIFT-8", shift_seq=8, seed=42)
        by_bank = self._bank_segments(rows)

        self.reconciler.open_shift_chain(
            chain_id="CHAIN-SEG", shift_id="SHIFT-8", shift_seq=8,
            expected_banks=tuple(sorted(by_bank)), batch_size=4,
        )
        for idx, bank in enumerate(sorted(by_bank)):
            self.reconciler.append_chain_segment(
                chain_id="CHAIN-SEG", segment_id=f"S-{bank}", segment_seq=idx,
                busbar_bank=bank, raw_samples=by_bank[bank], auto_seal=False,
            )
        seg_report = self.reconciler.seal_shift_chain("CHAIN-SEG")

        db_single = RefineryCheckpointDB(":memory:")
        try:
            rec_single = CathodeReconcilerService(db=db_single)
            rec_single.open_shift_chain(
                chain_id="CHAIN-ONE", shift_id="SHIFT-8", shift_seq=8,
                expected_banks=("ALL",), batch_size=4,
            )
            rec_single.append_chain_segment(
                chain_id="CHAIN-ONE", segment_id="S-ALL", segment_seq=0,
                busbar_bank="ALL", raw_samples=rows, auto_seal=False,
            )
            one_report = rec_single.seal_shift_chain("CHAIN-ONE")
        finally:
            db_single.close()

        self.assertEqual(seg_report.weights, one_report.weights)
        self.assertEqual(seg_report.bias, one_report.bias)
        self.assertEqual(seg_report.valid_count, one_report.valid_count)
        self.assertEqual(seg_report.payload_digest, one_report.payload_digest)

    def test_shift_chain_explicit_seal_requires_completeness(self) -> None:
        rows = generate_tankhouse_batch(12, shift_id="SHIFT-9", shift_seq=9, seed=43)
        by_bank = self._bank_segments(rows)
        banks = sorted(by_bank)
        self.reconciler.open_shift_chain(
            chain_id="CHAIN-9", shift_id="SHIFT-9", shift_seq=9,
            expected_banks=tuple(banks), batch_size=4,
        )
        self.reconciler.append_chain_segment(
            chain_id="CHAIN-9", segment_id="S0", segment_seq=0,
            busbar_bank=banks[0], raw_samples=by_bank[banks[0]], auto_seal=False,
        )
        with self.assertRaises(ChainIncompleteError):
            self.reconciler.seal_shift_chain("CHAIN-9")
        # No commit may land while the shift is incomplete.
        self.assertEqual(self.reconciler.get_state_summary().commit_counts, {})
        for idx, bank in enumerate(banks[1:], start=1):
            self.reconciler.append_chain_segment(
                chain_id="CHAIN-9", segment_id=f"S{idx}", segment_seq=idx,
                busbar_bank=bank, raw_samples=by_bank[bank], auto_seal=False,
            )
        report = self.reconciler.seal_shift_chain("CHAIN-9")
        self.assertEqual(report.commit_status, "committed")
        with self.assertRaises(ChainConflictError):
            self.reconciler.seal_shift_chain("CHAIN-9")

    def test_shift_chain_preview_is_early_warning_without_commit(self) -> None:
        rows = generate_tankhouse_batch(16, shift_id="SHIFT-10", shift_seq=10, seed=44)
        by_bank = self._bank_segments(rows)
        banks = sorted(by_bank)
        self.reconciler.open_shift_chain(
            chain_id="CHAIN-10", shift_id="SHIFT-10", shift_seq=10,
            expected_banks=tuple(banks), batch_size=4,
        )
        outcome = self.reconciler.append_chain_segment(
            chain_id="CHAIN-10", segment_id="S0", segment_seq=0,
            busbar_bank=banks[0], raw_samples=by_bank[banks[0]],
        )
        self.assertIsNone(outcome.commit_report)
        preview = outcome.preview
        self.assertEqual(preview.decision, "pending")
        self.assertGreater(preview.valid_count, 0)
        self.assertIsNotNone(preview.mean_loss)
        self.assertGreater(preview.coverage_ratio, 0.0)
        self.assertLess(preview.coverage_ratio, 1.0)
        # Early warning must not settle anything into the ledger.
        self.assertEqual(self.reconciler.get_state_summary().commit_counts, {})

    def test_shift_chain_rollback_voids_unsealed_and_audits(self) -> None:
        self.reconciler.open_shift_chain(
            chain_id="CHAIN-V1", shift_id="SHIFT-11", shift_seq=11,
            expected_banks=("BANK-A",), batch_size=4,
        )
        self.reconciler.append_chain_segment(
            chain_id="CHAIN-V1", segment_id="S0", segment_seq=0, busbar_bank="BANK-A",
            raw_samples=generate_tankhouse_batch(4, seed=45, shift_seq=11), auto_seal=False,
        )
        self.reconciler.publish_policy("pol-v2")
        # Publishing a new policy voids unsealed chains of the superseded policy.
        with self.assertRaises(ChainConflictError):
            self.reconciler.append_chain_segment(
                chain_id="CHAIN-V1", segment_id="S1", segment_seq=1, busbar_bank="BANK-A",
                raw_samples=generate_tankhouse_batch(4, seed=46, shift_seq=11), auto_seal=False,
            )
        self.reconciler.open_shift_chain(
            chain_id="CHAIN-V2", shift_id="SHIFT-12", shift_seq=12,
            expected_banks=("BANK-A",), batch_size=4,
        )
        rb = self.reconciler.rollback_policy("pol-v1", reason="chain_void_audit")
        self.assertIn("CHAIN-V2", rb.voided_chain_ids)
        audit = self.reconciler.get_audit_summary()
        self.assertIn("CHAIN-V1", audit.voided_chains)
        self.assertIn("CHAIN-V2", audit.voided_chains)
        summary = self.reconciler.get_state_summary()
        self.assertEqual(summary.chain_counts.get("void"), 2)

    def test_shift_chain_retransmission_does_not_double_count(self) -> None:
        rows = generate_tankhouse_batch(10, shift_id="SHIFT-13", shift_seq=13, seed=47)
        by_bank = self._bank_segments(rows)
        banks = sorted(by_bank)
        self.reconciler.open_shift_chain(
            chain_id="CHAIN-13", shift_id="SHIFT-13", shift_seq=13,
            expected_banks=tuple(banks), batch_size=4,
        )
        first_bank = banks[0]
        self.reconciler.append_chain_segment(
            chain_id="CHAIN-13", segment_id="S0", segment_seq=0,
            busbar_bank=first_bank, raw_samples=by_bank[first_bank], auto_seal=False,
        )
        # Retransmit the same samples under a different segment id.
        dup = self.reconciler.append_chain_segment(
            chain_id="CHAIN-13", segment_id="S0-RETRAN", segment_seq=1,
            busbar_bank=first_bank, raw_samples=by_bank[first_bank], auto_seal=False,
        )
        self.assertEqual(dup.append.dropped_duplicates, len(by_bank[first_bank]))
        outcome = None
        for idx, bank in enumerate(banks[1:], start=2):
            outcome = self.reconciler.append_chain_segment(
                chain_id="CHAIN-13", segment_id=f"S{idx}", segment_seq=idx,
                busbar_bank=bank, raw_samples=by_bank[bank],
            )
        self.assertIsNotNone(outcome.commit_report)
        self.assertEqual(outcome.commit_report.valid_count, 10)
        self.assertEqual(outcome.preview.dedup_dropped, len(by_bank[first_bank]))


if __name__ == "__main__":
    unittest.main()
