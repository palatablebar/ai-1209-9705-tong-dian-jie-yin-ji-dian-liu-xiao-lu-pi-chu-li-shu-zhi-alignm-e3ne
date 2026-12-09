"""Unit tests for shift_chain_linker segmented continuation and breakpoint resume."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from cathode_eff_batch.amp_bench_suite import generate_tankhouse_batch
from cathode_eff_batch.refinery_ckpt_db import (
    ChainConflictError,
    ChainNotFoundError,
    RefineryCheckpointDB,
    StalePolicyError,
)
from cathode_eff_batch.shift_chain_linker import ShiftChainLinkerService
from cathode_eff_batch.tankhouse_ingest import IngestError


def _bank_rows(bank: str, count: int, *, seed: int, shift_seq: int = 5) -> tuple:
    rows = [
        r
        for r in generate_tankhouse_batch(count * 4, seed=seed, shift_seq=shift_seq)
        if r.busbar_bank == bank
    ]
    return tuple(rows[:count])


class TestShiftChainLinker(unittest.TestCase):
    def setUp(self) -> None:
        self.db = RefineryCheckpointDB(":memory:")
        self.linker = ShiftChainLinkerService(self.db)

    def tearDown(self) -> None:
        self.db.close()

    def _open(self, chain_id: str = "CH-T", banks=("BANK-A", "BANK-B"), **kw):
        return self.linker.open_chain(
            chain_id=chain_id, shift_id="SHIFT-5", shift_seq=5,
            expected_banks=banks, batch_size=4, **kw,
        )

    def test_open_chain_validates_arguments_and_binds_active_policy(self) -> None:
        preview = self._open()
        self.assertEqual(preview.status, "open")
        self.assertEqual(preview.policy_version, "pol-v1")
        self.assertEqual(preview.decision, "pending")
        self.assertEqual(preview.coverage_ratio, 0.0)
        with self.assertRaises(ValueError):
            self.linker.open_chain(chain_id="CH-BAD", shift_id="S", shift_seq=1, expected_banks=())
        with self.assertRaises(ValueError):
            self.linker.open_chain(chain_id="", shift_id="S", shift_seq=1, expected_banks=("BANK-A",))
        with self.assertRaises(StalePolicyError):
            self._open(chain_id="CH-STALE", policy_version="pol-v9")

    def test_open_chain_idempotent_and_conflict_on_mismatch(self) -> None:
        first = self._open()
        again = self._open()
        self.assertEqual(first.expected_banks, again.expected_banks)
        with self.assertRaises(ChainConflictError):
            self.linker.open_chain(
                chain_id="CH-T", shift_id="SHIFT-OTHER", shift_seq=5,
                expected_banks=("BANK-A", "BANK-B"),
            )

    def test_unknown_chain_raises_not_found(self) -> None:
        with self.assertRaises(ChainNotFoundError):
            self.linker.preview_chain("CH-MISSING")
        with self.assertRaises(ChainNotFoundError):
            self.linker.append_segment(
                chain_id="CH-MISSING", segment_id="S1", segment_seq=0,
                busbar_bank="BANK-A", raw_samples=(),
            )

    def test_append_dedupes_retransmitted_samples(self) -> None:
        self._open()
        rows_a = _bank_rows("BANK-A", 6, seed=21)
        first = self.linker.append_segment(
            chain_id="CH-T", segment_id="SEG-A", segment_seq=0,
            busbar_bank="BANK-A", raw_samples=rows_a,
        )
        self.assertEqual(first.accepted_records, 6)
        self.assertEqual(first.dropped_duplicates, 0)
        # Same samples re-sent under a NEW segment id -> dropped as duplicates.
        second = self.linker.append_segment(
            chain_id="CH-T", segment_id="SEG-A-RETRY", segment_seq=1,
            busbar_bank="BANK-A", raw_samples=rows_a,
        )
        self.assertEqual(second.accepted_records, 0)
        self.assertEqual(second.dropped_duplicates, 6)
        preview = self.linker.preview_chain("CH-T")
        self.assertEqual(preview.dedup_dropped, 6)
        self.assertEqual(preview.stored_records, 6)
        self.assertEqual(preview.valid_count, 6)

    def test_segment_idempotent_replay_and_payload_conflict(self) -> None:
        self._open()
        rows_a = _bank_rows("BANK-A", 4, seed=22)
        self.linker.append_segment(
            chain_id="CH-T", segment_id="SEG-1", segment_seq=0,
            busbar_bank="BANK-A", raw_samples=rows_a,
        )
        replay = self.linker.append_segment(
            chain_id="CH-T", segment_id="SEG-1", segment_seq=0,
            busbar_bank="BANK-A", raw_samples=rows_a,
        )
        self.assertTrue(replay.idempotent_replay)
        self.assertEqual(replay.accepted_records, 0)
        with self.assertRaises(ChainConflictError):
            self.linker.append_segment(
                chain_id="CH-T", segment_id="SEG-1", segment_seq=0,
                busbar_bank="BANK-A", raw_samples=_bank_rows("BANK-A", 4, seed=99),
            )

    def test_seal_decision_tracks_expected_banks(self) -> None:
        self._open(banks=("BANK-A", "BANK-B", "BANK-C"))
        self.linker.append_segment(
            chain_id="CH-T", segment_id="S1", segment_seq=0,
            busbar_bank="BANK-A", raw_samples=_bank_rows("BANK-A", 3, seed=23),
        )
        preview = self.linker.preview_chain("CH-T")
        self.assertEqual(preview.decision, "pending")
        self.assertEqual(preview.missing_banks, ("BANK-B", "BANK-C"))
        self.assertAlmostEqual(preview.coverage_ratio, 1.0 / 3.0)
        self.linker.append_segment(
            chain_id="CH-T", segment_id="S2", segment_seq=1,
            busbar_bank="BANK-C", raw_samples=_bank_rows("BANK-C", 3, seed=24),
        )
        self.linker.append_segment(
            chain_id="CH-T", segment_id="S3", segment_seq=2,
            busbar_bank="BANK-B", raw_samples=_bank_rows("BANK-B", 3, seed=25),
        )
        ready = self.linker.preview_chain("CH-T")
        self.assertEqual(ready.decision, "ready_to_seal")
        self.assertEqual(ready.missing_banks, ())
        self.assertIsNotNone(ready.mean_loss)

    def test_preview_masks_padding_sentinel_and_future_shift(self) -> None:
        self._open(banks=("BANK-A",))
        rows = generate_tankhouse_batch(
            8, seed=26, shift_seq=5, include_padding=3, include_sentinels=2, include_future_shift=2
        )
        self.linker.append_segment(
            chain_id="CH-T", segment_id="S1", segment_seq=0,
            busbar_bank="BANK-A", raw_samples=rows,
        )
        preview = self.linker.preview_chain("CH-T")
        self.assertEqual(preview.valid_count, 8)
        self.assertEqual(preview.stored_records, 15)

    def test_collect_sealed_records_is_arrival_order_invariant(self) -> None:
        rows_a = _bank_rows("BANK-A", 5, seed=27)
        rows_b = _bank_rows("BANK-B", 5, seed=28)
        self._open()
        self.linker.append_segment(chain_id="CH-T", segment_id="S1", segment_seq=0,
                                   busbar_bank="BANK-A", raw_samples=rows_a)
        self.linker.append_segment(chain_id="CH-T", segment_id="S2", segment_seq=1,
                                   busbar_bank="BANK-B", raw_samples=rows_b)
        forward = self.linker.collect_sealed_records("CH-T")

        self._open(chain_id="CH-T2")
        self.linker.append_segment(chain_id="CH-T2", segment_id="S2", segment_seq=1,
                                   busbar_bank="BANK-B", raw_samples=rows_b)
        self.linker.append_segment(chain_id="CH-T2", segment_id="S1", segment_seq=0,
                                   busbar_bank="BANK-A", raw_samples=rows_a)
        backward = self.linker.collect_sealed_records("CH-T2")
        self.assertEqual([r.sample_id for r in forward], [r.sample_id for r in backward])

    def test_publish_policy_voids_open_chain(self) -> None:
        self._open()
        self.linker.append_segment(
            chain_id="CH-T", segment_id="S1", segment_seq=0,
            busbar_bank="BANK-A", raw_samples=_bank_rows("BANK-A", 3, seed=29),
        )
        self.db.publish_policy("pol-v2")
        preview = self.linker.preview_chain("CH-T")
        self.assertEqual(preview.status, "void")
        self.assertEqual(preview.decision, "void")
        with self.assertRaises(ChainConflictError):
            self.linker.append_segment(
                chain_id="CH-T", segment_id="S2", segment_seq=1,
                busbar_bank="BANK-B", raw_samples=_bank_rows("BANK-B", 3, seed=30),
            )

    def test_rollback_voids_unsealed_chain_and_reports_ids(self) -> None:
        self._open()
        self.db.publish_policy("pol-v2")
        self._open(chain_id="CH-V2")
        self.linker.append_segment(
            chain_id="CH-V2", segment_id="S1", segment_seq=0,
            busbar_bank="BANK-A", raw_samples=_bank_rows("BANK-A", 3, seed=31),
        )
        result = self.db.rollback_policy("pol-v1", reason="unit_rollback")
        self.assertIn("CH-V2", result.voided_chain_ids)
        self.assertEqual(self.linker.preview_chain("CH-V2").status, "void")
        with self.assertRaises(ChainConflictError):
            self.linker.append_segment(
                chain_id="CH-V2", segment_id="S2", segment_seq=1,
                busbar_bank="BANK-B", raw_samples=_bank_rows("BANK-B", 3, seed=32),
            )

    def test_sealed_chain_rejects_further_segments(self) -> None:
        self._open(banks=("BANK-A",))
        self.linker.append_segment(
            chain_id="CH-T", segment_id="S1", segment_seq=0,
            busbar_bank="BANK-A", raw_samples=_bank_rows("BANK-A", 3, seed=33),
        )
        self.linker.mark_sealed("CH-T", sealed_batch_id="CH-T")
        with self.assertRaises(ChainConflictError):
            self.linker.append_segment(
                chain_id="CH-T", segment_id="S2", segment_seq=1,
                busbar_bank="BANK-A", raw_samples=_bank_rows("BANK-A", 3, seed=34),
            )
        with self.assertRaises(ChainConflictError):
            self.linker.mark_sealed("CH-T", sealed_batch_id="CH-T")

    def test_breakpoint_resume_recovers_open_chain_from_file_db(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "resume.db")
            rows_a = _bank_rows("BANK-A", 4, seed=35)
            rows_b = _bank_rows("BANK-B", 4, seed=36)

            db1 = RefineryCheckpointDB(db_path)
            linker1 = ShiftChainLinkerService(db1)
            linker1.open_chain(chain_id="CH-R", shift_id="SHIFT-5", shift_seq=5,
                               expected_banks=("BANK-A", "BANK-B"), batch_size=4)
            linker1.append_segment(chain_id="CH-R", segment_id="S1", segment_seq=0,
                                   busbar_bank="BANK-A", raw_samples=rows_a)
            db1.close()

            db2 = RefineryCheckpointDB(db_path)
            try:
                linker2 = ShiftChainLinkerService(db2)
                self.assertIn("CH-R", linker2.resume_open_chains())
                preview = linker2.preview_chain("CH-R")
                self.assertEqual(preview.stored_records, 4)
                self.assertEqual(preview.arrived_banks, ("BANK-A",))
                # Retransmitted segment after restart is still deduplicated.
                dup = linker2.append_segment(chain_id="CH-R", segment_id="S1-RETRY", segment_seq=2,
                                             busbar_bank="BANK-A", raw_samples=rows_a)
                self.assertEqual(dup.accepted_records, 0)
                linker2.append_segment(chain_id="CH-R", segment_id="S2", segment_seq=1,
                                       busbar_bank="BANK-B", raw_samples=rows_b)
                ready = linker2.preview_chain("CH-R")
                self.assertEqual(ready.decision, "ready_to_seal")
                self.assertEqual(ready.stored_records, 8)
                self.assertEqual(ready.dedup_dropped, 4)
            finally:
                db2.close()

    def test_append_rejects_malformed_arguments_and_records(self) -> None:
        self._open()
        with self.assertRaises(ValueError):
            self.linker.append_segment(chain_id="CH-T", segment_id="", segment_seq=0,
                                       busbar_bank="BANK-A", raw_samples=())
        with self.assertRaises(ValueError):
            self.linker.append_segment(chain_id="CH-T", segment_id="S1", segment_seq=-1,
                                       busbar_bank="BANK-A", raw_samples=())
        with self.assertRaises(IngestError):
            self.linker.append_segment(chain_id="CH-T", segment_id="S1", segment_seq=0,
                                       busbar_bank="BANK-A", raw_samples=[{"sample_id": "x"}])


if __name__ == "__main__":
    unittest.main()
