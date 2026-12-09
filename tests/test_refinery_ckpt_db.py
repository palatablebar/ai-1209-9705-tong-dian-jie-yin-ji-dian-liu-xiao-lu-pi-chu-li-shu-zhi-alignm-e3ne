"""Unit tests for refinery_ckpt_db WAL ledger, idempotency, optimistic locking, and rollback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from cathode_eff_batch.refinery_ckpt_db import (
    DEFAULT_WEIGHTS,
    IdempotencyConflictError,
    OptimisticLockError,
    PolicyNotFoundError,
    RefineryCheckpointDB,
    StalePolicyError,
)


class TestRefineryCheckpointDB(unittest.TestCase):
    def setUp(self) -> None:
        self.db = RefineryCheckpointDB(":memory:")

    def tearDown(self) -> None:
        self.db.close()

    def _commit(self, batch_id: str, policy_version: str = "pol-v1", digest: str = "d1", step: int = 1, expected_rev: int | None = None):
        return self.db.commit_batch_checkpoint(
            batch_id=batch_id, shift_id="S-1", shift_seq=1, policy_version=policy_version,
            payload_digest=digest, valid_count=10, quarantined_cells=0, parity_delta=0.0,
            commit_status="committed", weights=(0.5, -0.4, 0.2, 0.1, 0.1), bias=96.6,
            step_count=step, accum_digest=f"acc-{batch_id}", expected_lock_rev=expected_rev,
        )

    def test_genesis_policy_and_checkpoint_loaded(self) -> None:
        policy = self.db.get_active_policy()
        ckpt = self.db.load_checkpoint(policy.version_id)
        self.assertEqual(policy.version_id, "pol-v1")
        self.assertEqual(ckpt.weights, DEFAULT_WEIGHTS)
        self.assertEqual(ckpt.step_count, 0)

    def test_idempotent_commit_and_payload_mismatch_conflict(self) -> None:
        rev = self.db.get_ledger_state().lock_rev
        first = self._commit("B-IDEM", digest="digest-a", expected_rev=rev)
        replay = self._commit("B-IDEM", digest="digest-a")
        self.assertFalse(first.idempotent_replay)
        self.assertTrue(replay.idempotent_replay)
        with self.assertRaises(IdempotencyConflictError):
            self._commit("B-IDEM", digest="digest-different")

    def test_optimistic_lock_rejects_stale_revision(self) -> None:
        with self.assertRaises(OptimisticLockError):
            self._commit("B-LOCK", expected_rev=999)

    def test_publish_and_rollback_freezes_stale_batches_and_restores_ckpt(self) -> None:
        self._commit("B-V1", digest="d-v1", step=1)
        self.db.publish_policy("pol-v2", amp_baseline=32100.0)
        self._commit("B-V2", policy_version="pol-v2", digest="d-v2", step=2)
        rb = self.db.rollback_policy("pol-v1", reason="drift_observed")
        self.assertEqual(rb.rolled_back_versions, ("pol-v2",))
        self.assertEqual(rb.frozen_batch_ids, ("B-V2",))
        self.assertEqual(self.db.get_active_policy().version_id, "pol-v1")
        self.assertEqual(self.db.load_checkpoint().step_count, 1)
        with self.assertRaises(StalePolicyError):
            self._commit("B-V2-STALE", policy_version="pol-v2", digest="d-stale", step=2)

    def test_retract_late_batch_and_unknown_policy_error(self) -> None:
        self._commit("B-LATE", digest="d-late")
        self.db.retract_late_batch("B-LATE", reason="delayed_sensor_corruption")
        commits = {c.batch_id: c for c in self.db.list_commits()}
        self.assertEqual(commits["B-LATE"].commit_status, "retracted_stale")
        with self.assertRaises(PolicyNotFoundError):
            self.db.rollback_policy("pol-missing")

    def test_wal_file_mode_persistence_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "refinery.db")
            db1 = RefineryCheckpointDB(db_path)
            db1.publish_policy("pol-wal-v2", amp_baseline=32200.0)
            db1.close()
            db2 = RefineryCheckpointDB(db_path)
            try:
                self.assertEqual(db2.get_active_policy().version_id, "pol-wal-v2")
                self.assertEqual(db2.get_active_policy().amp_baseline, 32200.0)
            finally:
                db2.close()


if __name__ == "__main__":
    unittest.main()
