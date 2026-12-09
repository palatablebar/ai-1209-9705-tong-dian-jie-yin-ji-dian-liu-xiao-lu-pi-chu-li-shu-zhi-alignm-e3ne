"""Unit tests for amp_weight_stepper batch-invariant L2 gradient accumulation and clipping."""

from __future__ import annotations

import math
import random
import unittest

from cathode_eff_batch.amp_weight_stepper import AmpWeightStepperService, StaleAccumulatorError
from cathode_eff_batch.electrolyte_norm import ElectrolyteNormService
from cathode_eff_batch.refinery_ckpt_db import RefineryCheckpointDB
from cathode_eff_batch.tankhouse_ingest import CellTelemetry, TankhouseIngestService


def _labeled_cell(idx: int, is_padding: bool = False, eff: float | None = None) -> CellTelemetry:
    return CellTelemetry(
        sample_id=f"G-{idx:04d}",
        cell_id=f"CELL-{idx:03d}",
        busbar_bank="BANK-A" if idx % 2 == 0 else "BANK-B",
        shift_id="SHIFT-1",
        shift_seq=1,
        is_padding=is_padding,
        cathode_amp=32000.0 + (idx - 10) * 40.0,
        cell_voltage_mv=280.0 + (idx % 5) * 4.0,
        acid_gpl=185.0 + (idx % 4) * 2.5,
        cu_gpl=45.0 + (idx % 3) * 1.5,
        electrolyte_temp_c=63.5 + (idx % 2) * 1.0,
        target_eff_pct=(96.2 + 0.03 * idx) if eff is None else eff,
    )


class TestAmpWeightStepper(unittest.TestCase):
    def setUp(self) -> None:
        self.db = RefineryCheckpointDB(":memory:")
        self.policy = self.db.get_active_policy()
        self.ckpt = self.db.load_checkpoint(self.policy.version_id)
        self.ingest = TankhouseIngestService()
        self.norm = ElectrolyteNormService()
        self.stepper = AmpWeightStepperService()

    def tearDown(self) -> None:
        self.db.close()

    def test_single_micro_full_and_permuted_produce_identical_weights(self) -> None:
        rows = [_labeled_cell(i) for i in range(24)]
        shuffled = list(rows)
        random.Random(31).shuffle(shuffled)

        outcomes = []
        for tag, items, bsz in (("single", rows, 1), ("micro", rows, 5), ("full", rows, 24), ("perm", shuffled, 7)):
            m = self.ingest.ingest_micro_batches(tag, items, "SHIFT-1", 1, batch_size=bsz)
            shards = self.norm.normalize_manifest(m, self.policy)
            outcomes.append(self.stepper.run_shards(shards, self.policy, self.ckpt))

        ref = outcomes[2]
        for cand in outcomes:
            self.assertAlmostEqual(ref.new_bias, cand.new_bias, places=12)
            for wa, wb in zip(ref.new_weights, cand.new_weights):
                self.assertAlmostEqual(wa, wb, places=12)

    def test_padding_and_unlabeled_slots_contribute_zero_gradient(self) -> None:
        base = [_labeled_cell(i) for i in range(10)]
        padded = base + [_labeled_cell(200 + k, is_padding=True, eff=10.0) for k in range(6)]
        unlabeled = base + [_labeled_cell(300, eff=None)]
        unlabeled[-1] = CellTelemetry(**{**unlabeled[-1].to_dict(), "target_eff_pct": None})

        out_base = self.stepper.run_shards(
            self.norm.normalize_manifest(self.ingest.ingest_micro_batches("B0", base, "SHIFT-1", 1, 3), self.policy),
            self.policy,
            self.ckpt,
        )
        out_pad = self.stepper.run_shards(
            self.norm.normalize_manifest(self.ingest.ingest_micro_batches("BP", padded, "SHIFT-1", 1, 4), self.policy),
            self.policy,
            self.ckpt,
        )
        out_unlab = self.stepper.run_shards(
            self.norm.normalize_manifest(self.ingest.ingest_micro_batches("BU", unlabeled, "SHIFT-1", 1, 4), self.policy),
            self.policy,
            self.ckpt,
        )
        self.assertEqual(out_base.new_weights, out_pad.new_weights)
        self.assertEqual(out_base.new_weights, out_unlab.new_weights)

    def test_norm_clipping_caps_extreme_gradient_updates(self) -> None:
        tight = self.db.publish_policy("pol-tight", grad_clip_norm=0.5, learning_rate=0.1)
        ckpt = self.db.load_checkpoint(tight.version_id)
        extreme = [_labeled_cell(i, eff=20.0) for i in range(6)]
        shards = self.norm.normalize_manifest(
            self.ingest.ingest_micro_batches("CLIP", extreme, "SHIFT-1", 1, batch_size=3),
            tight,
        )
        outcome = self.stepper.run_shards(shards, tight, ckpt)
        self.assertGreater(outcome.raw_grad_norm, 0.5)
        self.assertAlmostEqual(outcome.clipped_grad_norm, 0.5, places=12)

    def test_lr_decay_scales_with_checkpoint_step_count(self) -> None:
        rows = [_labeled_cell(i) for i in range(8)]
        shards = self.norm.normalize_manifest(
            self.ingest.ingest_micro_batches("DECAY", rows, "SHIFT-1", 1, batch_size=4),
            self.policy,
        )
        out0 = self.stepper.run_shards(shards, self.policy, self.ckpt)
        self.db.commit_batch_checkpoint(
            batch_id="STEP-1", shift_id="SHIFT-1", shift_seq=1, policy_version="pol-v1",
            payload_digest="d1", valid_count=8, quarantined_cells=0, parity_delta=0.0,
            commit_status="committed", weights=out0.new_weights, bias=out0.new_bias,
            step_count=5, accum_digest=out0.accum_digest,
        )
        ckpt5 = self.db.load_checkpoint("pol-v1")
        out5 = self.stepper.run_shards(shards, self.policy, ckpt5)
        self.assertLess(out5.effective_lr, out0.effective_lr)
        self.assertEqual(out5.new_step_count, 6)

    def test_empty_or_all_padding_skips_step_without_error(self) -> None:
        pad_only = [_labeled_cell(i, is_padding=True) for i in range(4)]
        shards = self.norm.normalize_manifest(
            self.ingest.ingest_micro_batches("EMPTY-G", pad_only, "SHIFT-1", 1, batch_size=2),
            self.policy,
        )
        outcome = self.stepper.run_shards(shards, self.policy, self.ckpt)
        self.assertFalse(outcome.step_applied)
        self.assertEqual(outcome.new_weights, self.ckpt.weights)

    def test_stale_policy_accumulator_raises_error(self) -> None:
        acc = self.stepper.start_accumulator(self.policy, self.ckpt)
        pol2 = self.db.publish_policy("pol-v2")
        m2 = self.ingest.ingest_micro_batches("M2", [_labeled_cell(1)], "SHIFT-1", 1, batch_size=1)
        s2 = self.norm.normalize_manifest(m2, pol2)[0]
        with self.assertRaises(StaleAccumulatorError):
            self.stepper.accumulate_shard(acc, s2)


if __name__ == "__main__":
    unittest.main()
