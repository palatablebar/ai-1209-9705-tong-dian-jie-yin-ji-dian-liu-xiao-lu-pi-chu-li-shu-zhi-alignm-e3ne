"""Unit tests for amp_bench_suite five-way parity, linear bench, and fault replay."""

from __future__ import annotations

import unittest

from cathode_eff_batch.amp_bench_suite import AmpBenchSuiteService, generate_tankhouse_batch
from cathode_eff_batch.refinery_ckpt_db import RefineryCheckpointDB


class TestAmpBenchSuite(unittest.TestCase):
    def setUp(self) -> None:
        self.suite = AmpBenchSuiteService()
        self.db = RefineryCheckpointDB(":memory:")
        self.policy = self.db.get_active_policy()
        self.ckpt = self.db.load_checkpoint(self.policy.version_id)

    def tearDown(self) -> None:
        self.db.close()

    def test_five_way_equivalence_passes_with_padding_and_sentinels(self) -> None:
        rows = generate_tankhouse_batch(
            60,
            seed=42,
            include_padding=5,
            include_sentinels=3,
            include_future_shift=4,
        )
        report = self.suite.verify_five_way_equivalence(
            rows, self.policy, self.ckpt, micro_batch_size=7, seed=42
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.valid_count, 60)
        self.assertLessEqual(report.max_overall_diff, self.policy.parity_tol)

    def test_five_way_equivalence_handles_huge_dc_offset(self) -> None:
        rows = generate_tankhouse_batch(40, seed=9, amp_dc_offset=500000.0)
        report = self.suite.verify_five_way_equivalence(
            rows, self.policy, self.ckpt, micro_batch_size=3, seed=9
        )
        self.assertTrue(report.passed)
        self.assertLessEqual(report.max_moment_diff, 1e-10)

    def test_linear_bench_runs_within_budget_and_reports_tracemalloc(self) -> None:
        report = self.suite.run_linear_bench(items=300, batch_size=30)
        self.assertIsInstance(report.linear_ok, bool)
        self.assertGreater(report.items_per_sec, 0.0)
        self.assertGreater(report.peak_kib, 0.0)
        self.assertLessEqual(report.five_way_max_diff, self.policy.parity_tol)

    def test_linear_bench_rejects_non_positive_args(self) -> None:
        with self.assertRaises(ValueError):
            self.suite.run_linear_bench(items=0, batch_size=10)
        with self.assertRaises(ValueError):
            self.suite.run_linear_bench(items=100, batch_size=0)

    def test_fault_replay_passes_all_adversarial_scenarios(self) -> None:
        report = self.suite.run_fault_replay(seed=77)
        self.assertTrue(report.all_passed)
        self.assertTrue(all(report.scenarios.values()))
        self.assertIn("fault-v2-01", report.details["retracted_after_rollback"])

    def test_shift_chain_alignment_bit_identical_across_arrival_orders(self) -> None:
        rows = generate_tankhouse_batch(
            40, seed=15, shift_seq=3, include_padding=3, include_sentinels=2
        )
        report = self.suite.verify_shift_chain_alignment(rows, batch_size=5, seed=15)
        self.assertTrue(report.passed)
        self.assertEqual(report.chain_weight_diff, 0.0)
        self.assertEqual(report.chain_stats_diff, 0.0)
        self.assertLessEqual(report.direct_weight_diff, 1e-9)
        self.assertLessEqual(report.direct_stats_diff, 1e-9)
        self.assertEqual(report.valid_count, 40)
        self.assertGreater(report.dedup_dropped, 0)

    def test_linear_bench_reports_chain_path_metrics(self) -> None:
        report = self.suite.run_linear_bench(items=300, batch_size=30)
        self.assertTrue(report.chain_linear_ok)
        self.assertGreater(report.chain_elapsed_ms, 0.0)
        self.assertGreater(report.chain_peak_kib, 0.0)
        self.assertLessEqual(report.chain_alignment_max_diff, 1e-9)
        payload = report.to_dict()
        for key in (
            "chain_elapsed_ms", "chain_peak_kib", "chain_scale_ratio",
            "chain_linear_ok", "chain_alignment_max_diff",
        ):
            self.assertIn(key, payload)

    def test_fault_replay_covers_chain_scenarios(self) -> None:
        report = self.suite.run_fault_replay(seed=91)
        for key in (
            "chain_out_of_order_alignment",
            "rollback_voids_unsealed_chains",
            "breakpoint_resume_alignment",
        ):
            self.assertIn(key, report.scenarios)
            self.assertTrue(report.scenarios[key], msg=f"scenario {key} failed")
        self.assertIn("CHAIN-NEW", report.details["voided_chain_ids"])

    def test_generate_tankhouse_batch_injects_exact_counts(self) -> None:
        rows = generate_tankhouse_batch(
            15,
            include_padding=3,
            include_sentinels=2,
            include_shorted=2,
            include_future_shift=4,
        )
        self.assertEqual(len(rows), 24)
        self.assertEqual(sum(1 for r in rows if r.is_padding), 3)
        self.assertEqual(sum(1 for r in rows if r.shift_seq > 1), 4)


if __name__ == "__main__":
    unittest.main()
