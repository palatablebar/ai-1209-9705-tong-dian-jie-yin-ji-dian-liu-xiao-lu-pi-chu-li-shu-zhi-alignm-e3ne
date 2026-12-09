"""Diagnostic verification suite for five-way parity, linear scaling, and fault replay."""

from __future__ import annotations

import math
from pathlib import Path
import random
import tempfile
import time
import tracemalloc
from typing import Sequence

from cathode_eff_batch.amp_weight_stepper import AmpWeightStepperService, StepOutcome
from cathode_eff_batch.busbar_shard_agg import BusbarShardAggService, MergedBankStats
from cathode_eff_batch.cathode_reconciler import CathodeReconcilerService
from cathode_eff_batch.electrolyte_norm import ElectrolyteNormService
from cathode_eff_batch.refinery_ckpt_db import (
    ChainConflictError,
    CheckpointSnapshot,
    IdempotencyConflictError,
    OptimisticLockError,
    PolicyVersion,
    RefineryCheckpointDB,
    StalePolicyError,
)
from cathode_eff_batch.shortcell_quarantine import compute_stats_parity_delta
from cathode_eff_batch.tankhouse_ingest import CellTelemetry, TankhouseIngestService

from .contracts import (
    BenchReport,
    ChainAlignmentReport,
    EquivalenceReport,
    FaultReplayReport,
    generate_tankhouse_batch,
)


class AmpBenchSuiteService:
    """Runs numerical equivalence audits, O(N) benchmarks, and fault-injection replays."""

    def __init__(self) -> None:
        self.ingest = TankhouseIngestService()
        self.norm = ElectrolyteNormService()
        self.agg = BusbarShardAggService()
        self.stepper = AmpWeightStepperService()

    def _run_micro_path(
        self,
        batch_id: str,
        records: Sequence[CellTelemetry],
        policy: PolicyVersion,
        checkpoint: CheckpointSnapshot,
        max_shift_seq: int,
        batch_size: int,
    ) -> tuple[MergedBankStats, StepOutcome]:
        manifest = self.ingest.ingest_micro_batches(
            batch_id=batch_id,
            raw_items=records,
            shift_id=records[0].shift_id if records else "EMPTY",
            max_shift_seq=max_shift_seq,
            batch_size=batch_size,
        )
        norm_shards = self.norm.normalize_manifest(manifest, policy)
        stats = self.agg.reduce_shards(norm_shards, expected_policy=policy)
        step = self.stepper.run_shards(norm_shards, policy, checkpoint)
        return stats, step

    def verify_five_way_equivalence(
        self,
        records: Sequence[CellTelemetry],
        policy: PolicyVersion,
        checkpoint: CheckpointSnapshot,
        *,
        max_shift_seq: int = 1,
        micro_batch_size: int = 7,
        seed: int = 42,
    ) -> EquivalenceReport:
        """Verify single-item, micro-batch, full-batch, permuted, and bank-sharded equivalence."""
        full_size = max(len(records), 1)
        shift_id = records[0].shift_id if records else "EMPTY"
        ref_stats, ref_step = self._run_micro_path("eq-full", records, policy, checkpoint, max_shift_seq, full_size)
        single_stats, single_step = self._run_micro_path("eq-single", records, policy, checkpoint, max_shift_seq, 1)
        micro_stats, micro_step = self._run_micro_path("eq-micro", records, policy, checkpoint, max_shift_seq, micro_batch_size)

        shuffled = list(records)
        random.Random(seed).shuffle(shuffled)
        perm_stats, perm_step = self._run_micro_path("eq-perm", shuffled, policy, checkpoint, max_shift_seq, 11)

        bank_manifest = self.ingest.ingest_by_busbar_bank("eq-bank", records, shift_id, max_shift_seq)
        bank_norm = self.norm.normalize_manifest(bank_manifest, policy)
        bank_stats = self.agg.reduce_shards(bank_norm, expected_policy=policy)
        bank_step = self.stepper.run_shards(bank_norm, policy, checkpoint)

        moment_diffs: list[float] = []
        weight_diffs: list[float] = []
        for cand_stats, cand_step in (
            (single_stats, single_step),
            (micro_stats, micro_step),
            (perm_stats, perm_step),
            (bank_stats, bank_step),
        ):
            moment_diffs.append(compute_stats_parity_delta(ref_stats, cand_stats))
            w_diff = max(
                [abs(a - b) for a, b in zip(ref_step.new_weights, cand_step.new_weights)]
                + [abs(ref_step.new_bias - cand_step.new_bias)]
            )
            weight_diffs.append(w_diff)

        max_m = max(moment_diffs) if moment_diffs else 0.0
        max_w = max(weight_diffs) if weight_diffs else 0.0
        max_all = max(max_m, max_w)
        return EquivalenceReport(
            item_count=len(records),
            valid_count=ref_stats.valid_count,
            micro_batch_size=micro_batch_size,
            max_moment_diff=max_m,
            max_weight_diff=max_w,
            max_overall_diff=max_all,
            tolerance=policy.parity_tol,
            passed=max_all <= policy.parity_tol,
        )

    def verify_shift_chain_alignment(
        self,
        records: Sequence[CellTelemetry],
        *,
        batch_size: int = 16,
        seed: int = 7,
        tolerance: float = 1e-9,
    ) -> ChainAlignmentReport:
        """Prove segmented chain continuation aligns with the full-shift single shot.

        Path A seals a chain fed with one out-of-order segment per busbar bank plus
        an idempotent replay and a retransmitted overlap. Path B seals a chain fed
        with a single segment carrying every record. Path C commits the whole shift
        directly through ``process_batch``. A and B must be bit-identical; C must
        agree within tolerance.
        """
        recs = tuple(records)
        banks = sorted({r.busbar_bank for r in recs if not r.is_padding}) or ["BANK-A"]
        shift_seq = max((r.shift_seq for r in recs), default=1)
        shift_id = recs[0].shift_id if recs else "SHIFT-CHAIN"

        by_bank: dict[str, list[CellTelemetry]] = {}
        for rec in recs:
            if not rec.is_padding:
                by_bank.setdefault(rec.busbar_bank, []).append(rec)
        padding_rows = [r for r in recs if r.is_padding]
        if padding_rows:
            by_bank.setdefault(banks[0], []).extend(padding_rows)

        order = list(sorted(by_bank))
        random.Random(seed).shuffle(order)

        db_a = RefineryCheckpointDB(":memory:")
        try:
            rec_a = CathodeReconcilerService(db=db_a)
            rec_a.open_shift_chain(
                chain_id="ALIGN-A", shift_id=shift_id, shift_seq=shift_seq,
                expected_banks=tuple(banks), batch_size=batch_size,
            )
            dedup_dropped = 0
            for idx, bank in enumerate(order):
                out = rec_a.append_chain_segment(
                    chain_id="ALIGN-A", segment_id=f"A-SEG-{bank}", segment_seq=idx,
                    busbar_bank=bank, raw_samples=by_bank[bank], auto_seal=False,
                )
                dedup_dropped += out.append.dropped_duplicates
            first_bank = order[0]
            replay = rec_a.append_chain_segment(
                chain_id="ALIGN-A", segment_id=f"A-SEG-{first_bank}", segment_seq=0,
                busbar_bank=first_bank, raw_samples=by_bank[first_bank], auto_seal=False,
            )
            retran = rec_a.append_chain_segment(
                chain_id="ALIGN-A", segment_id="A-RETRAN", segment_seq=len(order),
                busbar_bank=first_bank, raw_samples=by_bank[first_bank][:5], auto_seal=False,
            )
            dedup_dropped += retran.append.dropped_duplicates
            rep_a = rec_a.seal_shift_chain("ALIGN-A")
            if not replay.append.idempotent_replay:
                raise AssertionError("segment replay must be idempotent")
        finally:
            db_a.close()

        db_b = RefineryCheckpointDB(":memory:")
        try:
            rec_b = CathodeReconcilerService(db=db_b)
            rec_b.open_shift_chain(
                chain_id="ALIGN-B", shift_id=shift_id, shift_seq=shift_seq,
                expected_banks=("ALL",), batch_size=batch_size,
            )
            rec_b.append_chain_segment(
                chain_id="ALIGN-B", segment_id="B-ALL", segment_seq=0,
                busbar_bank="ALL", raw_samples=recs, auto_seal=False,
            )
            rep_b = rec_b.seal_shift_chain("ALIGN-B")
        finally:
            db_b.close()

        db_c = RefineryCheckpointDB(":memory:")
        try:
            rec_c = CathodeReconcilerService(db=db_c)
            rep_c = rec_c.process_batch(
                batch_id="ALIGN-C", shift_id=shift_id, shift_seq=shift_seq,
                raw_samples=recs, batch_size=batch_size,
            )
        finally:
            db_c.close()

        def _weight_diff(x, y) -> float:
            return max(
                [abs(a - b) for a, b in zip(x.weights, y.weights)] + [abs(x.bias - y.bias)]
            )

        def _stats_diff(x, y) -> float:
            return max(
                abs(x.raw_amp_mean - y.raw_amp_mean),
                abs(x.raw_amp_std - y.raw_amp_std),
                abs(x.raw_voltage_mean - y.raw_voltage_mean),
                abs(x.raw_voltage_std - y.raw_voltage_std),
                abs(x.valid_count - y.valid_count),
            )

        chain_weight = _weight_diff(rep_a, rep_b)
        chain_stats = _stats_diff(rep_a, rep_b)
        direct_weight = _weight_diff(rep_a, rep_c)
        direct_stats = _stats_diff(rep_a, rep_c)
        passed = (
            chain_weight == 0.0
            and chain_stats == 0.0
            and direct_weight <= tolerance
            and direct_stats <= tolerance
            and rep_a.valid_count == rep_c.valid_count
        )
        return ChainAlignmentReport(
            item_count=len(recs),
            segment_count=len(order),
            valid_count=rep_a.valid_count,
            dedup_dropped=dedup_dropped,
            chain_weight_diff=chain_weight,
            chain_stats_diff=chain_stats,
            direct_weight_diff=direct_weight,
            direct_stats_diff=direct_stats,
            tolerance=tolerance,
            passed=passed,
        )

    def run_linear_bench(self, items: int = 1500, batch_size: int = 50) -> BenchReport:
        """Benchmark linear throughput, P95 micro-batch latency, and tracemalloc peak memory."""
        if items <= 0 or batch_size <= 0:
            raise ValueError("items and batch_size must be positive")
        db = RefineryCheckpointDB(":memory:")
        try:
            policy = db.get_active_policy()
            ckpt = db.load_checkpoint(policy.version_id)
            half_items = max(100, items // 2)
            half_records = generate_tankhouse_batch(half_items, seed=11, include_padding=4, include_sentinels=2)
            full_records = generate_tankhouse_batch(items, seed=17, include_padding=6, include_sentinels=4)

            t_half0 = time.perf_counter()
            self._run_micro_path("bench-half", half_records, policy, ckpt, 1, batch_size)
            half_elapsed = max(time.perf_counter() - t_half0, 1e-6)

            t0 = time.perf_counter()
            manifest = self.ingest.ingest_micro_batches(
                batch_id="bench-full",
                raw_items=full_records,
                shift_id="SHIFT-20261209-A",
                max_shift_seq=1,
                batch_size=batch_size,
            )
            acc = self.stepper.start_accumulator(policy, ckpt)
            summaries = []
            shard_times_ms: list[float] = []
            for shard in manifest.shards:
                st0 = time.perf_counter()
                n_shard = self.norm.normalize_shard(shard, policy, 1)
                summaries.append(self.agg.summarize_shard(n_shard))
                acc = self.stepper.accumulate_shard(acc, n_shard)
                shard_times_ms.append((time.perf_counter() - st0) * 1000.0)
            self.agg.merge_summaries(summaries, expected_policy=policy)
            self.stepper.apply_step(acc, policy, ckpt)
            elapsed_s = max(time.perf_counter() - t0, 1e-6)

            tracemalloc.start()
            self._run_micro_path("bench-mem", full_records, policy, ckpt, 1, batch_size)
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            shard_times_ms.sort()
            p95_idx = min(len(shard_times_ms) - 1, int(math.floor(0.95 * len(shard_times_ms))))
            p95_ms = shard_times_ms[p95_idx] if shard_times_ms else 0.0
            eq = self.verify_five_way_equivalence(
                full_records[: min(len(full_records), 200)], policy, ckpt, micro_batch_size=13
            )
            scale_ratio = elapsed_s / half_elapsed

            t_chain_half0 = time.perf_counter()
            self._run_chain_path(half_records, "bench-chain-half", batch_size)
            chain_half_elapsed = max(time.perf_counter() - t_chain_half0, 1e-6)

            t_chain0 = time.perf_counter()
            self._run_chain_path(full_records, "bench-chain-full", batch_size)
            chain_elapsed_s = max(time.perf_counter() - t_chain0, 1e-6)

            tracemalloc.start()
            self._run_chain_path(full_records, "bench-chain-mem", batch_size)
            _, chain_peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            align = self.verify_shift_chain_alignment(
                full_records[: min(len(full_records), 200)], batch_size=max(4, batch_size // 4)
            )
            chain_scale_ratio = chain_elapsed_s / chain_half_elapsed
            return BenchReport(
                items=items,
                batch_size=batch_size,
                elapsed_ms=elapsed_s * 1000.0,
                items_per_sec=items / elapsed_s,
                p95_batch_ms=p95_ms,
                peak_kib=peak_bytes / 1024.0,
                scale_ratio=scale_ratio,
                linear_ok=scale_ratio < 4.5,
                five_way_max_diff=eq.max_overall_diff,
                chain_elapsed_ms=chain_elapsed_s * 1000.0,
                chain_peak_kib=chain_peak_bytes / 1024.0,
                chain_scale_ratio=chain_scale_ratio,
                chain_linear_ok=chain_scale_ratio < 4.5,
                chain_alignment_max_diff=max(
                    align.chain_weight_diff, align.chain_stats_diff,
                    align.direct_weight_diff, align.direct_stats_diff,
                ),
            )
        finally:
            db.close()

    @staticmethod
    def _run_chain_path(records: Sequence[CellTelemetry], chain_id: str, batch_size: int) -> None:
        """Drive one full shift through segmented chain continuation and auto-seal."""
        db = RefineryCheckpointDB(":memory:")
        try:
            reconciler = CathodeReconcilerService(db=db)
            banks = sorted({r.busbar_bank for r in records if not r.is_padding}) or ["BANK-A"]
            reconciler.open_shift_chain(
                chain_id=chain_id, shift_id="SHIFT-BENCH", shift_seq=1,
                expected_banks=tuple(banks), batch_size=batch_size,
            )
            by_bank: dict[str, list[CellTelemetry]] = {}
            for rec in records:
                by_bank.setdefault(rec.busbar_bank, []).append(rec)
            # Non-expected banks (e.g. PAD-BANK fillers) must arrive before the
            # final expected bank, otherwise the chain auto-seals mid-loop.
            ordered_banks = sorted(by_bank, key=lambda b: (b in set(banks), b))
            for idx, bank in enumerate(ordered_banks):
                reconciler.append_chain_segment(
                    chain_id=chain_id, segment_id=f"{chain_id}-seg-{idx:03d}",
                    segment_seq=idx, busbar_bank=bank, raw_samples=by_bank[bank],
                )
        finally:
            db.close()

    def run_fault_replay(self, seed: int = 42) -> FaultReplayReport:
        """Execute adversarial fault scenarios verifying numerical and state invariants."""
        scenarios: dict[str, bool] = {}
        details: dict[str, object] = {}

        db = RefineryCheckpointDB(":memory:")
        try:
            policy = db.get_active_policy()
            ckpt = db.load_checkpoint(policy.version_id)

            # 1. Large DC offset cancellation stress
            dc_rows = generate_tankhouse_batch(
                64, seed=seed, amp_dc_offset=320000.0, include_padding=5, include_sentinels=3
            )
            dc_eq = self.verify_five_way_equivalence(dc_rows, policy, ckpt, micro_batch_size=5, seed=seed)
            scenarios["dc_offset_cancellation"] = dc_eq.passed
            details["dc_offset_max_diff"] = dc_eq.max_overall_diff

            # 2. Zero-variance and all-padding batch safety
            pad_only = generate_tankhouse_batch(0, seed=seed, include_padding=8)
            pad_manifest = self.ingest.ingest_micro_batches("pad-only", pad_only, "S1", 1, batch_size=4)
            pad_norm = self.norm.normalize_manifest(pad_manifest, policy)
            pad_stats = self.agg.reduce_shards(pad_norm, expected_policy=policy)
            pad_step = self.stepper.run_shards(pad_norm, policy, ckpt)
            scenarios["zero_variance_all_padding"] = (
                pad_stats.valid_count == 0
                and pad_stats.raw_amp_std == 0.0
                and not pad_step.step_applied
            )

            # 3. Future-shift window isolation
            reconciler = CathodeReconcilerService(db=db)
            fut_rows = generate_tankhouse_batch(20, seed=seed, shift_seq=1, include_future_shift=6)
            fut_rep = reconciler.process_batch(
                batch_id="fault-future-01",
                shift_id="SHIFT-1",
                shift_seq=1,
                raw_samples=fut_rows,
                batch_size=6,
            )
            scenarios["future_shift_isolated"] = (
                fut_rep.valid_count == 20 and fut_rep.future_window_slots == 6 and fut_rep.accepted
            )

            # 4. Policy publish, batch commit, rollback, and stale freeze
            pol_v2 = reconciler.publish_policy("pol-v2", amp_baseline=32100.0, short_voltage_mv=115.0)
            v2_rows = generate_tankhouse_batch(16, seed=seed + 1, shift_seq=2, include_shorted=1)
            v2_rep = reconciler.process_batch(
                batch_id="fault-v2-01",
                shift_id="SHIFT-2",
                shift_seq=2,
                raw_samples=v2_rows,
                batch_size=4,
            )
            rb = reconciler.rollback_policy("pol-v1", reason="fault_replay_rollback")
            stale_blocked = False
            try:
                reconciler.process_batch(
                    batch_id="fault-v2-stale",
                    shift_id="SHIFT-2",
                    shift_seq=2,
                    raw_samples=v2_rows,
                    policy_version=pol_v2.version_id,
                )
            except StalePolicyError:
                stale_blocked = True
            scenarios["rollback_freezes_stale"] = (
                v2_rep.quarantined_cells == 1
                and "fault-v2-01" in rb.frozen_batch_ids
                and stale_blocked
            )

            # 5. Optimistic lock conflict guard
            lock_caught = False
            try:
                reconciler.process_batch(
                    batch_id="fault-lock-01",
                    shift_id="SHIFT-2",
                    shift_seq=2,
                    raw_samples=generate_tankhouse_batch(10, seed=seed + 2, shift_seq=2),
                    expected_lock_rev=max(0, rb.new_lock_rev - 1),
                )
            except OptimisticLockError:
                lock_caught = True
            scenarios["optimistic_lock_guarded"] = lock_caught

            # 6. Idempotent replay vs mismatched payload conflict
            idem_rows = generate_tankhouse_batch(12, seed=seed + 3, shift_seq=2)
            first_rep = reconciler.process_batch(
                batch_id="fault-idem-01", shift_id="SHIFT-2", shift_seq=2, raw_samples=idem_rows
            )
            replay_rep = reconciler.process_batch(
                batch_id="fault-idem-01", shift_id="SHIFT-2", shift_seq=2, raw_samples=idem_rows
            )
            conflict_caught = False
            try:
                reconciler.process_batch(
                    batch_id="fault-idem-01",
                    shift_id="SHIFT-2",
                    shift_seq=2,
                    raw_samples=generate_tankhouse_batch(12, seed=seed + 9, shift_seq=2),
                )
            except IdempotencyConflictError:
                conflict_caught = True
            scenarios["idempotent_replay_verified"] = (
                (not first_rep.idempotent_replay) and replay_rep.idempotent_replay and conflict_caught
            )

            # 7. Shift chain: out-of-order segmented continuation with retransmission
            chain_rows = generate_tankhouse_batch(
                48, seed=seed + 4, shift_seq=3, include_padding=4, include_sentinels=2
            )
            align = self.verify_shift_chain_alignment(chain_rows, batch_size=6, seed=seed)
            scenarios["chain_out_of_order_alignment"] = align.passed
            details["chain_alignment"] = align.to_dict()

            # 8. Policy publish and rollback void unsealed chains
            db_chain = RefineryCheckpointDB(":memory:")
            try:
                rec_chain = CathodeReconcilerService(db=db_chain)
                rec_chain.open_shift_chain(
                    chain_id="CHAIN-OLD", shift_id="SHIFT-7", shift_seq=7,
                    expected_banks=("BANK-A", "BANK-B"),
                )
                rec_chain.append_chain_segment(
                    chain_id="CHAIN-OLD", segment_id="S1", segment_seq=0,
                    busbar_bank="BANK-A",
                    raw_samples=generate_tankhouse_batch(6, seed=seed + 5, shift_seq=7),
                    auto_seal=False,
                )
                rec_chain.publish_policy("pol-v-chain2")
                superseded_blocked = False
                try:
                    rec_chain.append_chain_segment(
                        chain_id="CHAIN-OLD", segment_id="S2", segment_seq=1,
                        busbar_bank="BANK-B",
                        raw_samples=generate_tankhouse_batch(6, seed=seed + 6, shift_seq=7),
                        auto_seal=False,
                    )
                except ChainConflictError:
                    superseded_blocked = True
                rec_chain.open_shift_chain(
                    chain_id="CHAIN-NEW", shift_id="SHIFT-8", shift_seq=8,
                    expected_banks=("BANK-A",),
                )
                rb2 = rec_chain.rollback_policy("pol-v1", reason="chain_void_check")
                void_blocked = False
                try:
                    rec_chain.append_chain_segment(
                        chain_id="CHAIN-NEW", segment_id="S1", segment_seq=0,
                        busbar_bank="BANK-A",
                        raw_samples=generate_tankhouse_batch(4, seed=seed + 7, shift_seq=8),
                        auto_seal=False,
                    )
                except ChainConflictError:
                    void_blocked = True
                scenarios["rollback_voids_unsealed_chains"] = (
                    superseded_blocked
                    and "CHAIN-NEW" in rb2.voided_chain_ids
                    and void_blocked
                )
                details["voided_chain_ids"] = list(rb2.voided_chain_ids)
            finally:
                db_chain.close()

            # 9. Breakpoint resume across a service restart (file-backed ledger)
            resume_ok = False
            with tempfile.TemporaryDirectory() as tmpdir:
                db_path = str(Path(tmpdir) / "chain-resume.db")
                rows9 = generate_tankhouse_batch(16, seed=seed + 8, shift_seq=9)
                banks9 = sorted({r.busbar_bank for r in rows9})
                db_w = RefineryCheckpointDB(db_path)
                rec_w = CathodeReconcilerService(db=db_w)
                rec_w.open_shift_chain(
                    chain_id="CHAIN-RES", shift_id="SHIFT-9", shift_seq=9,
                    expected_banks=tuple(banks9), batch_size=5,
                )
                rec_w.append_chain_segment(
                    chain_id="CHAIN-RES", segment_id="SEG-0", segment_seq=0,
                    busbar_bank=banks9[0],
                    raw_samples=[r for r in rows9 if r.busbar_bank == banks9[0]],
                    auto_seal=False,
                )
                db_w.close()

                db_r = RefineryCheckpointDB(db_path)
                try:
                    rec_r = CathodeReconcilerService(db=db_r)
                    open_ids = rec_r.resume_open_chains()
                    outcome = None
                    for idx, bank in enumerate(banks9[1:], start=1):
                        outcome = rec_r.append_chain_segment(
                            chain_id="CHAIN-RES", segment_id=f"SEG-{idx}", segment_seq=idx,
                            busbar_bank=bank,
                            raw_samples=[r for r in rows9 if r.busbar_bank == bank],
                        )
                    db_ref = RefineryCheckpointDB(":memory:")
                    try:
                        rec_ref = CathodeReconcilerService(db=db_ref)
                        ref_rep = rec_ref.process_batch(
                            batch_id="REF-9", shift_id="SHIFT-9", shift_seq=9,
                            raw_samples=rows9, batch_size=5,
                        )
                    finally:
                        db_ref.close()
                    sealed = outcome is not None and outcome.commit_report is not None
                    weight_diff = (
                        max(
                            abs(a - b)
                            for a, b in zip(outcome.commit_report.weights, ref_rep.weights)
                        )
                        if sealed
                        else float("inf")
                    )
                    resume_ok = (
                        "CHAIN-RES" in open_ids
                        and sealed
                        and outcome.commit_report.valid_count == ref_rep.valid_count
                        and weight_diff <= 1e-9
                    )
                    details["resume_weight_diff"] = weight_diff
                finally:
                    db_r.close()
            scenarios["breakpoint_resume_alignment"] = resume_ok

            details["retracted_after_rollback"] = list(rb.frozen_batch_ids)
            return FaultReplayReport(
                seed=seed,
                scenarios=scenarios,
                details=details,
                all_passed=all(scenarios.values()),
            )
        finally:
            db.close()
