"""Cross-shift segmented continuation and breakpoint-resume link service.

Segments of one production shift arrive by busbar bank across multiple rounds,
possibly out of order and with retransmissions. The linker deduplicates samples
by ``sample_id``, persists every segment for breakpoint resume, maintains
incremental sufficient statistics for early-warning previews, and lets the
system arbitrate when the shift is complete enough to seal and commit.
"""

from __future__ import annotations

import json
import threading
from typing import Iterable, Mapping, Sequence

from cathode_eff_batch.amp_weight_stepper import AmpWeightStepperService, GradientAccumulator
from cathode_eff_batch.busbar_shard_agg import BusbarShardAggService, ShardMomentSummary
from cathode_eff_batch.electrolyte_norm import ElectrolyteNormService
from cathode_eff_batch.refinery_ckpt_db import (
    ChainConflictError,
    ChainSegmentRecord,
    RefineryCheckpointDB,
    ShiftChainRecord,
    StalePolicyError,
)
from cathode_eff_batch.tankhouse_ingest import (
    BatchShard,
    CellTelemetry,
    TankhouseIngestService,
    build_telemetry,
    compute_payload_digest,
)

from .contracts import (
    CHAIN_OPEN,
    CHAIN_SEALED,
    CHAIN_VOID,
    DECISION_PENDING,
    DECISION_READY,
    ChainPreview,
    SegmentAppendResult,
)


class _SegmentRuntime:
    """In-memory derived state for one persisted chain segment."""

    __slots__ = ("record", "records", "summary", "accumulator")

    def __init__(
        self,
        record: ChainSegmentRecord,
        records: tuple[CellTelemetry, ...],
        summary: ShardMomentSummary,
        accumulator: GradientAccumulator,
    ) -> None:
        self.record = record
        self.records = records
        self.summary = summary
        self.accumulator = accumulator


class _ChainRuntime:
    """Mutable in-memory projection of a persisted shift chain."""

    __slots__ = ("record", "segments", "seen_sample_ids", "dedup_dropped")

    def __init__(self, record: ShiftChainRecord) -> None:
        self.record = record
        self.segments: dict[str, _SegmentRuntime] = {}
        self.seen_sample_ids: set[str] = set()
        self.dedup_dropped = 0


class ShiftChainLinkerService:
    """Manages segmented shift chains: dedup, resume, preview, and seal arbitration."""

    def __init__(self, db: RefineryCheckpointDB) -> None:
        self.db = db
        self.ingest = TankhouseIngestService()
        self.norm = ElectrolyteNormService()
        self.agg = BusbarShardAggService()
        self.stepper = AmpWeightStepperService()
        self._lock = threading.RLock()
        self._runtimes: dict[str, _ChainRuntime] = {}

    def open_chain(
        self,
        *,
        chain_id: str,
        shift_id: str,
        shift_seq: int,
        expected_banks: Sequence[str],
        batch_size: int = 16,
        policy_version: str | None = None,
    ) -> ChainPreview:
        """Open (or idempotently reopen) a shift chain bound to the active policy."""
        if not isinstance(chain_id, str) or not chain_id.strip():
            raise ValueError("chain_id must be a non-empty string")
        if not isinstance(shift_id, str) or not shift_id.strip():
            raise ValueError("shift_id must be a non-empty string")
        if isinstance(shift_seq, bool) or not isinstance(shift_seq, int) or shift_seq < 0:
            raise ValueError("shift_seq must be a non-negative integer")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        banks = tuple(sorted({b.strip() for b in expected_banks if isinstance(b, str) and b.strip()}))
        if not banks:
            raise ValueError("expected_banks must contain at least one non-empty bank id")

        with self._lock:
            active = self.db.get_active_policy()
            if policy_version is not None and policy_version != active.version_id:
                raise StalePolicyError(
                    f"Chain policy '{policy_version}' does not match active policy '{active.version_id}'"
                )
            ckpt = self.db.load_checkpoint(active.version_id)
            lock_rev = self.db.get_ledger_state().lock_rev
            self.db.create_shift_chain(
                chain_id=chain_id.strip(),
                shift_id=shift_id.strip(),
                shift_seq=shift_seq,
                policy_version=active.version_id,
                expected_banks=banks,
                batch_size=batch_size,
                anchor_snapshot_id=ckpt.snapshot_id,
                anchor_step=ckpt.step_count,
                anchor_lock_rev=lock_rev,
                anchor_weights=ckpt.weights,
                anchor_bias=ckpt.bias,
            )
            return self.preview_chain(chain_id.strip())

    def append_segment(
        self,
        *,
        chain_id: str,
        segment_id: str,
        segment_seq: int,
        busbar_bank: str,
        raw_samples: Iterable[CellTelemetry | Mapping[str, object]],
    ) -> SegmentAppendResult:
        """Append one busbar-bank segment; deduplicates retransmitted samples."""
        if not isinstance(segment_id, str) or not segment_id.strip():
            raise ValueError("segment_id must be a non-empty string")
        if not isinstance(busbar_bank, str) or not busbar_bank.strip():
            raise ValueError("busbar_bank must be a non-empty string")
        if isinstance(segment_seq, bool) or not isinstance(segment_seq, int) or segment_seq < 0:
            raise ValueError("segment_seq must be a non-negative integer")

        with self._lock:
            runtime = self._runtime(chain_id)
            runtime.record = self.db.get_shift_chain(chain_id)
            if runtime.record.status != CHAIN_OPEN:
                raise ChainConflictError(
                    f"Cannot append to shift chain '{chain_id}' with status '{runtime.record.status}'"
                )

            records = self.ingest.parse_records(raw_samples)
            digest = compute_payload_digest(records)
            existing = runtime.segments.get(segment_id.strip())
            if existing is not None:
                if existing.record.payload_digest != digest:
                    raise ChainConflictError(
                        f"Segment '{segment_id}' of chain '{chain_id}' replayed with different payload"
                    )
                return SegmentAppendResult(
                    chain_id=chain_id,
                    segment_id=segment_id.strip(),
                    segment_seq=segment_seq,
                    busbar_bank=busbar_bank.strip(),
                    accepted_records=0,
                    dropped_duplicates=0,
                    idempotent_replay=True,
                )

            new_records = tuple(r for r in records if r.sample_id not in runtime.seen_sample_ids)
            dropped = len(records) - len(new_records)
            records_json = json.dumps(
                [r.to_dict() for r in new_records], sort_keys=True, separators=(",", ":")
            )
            created = self.db.insert_chain_segment(
                chain_id=chain_id,
                segment_id=segment_id.strip(),
                segment_seq=segment_seq,
                busbar_bank=busbar_bank.strip(),
                payload_digest=digest,
                records_json=records_json,
                record_count=len(new_records),
                dropped_count=dropped,
            )
            if not created:
                return SegmentAppendResult(
                    chain_id=chain_id,
                    segment_id=segment_id.strip(),
                    segment_seq=segment_seq,
                    busbar_bank=busbar_bank.strip(),
                    accepted_records=0,
                    dropped_duplicates=0,
                    idempotent_replay=True,
                )

            seg_record = [s for s in self.db.list_chain_segments(chain_id) if s.segment_id == segment_id.strip()][0]
            self._load_segment(runtime, seg_record, records=new_records)
            runtime.dedup_dropped += dropped
            runtime.record = self.db.get_shift_chain(chain_id)
            return SegmentAppendResult(
                chain_id=chain_id,
                segment_id=segment_id.strip(),
                segment_seq=segment_seq,
                busbar_bank=busbar_bank.strip(),
                accepted_records=len(new_records),
                dropped_duplicates=dropped,
                idempotent_replay=False,
            )

    def preview_chain(self, chain_id: str) -> ChainPreview:
        """Compute the early-warning preview and the system seal decision for a chain."""
        with self._lock:
            runtime = self._runtime(chain_id)
            runtime.record = self.db.get_shift_chain(chain_id)
            return self._build_preview(runtime)

    def seal_decision(self, chain_id: str) -> tuple[str, str]:
        """Return the system-arbitrated (decision, reason) pair for a chain."""
        preview = self.preview_chain(chain_id)
        return preview.decision, preview.decision_reason

    def collect_sealed_records(self, chain_id: str) -> tuple[CellTelemetry, ...]:
        """Return the deduplicated chain records in canonical (arrival-independent) order."""
        with self._lock:
            runtime = self._runtime(chain_id)
            all_records = [rec for seg in runtime.segments.values() for rec in seg.records]
            return tuple(sorted(all_records, key=lambda r: (r.is_padding, r.sample_id, r.cell_id)))

    def mark_sealed(self, chain_id: str, sealed_batch_id: str) -> None:
        """Mark a chain as sealed after its full-shift commit lands in the ledger."""
        with self._lock:
            record = self.db.set_shift_chain_status(chain_id, CHAIN_SEALED, sealed_batch_id=sealed_batch_id)
            runtime = self._runtimes.get(chain_id)
            if runtime is not None:
                runtime.record = record

    def resume_open_chains(self) -> tuple[str, ...]:
        """List open chain ids persisted in the ledger (breakpoint-resume discovery)."""
        return tuple(rec.chain_id for rec in self.db.list_shift_chains(status=CHAIN_OPEN))

    def get_chain_record(self, chain_id: str) -> ShiftChainRecord:
        """Return the persisted chain header."""
        return self.db.get_shift_chain(chain_id)

    def _runtime(self, chain_id: str) -> _ChainRuntime:
        runtime = self._runtimes.get(chain_id)
        if runtime is None:
            record = self.db.get_shift_chain(chain_id)
            runtime = _ChainRuntime(record)
            for seg_record in self.db.list_chain_segments(chain_id):
                self._load_segment(runtime, seg_record)
            runtime.dedup_dropped = sum(seg.record.dropped_count for seg in runtime.segments.values())
            self._runtimes[chain_id] = runtime
        return runtime

    def _load_segment(
        self,
        runtime: _ChainRuntime,
        seg_record: ChainSegmentRecord,
        *,
        records: tuple[CellTelemetry, ...] | None = None,
    ) -> None:
        if records is None:
            raw = json.loads(seg_record.records_json)
            records = tuple(build_telemetry(item) for item in raw)
        policy = self.db.get_policy(runtime.record.policy_version)
        shard = BatchShard(
            shard_id=f"{runtime.record.chain_id}-seg-{seg_record.segment_id}",
            batch_id=runtime.record.chain_id,
            busbar_bank=seg_record.busbar_bank,
            shift_seq=runtime.record.shift_seq,
            records=records,
            padding_count=sum(1 for r in records if r.is_padding),
            future_window_count=sum(
                1 for r in records if (not r.is_padding) and r.shift_seq > runtime.record.shift_seq
            ),
        )
        norm_shard = self.norm.normalize_shard(
            shard, policy, runtime.record.shift_seq, require_active_policy=False
        )
        summary = self.agg.summarize_shard(norm_shard)
        accumulator = GradientAccumulator.create(
            policy_version=runtime.record.policy_version,
            anchor_weights=runtime.record.anchor_weights,
            anchor_bias=runtime.record.anchor_bias,
            anchor_step=runtime.record.anchor_step,
        )
        accumulator = self.stepper.accumulate_shard(accumulator, norm_shard)
        runtime.segments[seg_record.segment_id] = _SegmentRuntime(
            record=seg_record, records=records, summary=summary, accumulator=accumulator
        )
        runtime.seen_sample_ids.update(r.sample_id for r in records)

    def _build_preview(self, runtime: _ChainRuntime) -> ChainPreview:
        rec = runtime.record
        policy = self.db.get_policy(rec.policy_version)
        arrived = sorted({seg.record.busbar_bank for seg in runtime.segments.values()})
        arrived_set = set(arrived)
        missing = tuple(b for b in rec.expected_banks if b not in arrived_set)
        coverage = (len(rec.expected_banks) - len(missing)) / len(rec.expected_banks)

        summaries = [seg.summary for seg in runtime.segments.values()]
        stats = self.agg.merge_summaries(summaries, expected_policy=policy)

        labeled = sum(seg.accumulator.labeled_count for seg in runtime.segments.values())
        mean_loss: float | None = None
        if rec.status == CHAIN_OPEN and labeled > 0:
            merged_acc = self._merge_accumulators(runtime)
            mean_loss = merged_acc.loss_sum.value / labeled

        if rec.status == CHAIN_SEALED:
            decision, reason = CHAIN_SEALED, "chain_already_sealed"
        elif rec.status == CHAIN_VOID:
            decision, reason = CHAIN_VOID, "chain_voided_by_policy_change"
        elif missing:
            decision = DECISION_PENDING
            reason = "awaiting_banks:" + ",".join(missing)
        else:
            decision, reason = DECISION_READY, "all_expected_banks_reported"

        return ChainPreview(
            chain_id=rec.chain_id,
            shift_id=rec.shift_id,
            shift_seq=rec.shift_seq,
            policy_version=rec.policy_version,
            status=rec.status,
            expected_banks=rec.expected_banks,
            arrived_banks=tuple(arrived),
            missing_banks=missing,
            coverage_ratio=coverage,
            segment_count=len(runtime.segments),
            received_segment_ids=tuple(
                seg.record.segment_id
                for seg in sorted(
                    runtime.segments.values(),
                    key=lambda s: (s.record.segment_seq, s.record.segment_id),
                )
            ),
            stored_records=sum(len(seg.records) for seg in runtime.segments.values()),
            dedup_dropped=runtime.dedup_dropped,
            valid_count=stats.valid_count,
            labeled_count=labeled,
            mean_loss=mean_loss,
            raw_amp_mean=stats.raw_amp_mean,
            raw_amp_std=stats.raw_amp_std,
            raw_voltage_mean=stats.raw_voltage_mean,
            raw_voltage_std=stats.raw_voltage_std,
            decision=decision,
            decision_reason=reason,
            sealed_batch_id=rec.sealed_batch_id,
        )

    def _merge_accumulators(self, runtime: _ChainRuntime) -> GradientAccumulator:
        ordered = sorted(
            runtime.segments.values(),
            key=lambda s: (s.record.segment_seq, s.record.segment_id),
        )
        return self.stepper.merge_accumulators([seg.accumulator for seg in ordered])
