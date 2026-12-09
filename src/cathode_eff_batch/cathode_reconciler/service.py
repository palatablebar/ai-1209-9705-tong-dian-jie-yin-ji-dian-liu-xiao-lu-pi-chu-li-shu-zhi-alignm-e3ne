"""Orchestration service reconciling ingest, normalization, reduction, stepping, and ledger."""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Mapping

from cathode_eff_batch.amp_weight_stepper import AmpWeightStepperService
from cathode_eff_batch.busbar_shard_agg import BusbarShardAggService
from cathode_eff_batch.electrolyte_norm import ElectrolyteNormService
from cathode_eff_batch.refinery_ckpt_db import (
    ChainConflictError,
    ChainIncompleteError,
    PolicyVersion,
    RefineryCheckpointDB,
    RollbackResult,
    StalePolicyError,
)
from cathode_eff_batch.shift_chain_linker import (
    DECISION_READY,
    ChainPreview,
    ShiftChainLinkerService,
)
from cathode_eff_batch.shortcell_quarantine import ShortCellQuarantineService
from cathode_eff_batch.tankhouse_ingest import CellTelemetry, TankhouseIngestService

from .contracts import AuditSummary, ChainAppendOutcome, ReconciliationReport, StateSummary


class CathodeReconcilerService:
    """Coordinates end-to-end batch reconciliation across all tankhouse domain modules."""

    def __init__(self, db: RefineryCheckpointDB | None = None) -> None:
        self.db = db if db is not None else RefineryCheckpointDB(":memory:")
        self.ingest = TankhouseIngestService()
        self.norm = ElectrolyteNormService()
        self.agg = BusbarShardAggService()
        self.stepper = AmpWeightStepperService()
        self.quarantine = ShortCellQuarantineService()
        self.chains = ShiftChainLinkerService(db=self.db)

    def process_batch(
        self,
        *,
        batch_id: str,
        shift_id: str,
        shift_seq: int,
        raw_samples: Iterable[CellTelemetry | Mapping[str, object]],
        batch_size: int = 16,
        expected_lock_rev: int | None = None,
        policy_version: str | None = None,
    ) -> ReconciliationReport:
        """Execute sharded and reference pipelines, verify parity, and persist atomically."""
        active_policy = self.db.get_active_policy()
        if policy_version is not None and policy_version != active_policy.version_id:
            raise StalePolicyError(
                f"Submitted policy '{policy_version}' does not match active policy '{active_policy.version_id}'"
            )

        checkpoint = self.db.load_checkpoint(active_policy.version_id)
        records = self.ingest.parse_records(raw_samples)

        sharded_manifest = self.ingest.ingest_micro_batches(
            batch_id=batch_id,
            raw_items=records,
            shift_id=shift_id,
            max_shift_seq=shift_seq,
            batch_size=batch_size,
            canonical_sort=False,
        )
        sharded_norm = self.norm.normalize_manifest(sharded_manifest, active_policy)
        sharded_stats = self.agg.reduce_shards(sharded_norm, expected_policy=active_policy)
        sharded_step = self.stepper.run_shards(sharded_norm, active_policy, checkpoint)

        ref_width = max(len(records), 1)
        ref_manifest = self.ingest.ingest_micro_batches(
            batch_id=f"{batch_id}-ref",
            raw_items=records,
            shift_id=shift_id,
            max_shift_seq=shift_seq,
            batch_size=ref_width,
            canonical_sort=True,
        )
        ref_norm = self.norm.normalize_manifest(ref_manifest, active_policy)
        ref_stats = self.agg.reduce_shards(ref_norm, expected_policy=active_policy)
        ref_step = self.stepper.run_shards(ref_norm, active_policy, checkpoint)

        arbitration = self.quarantine.arbitrate_batch(
            batch_id=batch_id,
            shards=sharded_norm,
            sharded_stats=sharded_stats,
            reference_stats=ref_stats,
            sharded_step=sharded_step,
            reference_step=ref_step,
            policy=active_policy,
            active_policy_version=active_policy.version_id,
        )

        q_events = [
            (flag.cell_id, flag.reason, flag.measured_voltage_mv, flag.amp_ratio)
            for flag in arbitration.shorted_cells
        ]
        next_weights = sharded_step.new_weights if arbitration.accepted else checkpoint.weights
        next_bias = sharded_step.new_bias if arbitration.accepted else checkpoint.bias
        next_step = sharded_step.new_step_count if arbitration.accepted else checkpoint.step_count

        commit = self.db.commit_batch_checkpoint(
            batch_id=batch_id,
            shift_id=shift_id,
            shift_seq=shift_seq,
            policy_version=active_policy.version_id,
            payload_digest=sharded_manifest.payload_digest,
            valid_count=sharded_stats.valid_count,
            quarantined_cells=len(arbitration.shorted_cells),
            parity_delta=arbitration.parity_delta,
            commit_status=arbitration.commit_status,
            weights=next_weights,
            bias=next_bias,
            step_count=next_step,
            accum_digest=sharded_step.accum_digest,
            expected_lock_rev=expected_lock_rev,
            quarantine_events=q_events,
        )

        padding_slots = sum(s.mask_stats.padding_slots for s in sharded_norm)
        sentinel_slots = sum(s.mask_stats.sentinel_slots for s in sharded_norm)
        future_slots = sum(s.mask_stats.future_window_slots for s in sharded_norm)
        final_ckpt = self.db.load_checkpoint(active_policy.version_id)

        return ReconciliationReport(
            batch_id=commit.batch_id,
            shift_id=commit.shift_id,
            shift_seq=commit.shift_seq,
            policy_version=commit.policy_version,
            commit_status=commit.commit_status,
            accepted=arbitration.accepted,
            idempotent_replay=commit.idempotent_replay,
            decision_reason=arbitration.decision_reason,
            total_slots=sharded_manifest.total_records,
            valid_count=sharded_stats.valid_count,
            padding_slots=padding_slots,
            sentinel_slots=sentinel_slots,
            future_window_slots=future_slots,
            quarantined_cells=len(arbitration.shorted_cells),
            shorted_cell_ids=tuple(f.cell_id for f in arbitration.shorted_cells),
            parity_delta=arbitration.parity_delta,
            raw_amp_mean=sharded_stats.raw_amp_mean,
            raw_amp_std=sharded_stats.raw_amp_std,
            raw_voltage_mean=sharded_stats.raw_voltage_mean,
            raw_voltage_std=sharded_stats.raw_voltage_std,
            step_count=final_ckpt.step_count,
            weights=final_ckpt.weights,
            bias=final_ckpt.bias,
            lock_rev=commit.lock_rev,
            payload_digest=commit.payload_digest,
        )

    def open_shift_chain(
        self,
        *,
        chain_id: str,
        shift_id: str,
        shift_seq: int,
        expected_banks: tuple[str, ...] | list[str],
        batch_size: int = 16,
        policy_version: str | None = None,
    ) -> ChainPreview:
        """Open a cross-shift segmented continuation chain for one production shift."""
        return self.chains.open_chain(
            chain_id=chain_id,
            shift_id=shift_id,
            shift_seq=shift_seq,
            expected_banks=expected_banks,
            batch_size=batch_size,
            policy_version=policy_version,
        )

    def append_chain_segment(
        self,
        *,
        chain_id: str,
        segment_id: str,
        segment_seq: int,
        busbar_bank: str,
        raw_samples: Iterable[CellTelemetry | Mapping[str, object]],
        auto_seal: bool = True,
    ) -> ChainAppendOutcome:
        """Append a busbar segment; the system auto-seals and commits once the shift is complete."""
        append = self.chains.append_segment(
            chain_id=chain_id,
            segment_id=segment_id,
            segment_seq=segment_seq,
            busbar_bank=busbar_bank,
            raw_samples=raw_samples,
        )
        preview = self.chains.preview_chain(chain_id)
        commit_report: ReconciliationReport | None = None
        if auto_seal and preview.decision == DECISION_READY:
            commit_report = self.seal_shift_chain(chain_id)
            preview = self.chains.preview_chain(chain_id)
        return ChainAppendOutcome(append=append, preview=preview, commit_report=commit_report)

    def preview_shift_chain(self, chain_id: str) -> ChainPreview:
        """Return the early-warning efficiency preview and seal decision for a chain."""
        return self.chains.preview_chain(chain_id)

    def seal_shift_chain(self, chain_id: str) -> ReconciliationReport:
        """Seal a complete chain and commit the full-shift-aligned reconciliation once."""
        preview = self.chains.preview_chain(chain_id)
        if preview.status == "sealed":
            raise ChainConflictError(f"Shift chain '{chain_id}' is already sealed")
        if preview.status == "void":
            raise ChainConflictError(f"Shift chain '{chain_id}' was voided by a policy change")
        if preview.decision != DECISION_READY:
            raise ChainIncompleteError(
                f"Shift chain '{chain_id}' is incomplete; missing banks: {list(preview.missing_banks)}"
            )
        chain_rec = self.chains.get_chain_record(chain_id)
        records = self.chains.collect_sealed_records(chain_id)
        report = self.process_batch(
            batch_id=chain_id,
            shift_id=chain_rec.shift_id,
            shift_seq=chain_rec.shift_seq,
            raw_samples=records,
            batch_size=chain_rec.batch_size,
        )
        self.chains.mark_sealed(chain_id, sealed_batch_id=report.batch_id)
        return report

    def resume_open_chains(self) -> tuple[str, ...]:
        """List open chain ids recoverable from the ledger after a restart."""
        return self.chains.resume_open_chains()

    def publish_policy(self, version_id: str, **overrides: float) -> PolicyVersion:
        """Publish a new active policy version in the ledger."""
        return self.db.publish_policy(version_id, **overrides)

    def rollback_policy(self, target_version: str, reason: str = "operator_rollback") -> RollbackResult:
        """Roll back to target_version and freeze all stale downstream batches."""
        return self.db.rollback_policy(target_version, reason=reason)

    def retract_batch(self, batch_id: str, reason: str = "late_retraction") -> int:
        """Retract a late or invalid batch and advance lock revision."""
        return self.db.retract_late_batch(batch_id, reason=reason)

    def get_state_summary(self) -> StateSummary:
        """Return current active policy, checkpoint, and commit status counters."""
        state = self.db.get_ledger_state()
        policy = self.db.get_active_policy()
        ckpt = self.db.load_checkpoint(policy.version_id)
        commits = self.db.list_commits(limit=500)
        counts = Counter(c.commit_status for c in commits)
        chain_counts = Counter(c.status for c in self.db.list_shift_chains())
        return StateSummary(
            active_policy=policy.to_dict(),
            checkpoint=ckpt.to_dict(),
            lock_rev=state.lock_rev,
            active_shift_seq=state.active_shift_seq,
            commit_counts=dict(sorted(counts.items())),
            chain_counts=dict(sorted(chain_counts.items())),
        )

    def get_audit_summary(self, limit: int = 30) -> AuditSummary:
        """Return audit log of recent commits, retracted batches, and quarantine events."""
        state = self.db.get_ledger_state()
        commits = self.db.list_commits(limit=limit)
        events = self.db.list_quarantine_events(limit=limit)
        retracted = [c.batch_id for c in commits if c.commit_status == "retracted_stale"]
        voided_chains = [c.chain_id for c in self.db.list_shift_chains(status="void")]
        max_delta = max((c.parity_delta for c in commits), default=0.0)
        return AuditSummary(
            active_policy_version=state.active_policy_version,
            lock_rev=state.lock_rev,
            recent_commits=[c.to_dict() for c in commits],
            retracted_batches=retracted,
            quarantine_events=[
                {
                    "event_id": e.event_id,
                    "batch_id": e.batch_id,
                    "cell_id": e.cell_id,
                    "policy_version": e.policy_version,
                    "reason": e.reason,
                    "measured_voltage_mv": e.measured_voltage_mv,
                    "amp_ratio": e.amp_ratio,
                    "created_at": e.created_at,
                }
                for e in events
            ],
            max_observed_parity_delta=max_delta,
            voided_chains=voided_chains,
        )
