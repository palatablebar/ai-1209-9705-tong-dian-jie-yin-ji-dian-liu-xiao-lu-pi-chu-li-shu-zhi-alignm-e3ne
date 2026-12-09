"""Service layer for policy-versioned feature scaling and invalid-slot zero-masking."""

from __future__ import annotations

from cathode_eff_batch.refinery_ckpt_db import PolicyVersion
from cathode_eff_batch.tankhouse_ingest import BatchShard, CellTelemetry, IngestManifest

from .contracts import (
    ZERO_FEATURES,
    MaskBreakdown,
    NormalizationPolicyError,
    NormalizedSample,
    NormalizedShard,
    has_dead_sensor,
    scale_features,
)


class ElectrolyteNormService:
    """Transforms ingested tankhouse shards into zero-masked, policy-scaled feature tensors."""

    def normalize_record(
        self,
        record: CellTelemetry,
        policy: PolicyVersion,
        max_shift_seq: int,
    ) -> NormalizedSample:
        """Normalize a single telemetry record, emitting zero features for invalid slots."""
        if record.is_padding:
            return NormalizedSample(
                sample_id=record.sample_id,
                cell_id=record.cell_id,
                busbar_bank=record.busbar_bank,
                shift_seq=record.shift_seq,
                policy_version=policy.version_id,
                valid_mask=0.0,
                exclusion_reason="padding",
                features=ZERO_FEATURES,
                raw_amp=0.0,
                raw_voltage_mv=0.0,
                target_eff_pct=None,
            )

        if record.shift_seq > max_shift_seq:
            return NormalizedSample(
                sample_id=record.sample_id,
                cell_id=record.cell_id,
                busbar_bank=record.busbar_bank,
                shift_seq=record.shift_seq,
                policy_version=policy.version_id,
                valid_mask=0.0,
                exclusion_reason="future_window",
                features=ZERO_FEATURES,
                raw_amp=0.0,
                raw_voltage_mv=0.0,
                target_eff_pct=None,
            )

        if has_dead_sensor(record):
            return NormalizedSample(
                sample_id=record.sample_id,
                cell_id=record.cell_id,
                busbar_bank=record.busbar_bank,
                shift_seq=record.shift_seq,
                policy_version=policy.version_id,
                valid_mask=0.0,
                exclusion_reason="dead_sensor",
                features=ZERO_FEATURES,
                raw_amp=0.0,
                raw_voltage_mv=0.0,
                target_eff_pct=None,
            )

        scaled = scale_features(record, policy)
        return NormalizedSample(
            sample_id=record.sample_id,
            cell_id=record.cell_id,
            busbar_bank=record.busbar_bank,
            shift_seq=record.shift_seq,
            policy_version=policy.version_id,
            valid_mask=1.0,
            exclusion_reason="active",
            features=scaled,
            raw_amp=record.cathode_amp,
            raw_voltage_mv=record.cell_voltage_mv,
            target_eff_pct=record.target_eff_pct,
        )

    def normalize_shard(
        self,
        shard: BatchShard,
        policy: PolicyVersion,
        max_shift_seq: int,
        *,
        require_active_policy: bool = True,
    ) -> NormalizedShard:
        """Normalize every slot in a BatchShard under an explicit PolicyVersion."""
        if require_active_policy and policy.status != "active":
            raise NormalizationPolicyError(
                f"Cannot normalize shard '{shard.shard_id}' using inactive policy '{policy.version_id}' ({policy.status})"
            )

        samples: list[NormalizedSample] = []
        valid_slots = 0
        padding_slots = 0
        sentinel_slots = 0
        future_window_slots = 0

        for rec in shard.records:
            norm = self.normalize_record(rec, policy, max_shift_seq)
            samples.append(norm)
            if norm.valid_mask == 1.0:
                valid_slots += 1
            elif norm.exclusion_reason == "padding":
                padding_slots += 1
            elif norm.exclusion_reason == "future_window":
                future_window_slots += 1
            else:
                sentinel_slots += 1

        breakdown = MaskBreakdown(
            total_slots=len(samples),
            valid_slots=valid_slots,
            padding_slots=padding_slots,
            sentinel_slots=sentinel_slots,
            future_window_slots=future_window_slots,
        )
        return NormalizedShard(
            shard_id=shard.shard_id,
            batch_id=shard.batch_id,
            busbar_bank=shard.busbar_bank,
            shift_seq=shard.shift_seq,
            policy_version=policy.version_id,
            samples=tuple(samples),
            mask_stats=breakdown,
        )

    def normalize_manifest(
        self,
        manifest: IngestManifest,
        policy: PolicyVersion,
        *,
        require_active_policy: bool = True,
    ) -> tuple[NormalizedShard, ...]:
        """Normalize all shards produced by an IngestManifest under a single policy snapshot."""
        return tuple(
            self.normalize_shard(
                shard,
                policy,
                manifest.max_shift_seq,
                require_active_policy=require_active_policy,
            )
            for shard in manifest.shards
        )
