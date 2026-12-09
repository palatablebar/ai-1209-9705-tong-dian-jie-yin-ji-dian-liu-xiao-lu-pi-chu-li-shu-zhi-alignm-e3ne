"""Service for shard-level sufficient statistics and permutation-invariant reduction."""

from __future__ import annotations

from typing import Iterable, Sequence

from cathode_eff_batch.electrolyte_norm import NormalizedShard
from cathode_eff_batch.refinery_ckpt_db import PolicyVersion

from .contracts import (
    FEATURE_DIM,
    MergedBankStats,
    MomentStat,
    ShardMomentSummary,
    ShardPolicyMismatchError,
    compute_two_pass_moment,
    merge_two_moments,
    safe_z_score,
)


class BusbarShardAggService:
    """Aggregates normalized tankhouse shards with batch-size and order invariance."""

    def summarize_shard(self, shard: NormalizedShard) -> ShardMomentSummary:
        """Extract two-pass centered moments over active, unmasked slots in a shard."""
        active = sorted(
            (s for s in shard.samples if s.valid_mask == 1.0),
            key=lambda s: (s.sample_id, s.cell_id),
        )
        if not active:
            empty = MomentStat(count=0, mean=0.0, m2=0.0)
            return ShardMomentSummary(
                shard_id=shard.shard_id,
                policy_version=shard.policy_version,
                min_sample_id="",
                valid_count=0,
                feature_moments=tuple(empty for _ in range(FEATURE_DIM)),
                raw_amp_moment=empty,
                raw_voltage_moment=empty,
            )

        feat_moments = tuple(
            compute_two_pass_moment([s.features[dim] for s in active])
            for dim in range(FEATURE_DIM)
        )
        amp_moment = compute_two_pass_moment([s.raw_amp for s in active])
        volt_moment = compute_two_pass_moment([s.raw_voltage_mv for s in active])
        return ShardMomentSummary(
            shard_id=shard.shard_id,
            policy_version=shard.policy_version,
            min_sample_id=active[0].sample_id,
            valid_count=len(active),
            feature_moments=feat_moments,
            raw_amp_moment=amp_moment,
            raw_voltage_moment=volt_moment,
        )

    def merge_summaries(
        self,
        summaries: Sequence[ShardMomentSummary],
        expected_policy: PolicyVersion | None = None,
    ) -> MergedBankStats:
        """Merge shard summaries into a single batch-invariant statistical summary."""
        if not summaries:
            policy_ver = expected_policy.version_id if expected_policy is not None else "unknown"
            zeros = (0.0,) * FEATURE_DIM
            return MergedBankStats(
                policy_version=policy_ver,
                shard_count=0,
                valid_count=0,
                feature_means=zeros,
                feature_variances=zeros,
                feature_stds=zeros,
                raw_amp_mean=0.0,
                raw_amp_std=0.0,
                raw_voltage_mean=0.0,
                raw_voltage_std=0.0,
            )

        versions = {s.policy_version for s in summaries}
        if len(versions) > 1:
            raise ShardPolicyMismatchError(f"Cannot merge shards across policy versions: {sorted(versions)}")
        policy_ver = next(iter(versions))
        if expected_policy is not None and policy_ver != expected_policy.version_id:
            raise ShardPolicyMismatchError(
                f"Shard policy '{policy_ver}' does not match active policy '{expected_policy.version_id}'"
            )

        non_empty = sorted(
            (s for s in summaries if s.valid_count > 0),
            key=lambda s: (s.min_sample_id, s.valid_count, s.shard_id),
        )
        if not non_empty:
            zeros = (0.0,) * FEATURE_DIM
            return MergedBankStats(
                policy_version=policy_ver,
                shard_count=len(summaries),
                valid_count=0,
                feature_means=zeros,
                feature_variances=zeros,
                feature_stds=zeros,
                raw_amp_mean=0.0,
                raw_amp_std=0.0,
                raw_voltage_mean=0.0,
                raw_voltage_std=0.0,
            )

        acc_features = list(non_empty[0].feature_moments)
        acc_amp = non_empty[0].raw_amp_moment
        acc_volt = non_empty[0].raw_voltage_moment
        for item in non_empty[1:]:
            for dim in range(FEATURE_DIM):
                acc_features[dim] = merge_two_moments(acc_features[dim], item.feature_moments[dim])
            acc_amp = merge_two_moments(acc_amp, item.raw_amp_moment)
            acc_volt = merge_two_moments(acc_volt, item.raw_voltage_moment)

        return MergedBankStats(
            policy_version=policy_ver,
            shard_count=len(summaries),
            valid_count=acc_amp.count,
            feature_means=tuple(m.mean for m in acc_features),
            feature_variances=tuple(m.population_variance for m in acc_features),
            feature_stds=tuple(m.std_dev for m in acc_features),
            raw_amp_mean=acc_amp.mean,
            raw_amp_std=acc_amp.std_dev,
            raw_voltage_mean=acc_volt.mean,
            raw_voltage_std=acc_volt.std_dev,
        )

    def reduce_shards(
        self,
        shards: Iterable[NormalizedShard],
        expected_policy: PolicyVersion | None = None,
    ) -> MergedBankStats:
        """Summarize and merge an iterable of NormalizedShard instances."""
        summaries = [self.summarize_shard(shard) for shard in shards]
        return self.merge_summaries(summaries, expected_policy=expected_policy)

    def standardize_active_samples(
        self,
        shards: Sequence[NormalizedShard],
        stats: MergedBankStats,
    ) -> list[tuple[str, tuple[float, ...]]]:
        """Compute zero-variance-safe z-scores for all valid samples across shards."""
        feat_moments = tuple(
            MomentStat(
                count=stats.valid_count,
                mean=stats.feature_means[dim],
                m2=stats.feature_variances[dim] * stats.valid_count,
            )
            for dim in range(FEATURE_DIM)
        )
        standardized: list[tuple[str, tuple[float, ...]]] = []
        for shard in shards:
            if shard.policy_version != stats.policy_version:
                raise ShardPolicyMismatchError("Shard policy version mismatches MergedBankStats")
            for sample in shard.samples:
                if sample.valid_mask != 1.0:
                    continue
                z_vec = tuple(
                    safe_z_score(sample.features[dim], feat_moments[dim])
                    for dim in range(FEATURE_DIM)
                )
                standardized.append((sample.sample_id, z_vec))
        standardized.sort(key=lambda pair: pair[0])
        return standardized
