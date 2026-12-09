"""Service for batch-invariant gradient accumulation, L2 decay, and norm clipping."""

from __future__ import annotations

import math
from typing import Iterable

from cathode_eff_batch.electrolyte_norm import NormalizedShard
from cathode_eff_batch.refinery_ckpt_db import CheckpointSnapshot, PolicyVersion

from .contracts import (
    FEATURE_DIM,
    CompensatedSum,
    GradientAccumulator,
    StaleAccumulatorError,
    StepOutcome,
    compute_step_digest,
    predict_efficiency,
)


class AmpWeightStepperService:
    """Accumulates sample gradients across micro-batches and steps model weights."""

    def start_accumulator(
        self,
        policy: PolicyVersion,
        checkpoint: CheckpointSnapshot,
    ) -> GradientAccumulator:
        """Initialize an accumulator locked to the active policy and checkpoint snapshot."""
        if checkpoint.policy_version != policy.version_id:
            raise StaleAccumulatorError(
                f"Checkpoint policy '{checkpoint.policy_version}' != active policy '{policy.version_id}'"
            )
        if policy.status != "active":
            raise StaleAccumulatorError(f"Cannot start accumulator on inactive policy '{policy.version_id}'")
        return GradientAccumulator.create(
            policy_version=policy.version_id,
            anchor_weights=checkpoint.weights,
            anchor_bias=checkpoint.bias,
            anchor_step=checkpoint.step_count,
        )

    def accumulate_shard(
        self,
        acc: GradientAccumulator,
        shard: NormalizedShard,
    ) -> GradientAccumulator:
        """Accumulate labeled, unmasked samples from a shard against the frozen anchor weights."""
        if shard.policy_version != acc.policy_version:
            raise StaleAccumulatorError(
                f"Shard policy '{shard.policy_version}' mismatches accumulator policy '{acc.policy_version}'"
            )

        valid_labeled = sorted(
            (s for s in shard.samples if s.valid_mask == 1.0 and s.target_eff_pct is not None),
            key=lambda s: (s.sample_id, s.cell_id),
        )
        if not valid_labeled:
            return acc

        grad_sums = list(acc.grad_sums)
        bias_sum = acc.bias_grad_sum
        loss_sum = acc.loss_sum
        count = acc.labeled_count

        for sample in valid_labeled:
            pred = predict_efficiency(sample.features, acc.anchor_weights, acc.anchor_bias)
            err = pred - float(sample.target_eff_pct)
            loss_sum = loss_sum.add(err * err)
            g_bias = 2.0 * err
            bias_sum = bias_sum.add(g_bias)
            for dim in range(FEATURE_DIM):
                grad_sums[dim] = grad_sums[dim].add(g_bias * sample.features[dim])
            count += 1

        return GradientAccumulator(
            policy_version=acc.policy_version,
            anchor_weights=acc.anchor_weights,
            anchor_bias=acc.anchor_bias,
            anchor_step=acc.anchor_step,
            labeled_count=count,
            grad_sums=tuple(grad_sums),
            bias_grad_sum=bias_sum,
            loss_sum=loss_sum,
        )

    def merge_accumulators(
        self,
        accumulators: Iterable[GradientAccumulator],
    ) -> GradientAccumulator:
        """Merge shard-local gradient accumulators into a single combined accumulator."""
        acc_list = list(accumulators)
        if not acc_list:
            raise ValueError("Cannot merge an empty list of accumulators")
        base = acc_list[0]
        grad_sums = list(base.grad_sums)
        bias_sum = base.bias_grad_sum
        loss_sum = base.loss_sum
        total_count = base.labeled_count

        for other in acc_list[1:]:
            if other.policy_version != base.policy_version:
                raise StaleAccumulatorError("Cannot merge accumulators across different policy versions")
            if other.anchor_weights != base.anchor_weights or other.anchor_bias != base.anchor_bias:
                raise StaleAccumulatorError("Cannot merge accumulators with different anchor weights")
            for dim in range(FEATURE_DIM):
                grad_sums[dim] = grad_sums[dim].combine(other.grad_sums[dim])
            bias_sum = bias_sum.combine(other.bias_grad_sum)
            loss_sum = loss_sum.combine(other.loss_sum)
            total_count += other.labeled_count

        return GradientAccumulator(
            policy_version=base.policy_version,
            anchor_weights=base.anchor_weights,
            anchor_bias=base.anchor_bias,
            anchor_step=base.anchor_step,
            labeled_count=total_count,
            grad_sums=tuple(grad_sums),
            bias_grad_sum=bias_sum,
            loss_sum=loss_sum,
        )

    def apply_step(
        self,
        acc: GradientAccumulator,
        policy: PolicyVersion,
        checkpoint: CheckpointSnapshot,
    ) -> StepOutcome:
        """Apply mean gradient, L2 regularization, norm clipping, and LR decay to checkpoint."""
        if policy.status != "active":
            raise StaleAccumulatorError(f"Policy '{policy.version_id}' is not active")
        if acc.policy_version != policy.version_id or checkpoint.policy_version != policy.version_id:
            raise StaleAccumulatorError("Policy version mismatch between accumulator, checkpoint, and policy")
        if acc.anchor_weights != checkpoint.weights or acc.anchor_bias != checkpoint.bias:
            raise StaleAccumulatorError("Accumulator anchor no longer matches current checkpoint")

        if acc.labeled_count == 0:
            digest = compute_step_digest(
                policy.version_id, checkpoint.step_count, checkpoint.weights, checkpoint.bias
            )
            return StepOutcome(
                policy_version=policy.version_id,
                step_applied=False,
                labeled_count=0,
                prev_step_count=checkpoint.step_count,
                new_step_count=checkpoint.step_count,
                mean_loss=0.0,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                effective_lr=0.0,
                new_weights=checkpoint.weights,
                new_bias=checkpoint.bias,
                accum_digest=digest,
            )

        inv_n = 1.0 / acc.labeled_count
        mean_loss = acc.loss_sum.value * inv_n
        reg_grads = [
            (acc.grad_sums[dim].value * inv_n) + (2.0 * policy.l2_lambda * acc.anchor_weights[dim])
            for dim in range(FEATURE_DIM)
        ]
        bias_grad = acc.bias_grad_sum.value * inv_n

        sq_norm = math.fsum(g * g for g in reg_grads) + (bias_grad * bias_grad)
        raw_norm = math.sqrt(sq_norm)
        clip_scale = 1.0
        if raw_norm > policy.grad_clip_norm and raw_norm > 0.0:
            clip_scale = policy.grad_clip_norm / raw_norm

        clipped_grads = [g * clip_scale for g in reg_grads]
        clipped_bias_grad = bias_grad * clip_scale
        clipped_norm = raw_norm * clip_scale

        eff_lr = policy.learning_rate / (1.0 + policy.lr_decay * checkpoint.step_count)
        new_weights = tuple(
            acc.anchor_weights[dim] - eff_lr * clipped_grads[dim]
            for dim in range(FEATURE_DIM)
        )
        new_bias = acc.anchor_bias - eff_lr * clipped_bias_grad
        new_step = checkpoint.step_count + 1
        digest = compute_step_digest(policy.version_id, new_step, new_weights, new_bias)

        return StepOutcome(
            policy_version=policy.version_id,
            step_applied=True,
            labeled_count=acc.labeled_count,
            prev_step_count=checkpoint.step_count,
            new_step_count=new_step,
            mean_loss=mean_loss,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            effective_lr=eff_lr,
            new_weights=new_weights,
            new_bias=new_bias,
            accum_digest=digest,
        )

    def run_shards(
        self,
        shards: Iterable[NormalizedShard],
        policy: PolicyVersion,
        checkpoint: CheckpointSnapshot,
    ) -> StepOutcome:
        """Convenience helper to accumulate a sequence of shards and apply one macro step."""
        acc = self.start_accumulator(policy, checkpoint)
        for shard in shards:
            acc = self.accumulate_shard(acc, shard)
        return self.apply_step(acc, policy, checkpoint)
