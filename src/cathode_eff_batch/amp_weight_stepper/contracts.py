"""Contracts and compensated gradient accumulator primitives for efficiency modeling."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Sequence

FEATURE_DIM = 5


class StaleAccumulatorError(RuntimeError):
    """Raised when an accumulator carries a stale policy version or anchor checkpoint."""


@dataclass(frozen=True)
class CompensatedSum:
    """Running sum with residual error compensation for order-stable accumulation."""

    total: float = 0.0
    comp: float = 0.0

    def add(self, value: float) -> CompensatedSum:
        """Add a scalar value using compensated summation."""
        t = self.total + value
        if abs(self.total) >= abs(value):
            c = self.comp + ((self.total - t) + value)
        else:
            c = self.comp + ((value - t) + self.total)
        return CompensatedSum(total=t, comp=c)

    def combine(self, other: CompensatedSum) -> CompensatedSum:
        """Merge two compensated sums associatively."""
        step1 = self.add(other.total)
        return step1.add(other.comp)

    @property
    def value(self) -> float:
        """Return the compensated scalar sum."""
        return self.total + self.comp


@dataclass(frozen=True)
class GradientAccumulator:
    """Fixed-anchor micro-batch gradient accumulator bound to a policy version."""

    policy_version: str
    anchor_weights: tuple[float, ...]
    anchor_bias: float
    anchor_step: int
    labeled_count: int
    grad_sums: tuple[CompensatedSum, ...]
    bias_grad_sum: CompensatedSum
    loss_sum: CompensatedSum

    @classmethod
    def create(
        cls,
        policy_version: str,
        anchor_weights: Sequence[float],
        anchor_bias: float,
        anchor_step: int,
    ) -> GradientAccumulator:
        """Create an empty gradient accumulator anchored to a checkpoint."""
        if len(anchor_weights) != FEATURE_DIM:
            raise ValueError(f"Expected {FEATURE_DIM} weights, got {len(anchor_weights)}")
        return cls(
            policy_version=policy_version,
            anchor_weights=tuple(float(w) for w in anchor_weights),
            anchor_bias=float(anchor_bias),
            anchor_step=int(anchor_step),
            labeled_count=0,
            grad_sums=tuple(CompensatedSum() for _ in range(FEATURE_DIM)),
            bias_grad_sum=CompensatedSum(),
            loss_sum=CompensatedSum(),
        )


@dataclass(frozen=True)
class StepOutcome:
    """Result of applying an accumulated L2-regularized gradient step."""

    policy_version: str
    step_applied: bool
    labeled_count: int
    prev_step_count: int
    new_step_count: int
    mean_loss: float
    raw_grad_norm: float
    clipped_grad_norm: float
    effective_lr: float
    new_weights: tuple[float, ...]
    new_bias: float
    accum_digest: str


def predict_efficiency(features: Sequence[float], weights: Sequence[float], bias: float) -> float:
    """Compute linear cathode current efficiency prediction with exact dot summation."""
    dot = math.fsum(f * w for f, w in zip(features, weights))
    return dot + bias


def compute_step_digest(
    policy_version: str,
    step_count: int,
    weights: Sequence[float],
    bias: float,
) -> str:
    """Generate a deterministic digest identifying the updated parameter state."""
    payload = {
        "policy_version": policy_version,
        "step_count": step_count,
        "weights": [round(w, 12) for w in weights],
        "bias": round(bias, 12),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:24]
