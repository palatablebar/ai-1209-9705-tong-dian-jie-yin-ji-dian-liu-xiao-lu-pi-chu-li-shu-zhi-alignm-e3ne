"""Sufficient statistics contracts and centered pairwise moment kernels."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

FEATURE_DIM = 5


class ShardPolicyMismatchError(ValueError):
    """Raised when shards from different policy versions are merged together."""


@dataclass(frozen=True)
class MomentStat:
    """First and centered second moment sufficient statistic for one scalar channel."""

    count: int
    mean: float
    m2: float

    @property
    def population_variance(self) -> float:
        """Return population variance, safely yielding 0.0 when count is zero."""
        if self.count <= 0:
            return 0.0
        return max(0.0, self.m2 / self.count)

    @property
    def sample_variance(self) -> float:
        """Return unbiased sample variance, safely yielding 0.0 when count < 2."""
        if self.count < 2:
            return 0.0
        return max(0.0, self.m2 / (self.count - 1))

    @property
    def std_dev(self) -> float:
        """Return population standard deviation, safely yielding 0.0 for degenerate shards."""
        return math.sqrt(self.population_variance)


@dataclass(frozen=True)
class ShardMomentSummary:
    """Per-shard sufficient statistics across normalized features and raw electrical channels."""

    shard_id: str
    policy_version: str
    min_sample_id: str
    valid_count: int
    feature_moments: tuple[MomentStat, ...]
    raw_amp_moment: MomentStat
    raw_voltage_moment: MomentStat


@dataclass(frozen=True)
class MergedBankStats:
    """Batch-invariant merged statistical summary across one or more busbar shards."""

    policy_version: str
    shard_count: int
    valid_count: int
    feature_means: tuple[float, ...]
    feature_variances: tuple[float, ...]
    feature_stds: tuple[float, ...]
    raw_amp_mean: float
    raw_amp_std: float
    raw_voltage_mean: float
    raw_voltage_std: float


def compute_two_pass_moment(values: Sequence[float]) -> MomentStat:
    """Compute centered mean and squared deviation using exact shifted summation."""
    n = len(values)
    if n == 0:
        return MomentStat(count=0, mean=0.0, m2=0.0)
    if n == 1:
        return MomentStat(count=1, mean=float(values[0]), m2=0.0)
    anchor = min(values)
    mean = anchor + math.fsum(val - anchor for val in values) / n
    m2 = math.fsum((val - mean) * (val - mean) for val in values)
    return MomentStat(count=n, mean=mean, m2=max(0.0, m2))


def merge_two_moments(left: MomentStat, right: MomentStat) -> MomentStat:
    """Associatively combine two centered moment summaries without raw sample replay."""
    if left.count == 0:
        return right
    if right.count == 0:
        return left
    total = left.count + right.count
    delta = right.mean - left.mean
    anchor = left.mean if left.mean <= right.mean else right.mean
    mean = anchor + ((left.mean - anchor) * left.count + (right.mean - anchor) * right.count) / total
    coupling = (left.count * right.count) / total
    m2 = left.m2 + right.m2 + (delta * delta) * coupling
    return MomentStat(count=total, mean=mean, m2=max(0.0, m2))


def safe_z_score(value: float, moment: MomentStat) -> float:
    """Compute standardized z-score while guarding zero-variance channels."""
    std = moment.std_dev
    if moment.count < 2 or std <= 1e-12:
        return 0.0
    return (value - moment.mean) / std
