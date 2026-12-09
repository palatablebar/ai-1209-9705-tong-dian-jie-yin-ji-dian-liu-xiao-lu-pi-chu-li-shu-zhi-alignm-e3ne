"""Five-way equivalence verification, linear O(N) benchmark, and fault replay suite."""

from .contracts import (
    BenchReport,
    ChainAlignmentReport,
    EquivalenceReport,
    FaultReplayReport,
    generate_tankhouse_batch,
)
from .service import AmpBenchSuiteService

__all__ = [
    "AmpBenchSuiteService",
    "BenchReport",
    "ChainAlignmentReport",
    "EquivalenceReport",
    "FaultReplayReport",
    "generate_tankhouse_batch",
]
