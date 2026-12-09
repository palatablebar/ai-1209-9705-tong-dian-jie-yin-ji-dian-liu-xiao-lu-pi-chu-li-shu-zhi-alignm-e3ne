"""Cross-shift segmented continuation and breakpoint-resume link layer."""

from .contracts import (
    CHAIN_OPEN,
    CHAIN_SEALED,
    CHAIN_VOID,
    DECISION_PENDING,
    DECISION_READY,
    ChainPreview,
    SegmentAppendResult,
)
from .service import ShiftChainLinkerService

__all__ = [
    "CHAIN_OPEN",
    "CHAIN_SEALED",
    "CHAIN_VOID",
    "DECISION_PENDING",
    "DECISION_READY",
    "ChainPreview",
    "SegmentAppendResult",
    "ShiftChainLinkerService",
]
