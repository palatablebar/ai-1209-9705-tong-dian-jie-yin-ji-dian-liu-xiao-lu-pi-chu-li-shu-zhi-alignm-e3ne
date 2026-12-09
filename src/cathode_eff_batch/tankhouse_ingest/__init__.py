"""Tankhouse cell telemetry ingestion, padding tagging, and shard splitting."""

from .contracts import (
    SENTINEL_CUTOFF,
    BatchShard,
    CellTelemetry,
    IngestError,
    IngestManifest,
    build_telemetry,
    compute_payload_digest,
    is_sentinel_reading,
)
from .service import TankhouseIngestService

__all__ = [
    "SENTINEL_CUTOFF",
    "BatchShard",
    "CellTelemetry",
    "IngestError",
    "IngestManifest",
    "TankhouseIngestService",
    "build_telemetry",
    "compute_payload_digest",
    "is_sentinel_reading",
]
