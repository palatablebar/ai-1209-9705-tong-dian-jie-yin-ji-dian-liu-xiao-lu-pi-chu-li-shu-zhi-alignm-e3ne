"""Ingestion service for batch parsing, padding alignment, and shard partitioning."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Mapping

from .contracts import (
    BatchShard,
    CellTelemetry,
    IngestError,
    IngestManifest,
    build_telemetry,
    compute_payload_digest,
)


class TankhouseIngestService:
    """Validates electrolytic telemetry streams and splits them into deterministic shards."""

    def parse_records(self, raw_items: Iterable[CellTelemetry | Mapping[str, object]]) -> tuple[CellTelemetry, ...]:
        """Parse and validate an iterable of raw cell records while preserving order."""
        parsed: list[CellTelemetry] = []
        seen_ids: set[str] = set()
        for item in raw_items:
            rec = build_telemetry(item)
            if not rec.is_padding and rec.sample_id in seen_ids:
                raise IngestError(f"Duplicate active sample_id detected: {rec.sample_id}")
            if not rec.is_padding:
                seen_ids.add(rec.sample_id)
            parsed.append(rec)
        return tuple(parsed)

    def pad_to_rectifier_width(
        self,
        records: tuple[CellTelemetry, ...],
        width: int,
        shift_id: str,
        shift_seq: int,
        busbar_bank: str = "PAD-BANK",
    ) -> tuple[CellTelemetry, ...]:
        """Append explicitly tagged padding slots so total length is a multiple of width."""
        if width <= 0:
            raise IngestError("Rectifier alignment width must be positive")
        if not records:
            return ()
        rem = len(records) % width
        if rem == 0:
            return records
        needed = width - rem
        pad_rows = [
            CellTelemetry(
                sample_id=f"PAD-{shift_seq:04d}-{idx:03d}",
                cell_id=f"PAD-CELL-{idx:03d}",
                busbar_bank=busbar_bank,
                shift_id=shift_id,
                shift_seq=shift_seq,
                is_padding=True,
                cathode_amp=0.0,
                cell_voltage_mv=0.0,
                acid_gpl=0.0,
                cu_gpl=0.0,
                electrolyte_temp_c=0.0,
                target_eff_pct=None,
            )
            for idx in range(needed)
        ]
        return records + tuple(pad_rows)

    def ingest_micro_batches(
        self,
        batch_id: str,
        raw_items: Iterable[CellTelemetry | Mapping[str, object]],
        shift_id: str,
        max_shift_seq: int,
        batch_size: int = 32,
        canonical_sort: bool = False,
    ) -> IngestManifest:
        """Ingest records and partition them into fixed-size micro-batch shards."""
        if batch_size <= 0:
            raise IngestError("batch_size must be positive")
        if not batch_id.strip():
            raise IngestError("batch_id must be non-empty")

        records = self.parse_records(raw_items)
        if canonical_sort:
            records = tuple(sorted(records, key=lambda rec: (rec.is_padding, rec.sample_id, rec.cell_id)))

        shards: list[BatchShard] = []
        for idx in range(0, len(records), batch_size):
            chunk = records[idx : idx + batch_size]
            pad_cnt = sum(1 for r in chunk if r.is_padding)
            fut_cnt = sum(1 for r in chunk if (not r.is_padding) and r.shift_seq > max_shift_seq)
            banks = {r.busbar_bank for r in chunk if not r.is_padding}
            bank_label = next(iter(banks)) if len(banks) == 1 else "MIXED"
            shards.append(
                BatchShard(
                    shard_id=f"{batch_id}-mb-{len(shards):04d}",
                    batch_id=batch_id,
                    busbar_bank=bank_label,
                    shift_seq=max_shift_seq,
                    records=chunk,
                    padding_count=pad_cnt,
                    future_window_count=fut_cnt,
                )
            )

        return self._build_manifest(batch_id, shift_id, max_shift_seq, records, tuple(shards))

    def ingest_by_busbar_bank(
        self,
        batch_id: str,
        raw_items: Iterable[CellTelemetry | Mapping[str, object]],
        shift_id: str,
        max_shift_seq: int,
    ) -> IngestManifest:
        """Ingest records and group them into per-busbar-bank shards for parallel reduction."""
        if not batch_id.strip():
            raise IngestError("batch_id must be non-empty")
        records = self.parse_records(raw_items)
        grouped: dict[str, list[CellTelemetry]] = defaultdict(list)
        for rec in records:
            grouped[rec.busbar_bank].append(rec)

        shards: list[BatchShard] = []
        for bank in sorted(grouped):
            chunk = tuple(grouped[bank])
            pad_cnt = sum(1 for r in chunk if r.is_padding)
            fut_cnt = sum(1 for r in chunk if (not r.is_padding) and r.shift_seq > max_shift_seq)
            shards.append(
                BatchShard(
                    shard_id=f"{batch_id}-bank-{bank}",
                    batch_id=batch_id,
                    busbar_bank=bank,
                    shift_seq=max_shift_seq,
                    records=chunk,
                    padding_count=pad_cnt,
                    future_window_count=fut_cnt,
                )
            )

        return self._build_manifest(batch_id, shift_id, max_shift_seq, records, tuple(shards))

    def _build_manifest(
        self,
        batch_id: str,
        shift_id: str,
        max_shift_seq: int,
        records: tuple[CellTelemetry, ...],
        shards: tuple[BatchShard, ...],
    ) -> IngestManifest:
        padding_records = sum(1 for r in records if r.is_padding)
        future_window_records = sum(1 for r in records if (not r.is_padding) and r.shift_seq > max_shift_seq)
        active_records = len(records) - padding_records - future_window_records
        bank_counts: dict[str, int] = defaultdict(int)
        for rec in records:
            if not rec.is_padding and rec.shift_seq <= max_shift_seq:
                bank_counts[rec.busbar_bank] += 1
        digest = compute_payload_digest(records)
        return IngestManifest(
            batch_id=batch_id,
            shift_id=shift_id,
            max_shift_seq=max_shift_seq,
            total_records=len(records),
            active_records=active_records,
            padding_records=padding_records,
            future_window_records=future_window_records,
            bank_counts=dict(sorted(bank_counts.items())),
            payload_digest=digest,
            shards=shards,
        )
