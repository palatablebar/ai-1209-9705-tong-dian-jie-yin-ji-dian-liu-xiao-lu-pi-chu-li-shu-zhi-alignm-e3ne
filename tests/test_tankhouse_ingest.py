"""Unit tests for tankhouse_ingest batch parsing, padding alignment, and shard splitting."""

from __future__ import annotations

import unittest

from cathode_eff_batch.tankhouse_ingest import (
    IngestError,
    TankhouseIngestService,
    build_telemetry,
    compute_payload_digest,
    is_sentinel_reading,
)


def _sample_dict(idx: int, bank: str = "BANK-A", shift_seq: int = 1, is_padding: bool = False) -> dict[str, object]:
    return {
        "sample_id": f"SMP-{idx:03d}",
        "cell_id": f"CELL-{idx:03d}",
        "busbar_bank": bank,
        "shift_id": f"SHIFT-{shift_seq}",
        "shift_seq": shift_seq,
        "is_padding": is_padding,
        "cathode_amp": 32000.0 + idx,
        "cell_voltage_mv": 280.0 + idx * 0.5,
        "acid_gpl": 185.0,
        "cu_gpl": 45.0,
        "electrolyte_temp_c": 63.5,
        "target_eff_pct": 96.5,
    }


class TestTankhouseIngest(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = TankhouseIngestService()

    def test_parse_and_reject_duplicate_active_sample_id(self) -> None:
        rows = [_sample_dict(1), _sample_dict(1)]
        with self.assertRaises(IngestError):
            self.svc.parse_records(rows)

    def test_reject_invalid_shift_seq_and_non_numeric_amp(self) -> None:
        bad_shift = _sample_dict(1, shift_seq=-1)
        with self.assertRaises(IngestError):
            build_telemetry(bad_shift)
        bad_amp = _sample_dict(2)
        bad_amp["cathode_amp"] = "invalid"
        with self.assertRaises(IngestError):
            build_telemetry(bad_amp)

    def test_pad_to_rectifier_width_tags_padding_slots(self) -> None:
        records = self.svc.parse_records([_sample_dict(i) for i in range(5)])
        padded = self.svc.pad_to_rectifier_width(records, width=4, shift_id="SHIFT-1", shift_seq=1)
        self.assertEqual(len(padded), 8)
        self.assertEqual(sum(1 for r in padded if r.is_padding), 3)
        self.assertEqual(sum(1 for r in padded if not r.is_padding), 5)

    def test_ingest_micro_batches_tracks_padding_and_future_window(self) -> None:
        raw = [
            _sample_dict(1, shift_seq=1),
            _sample_dict(2, shift_seq=1),
            _sample_dict(3, shift_seq=4),
            _sample_dict(4, shift_seq=1, is_padding=True),
        ]
        manifest = self.svc.ingest_micro_batches("B-01", raw, "SHIFT-1", max_shift_seq=1, batch_size=2)
        self.assertEqual(manifest.total_records, 4)
        self.assertEqual(manifest.active_records, 2)
        self.assertEqual(manifest.padding_records, 1)
        self.assertEqual(manifest.future_window_records, 1)
        self.assertEqual(len(manifest.shards), 2)

    def test_ingest_by_busbar_bank_groups_deterministically(self) -> None:
        raw = [
            _sample_dict(1, bank="BANK-B"),
            _sample_dict(2, bank="BANK-A"),
            _sample_dict(3, bank="BANK-B"),
        ]
        manifest = self.svc.ingest_by_busbar_bank("B-02", raw, "SHIFT-1", max_shift_seq=1)
        self.assertEqual([s.busbar_bank for s in manifest.shards], ["BANK-A", "BANK-B"])
        self.assertEqual(manifest.bank_counts, {"BANK-A": 1, "BANK-B": 2})

    def test_payload_digest_permutation_invariance_and_sentinel_helper(self) -> None:
        recs_a = self.svc.parse_records([_sample_dict(1), _sample_dict(2), _sample_dict(3)])
        recs_b = (recs_a[2], recs_a[0], recs_a[1])
        self.assertEqual(compute_payload_digest(recs_a), compute_payload_digest(recs_b))
        self.assertTrue(is_sentinel_reading(-9999.0))
        self.assertTrue(is_sentinel_reading(float("nan")))
        self.assertFalse(is_sentinel_reading(32000.0))


if __name__ == "__main__":
    unittest.main()
