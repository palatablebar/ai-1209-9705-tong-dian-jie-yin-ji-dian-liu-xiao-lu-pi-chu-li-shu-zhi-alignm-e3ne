"""SQLite WAL persistence engine for policy versions, checkpoints, and batch commits."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import sqlite3
import threading
from typing import Iterable

from .contracts import (
    DEFAULT_BIAS,
    DEFAULT_WEIGHTS,
    BatchCommitRecord,
    ChainConflictError,
    ChainNotFoundError,
    ChainSegmentRecord,
    CheckpointSnapshot,
    IdempotencyConflictError,
    LedgerState,
    OptimisticLockError,
    PolicyNotFoundError,
    PolicyVersion,
    QuarantineEventRecord,
    RollbackResult,
    ShiftChainRecord,
    StalePolicyError,
)

_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS policy_versions ("
    "version_id TEXT PRIMARY KEY, seq_no INTEGER NOT NULL UNIQUE,"
    "amp_baseline REAL NOT NULL, amp_scale REAL NOT NULL,"
    "voltage_baseline_mv REAL NOT NULL, voltage_scale_mv REAL NOT NULL,"
    "acid_ref_gpl REAL NOT NULL, cu_ref_gpl REAL NOT NULL, temp_ref_c REAL NOT NULL,"
    "l2_lambda REAL NOT NULL, learning_rate REAL NOT NULL, lr_decay REAL NOT NULL,"
    "grad_clip_norm REAL NOT NULL, short_voltage_mv REAL NOT NULL,"
    "short_amp_ratio REAL NOT NULL, parity_tol REAL NOT NULL,"
    "status TEXT NOT NULL, created_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS checkpoint_snapshots ("
    "snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,"
    "policy_version TEXT NOT NULL REFERENCES policy_versions(version_id),"
    "step_count INTEGER NOT NULL, weights_json TEXT NOT NULL, bias REAL NOT NULL,"
    "accum_digest TEXT NOT NULL, lock_rev INTEGER NOT NULL,"
    "is_active INTEGER NOT NULL, created_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS batch_commits ("
    "batch_id TEXT PRIMARY KEY, shift_id TEXT NOT NULL, shift_seq INTEGER NOT NULL,"
    "policy_version TEXT NOT NULL REFERENCES policy_versions(version_id),"
    "payload_digest TEXT NOT NULL, valid_count INTEGER NOT NULL,"
    "quarantined_cells INTEGER NOT NULL, parity_delta REAL NOT NULL,"
    "commit_status TEXT NOT NULL,"
    "snapshot_id INTEGER REFERENCES checkpoint_snapshots(snapshot_id),"
    "lock_rev INTEGER NOT NULL, created_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS quarantine_events ("
    "event_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id TEXT NOT NULL,"
    "cell_id TEXT NOT NULL, policy_version TEXT NOT NULL, reason TEXT NOT NULL,"
    "measured_voltage_mv REAL NOT NULL, amp_ratio REAL NOT NULL, created_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS ledger_state ("
    "id INTEGER PRIMARY KEY CHECK (id = 1), active_policy_version TEXT NOT NULL,"
    "lock_rev INTEGER NOT NULL, active_shift_seq INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS shift_chains ("
    "chain_id TEXT PRIMARY KEY, shift_id TEXT NOT NULL, shift_seq INTEGER NOT NULL,"
    "policy_version TEXT NOT NULL, status TEXT NOT NULL,"
    "expected_banks_json TEXT NOT NULL, batch_size INTEGER NOT NULL,"
    "anchor_snapshot_id INTEGER NOT NULL, anchor_step INTEGER NOT NULL,"
    "anchor_lock_rev INTEGER NOT NULL, anchor_weights_json TEXT NOT NULL,"
    "anchor_bias REAL NOT NULL, sealed_batch_id TEXT,"
    "created_at TEXT NOT NULL, updated_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS chain_segments ("
    "chain_id TEXT NOT NULL REFERENCES shift_chains(chain_id),"
    "segment_id TEXT NOT NULL, segment_seq INTEGER NOT NULL,"
    "busbar_bank TEXT NOT NULL, payload_digest TEXT NOT NULL,"
    "record_count INTEGER NOT NULL, dropped_count INTEGER NOT NULL,"
    "records_json TEXT NOT NULL, created_at TEXT NOT NULL,"
    "PRIMARY KEY (chain_id, segment_id));"
)
_INSERT_POLICY_SQL = (
    "INSERT INTO policy_versions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)"
)
_INSERT_CKPT_SQL = (
    "INSERT INTO checkpoint_snapshots (policy_version,step_count,weights_json,bias,"
    "accum_digest,lock_rev,is_active,created_at) VALUES (?,?,?,?,?,?,1,?)"
)
_INSERT_QEVENT_SQL = (
    "INSERT INTO quarantine_events (batch_id,cell_id,policy_version,reason,"
    "measured_voltage_mv,amp_ratio,created_at) VALUES (?,?,?,?,?,?,?)"
)
_INSERT_CHAIN_SQL = (
    "INSERT INTO shift_chains (chain_id,shift_id,shift_seq,policy_version,status,"
    "expected_banks_json,batch_size,anchor_snapshot_id,anchor_step,anchor_lock_rev,"
    "anchor_weights_json,anchor_bias,sealed_batch_id,created_at,updated_at) "
    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)"
)
_INSERT_SEGMENT_SQL = (
    "INSERT INTO chain_segments (chain_id,segment_id,segment_seq,busbar_bank,"
    "payload_digest,record_count,dropped_count,records_json,created_at) "
    "VALUES (?,?,?,?,?,?,?,?,?)"
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class RefineryCheckpointDB:
    """Thread-safe SQLite WAL repository managing versioned policies and model checkpoints."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            if self._db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(_SCHEMA_SQL)
            if self._conn.execute("SELECT id FROM ledger_state WHERE id = 1").fetchone() is None:
                now = _utc_now()
                self._conn.execute(
                    _INSERT_POLICY_SQL,
                    ("pol-v1", 1, 32000.0, 500.0, 280.0, 25.0, 185.0, 45.0, 63.5,
                     0.005, 0.08, 0.02, 2.5, 110.0, 1.35, 1e-9, "active", now),
                )
                self._conn.execute(
                    _INSERT_CKPT_SQL,
                    ("pol-v1", 0, json.dumps(list(DEFAULT_WEIGHTS)), DEFAULT_BIAS, "genesis", 1, now),
                )
                self._conn.execute(
                    "INSERT INTO ledger_state VALUES (1, 'pol-v1', 1, 1)"
                )
            self._conn.commit()

    def get_ledger_state(self) -> LedgerState:
        """Return current active policy version, lock revision, and shift watermark."""
        with self._lock:
            row = self._conn.execute(
                "SELECT active_policy_version, lock_rev, active_shift_seq FROM ledger_state WHERE id = 1"
            ).fetchone()
            return LedgerState(row["active_policy_version"], int(row["lock_rev"]), int(row["active_shift_seq"]))

    def get_policy(self, version_id: str) -> PolicyVersion:
        """Load a specific policy version or raise PolicyNotFoundError."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM policy_versions WHERE version_id = ?", (version_id,)).fetchone()
            if row is None:
                raise PolicyNotFoundError(f"Unknown policy version: {version_id}")
            return self._row_to_policy(row)

    def get_active_policy(self) -> PolicyVersion:
        """Return the currently active PolicyVersion."""
        with self._lock:
            return self.get_policy(self.get_ledger_state().active_policy_version)

    def publish_policy(
        self,
        version_id: str,
        *,
        amp_baseline: float = 32000.0,
        amp_scale: float = 500.0,
        voltage_baseline_mv: float = 280.0,
        voltage_scale_mv: float = 25.0,
        acid_ref_gpl: float = 185.0,
        cu_ref_gpl: float = 45.0,
        temp_ref_c: float = 63.5,
        l2_lambda: float = 0.005,
        learning_rate: float = 0.08,
        lr_decay: float = 0.02,
        grad_clip_norm: float = 2.5,
        short_voltage_mv: float = 110.0,
        short_amp_ratio: float = 1.35,
        parity_tol: float = 1e-9,
    ) -> PolicyVersion:
        """Publish a new active policy version and seed a linked checkpoint snapshot."""
        if amp_scale <= 0 or voltage_scale_mv <= 0 or grad_clip_norm <= 0:
            raise ValueError("Scale and clip norm parameters must be positive")
        with self._lock:
            now = _utc_now()
            next_seq = int(self._conn.execute("SELECT COALESCE(MAX(seq_no), 0) AS mx FROM policy_versions").fetchone()["mx"]) + 1
            active_ckpt = self.load_checkpoint()
            superseded = tuple(
                r["version_id"]
                for r in self._conn.execute("SELECT version_id FROM policy_versions WHERE status = 'active'").fetchall()
            )
            self._conn.execute("UPDATE policy_versions SET status = 'superseded' WHERE status = 'active'")
            self._conn.execute(
                _INSERT_POLICY_SQL,
                (version_id, next_seq, amp_baseline, amp_scale, voltage_baseline_mv,
                 voltage_scale_mv, acid_ref_gpl, cu_ref_gpl, temp_ref_c, l2_lambda,
                 learning_rate, lr_decay, grad_clip_norm, short_voltage_mv,
                 short_amp_ratio, parity_tol, "active", now),
            )
            new_rev = self.get_ledger_state().lock_rev + 1
            self._conn.execute("UPDATE checkpoint_snapshots SET is_active = 0 WHERE is_active = 1")
            self._conn.execute(
                _INSERT_CKPT_SQL,
                (version_id, active_ckpt.step_count, json.dumps(list(active_ckpt.weights)),
                 active_ckpt.bias, f"policy-fork:{version_id}", new_rev, now),
            )
            self._conn.execute("UPDATE ledger_state SET active_policy_version = ?, lock_rev = ? WHERE id = 1", (version_id, new_rev))
            self._void_open_shift_chains_locked(superseded, f"policy_superseded_by:{version_id}", now)
            self._conn.commit()
            return self.get_policy(version_id)

    def load_checkpoint(self, policy_version: str | None = None) -> CheckpointSnapshot:
        """Load the latest checkpoint snapshot, optionally filtered by policy_version."""
        with self._lock:
            if policy_version is None:
                row = self._conn.execute("SELECT * FROM checkpoint_snapshots WHERE is_active = 1 ORDER BY snapshot_id DESC LIMIT 1").fetchone()
            else:
                row = self._conn.execute("SELECT * FROM checkpoint_snapshots WHERE policy_version = ? ORDER BY snapshot_id DESC LIMIT 1", (policy_version,)).fetchone()
            if row is None:
                raise PolicyNotFoundError("No checkpoint snapshot found")
            return self._row_to_snapshot(row)

    def commit_batch_checkpoint(
        self,
        *,
        batch_id: str,
        shift_id: str,
        shift_seq: int,
        policy_version: str,
        payload_digest: str,
        valid_count: int,
        quarantined_cells: int,
        parity_delta: float,
        commit_status: str,
        weights: tuple[float, ...],
        bias: float,
        step_count: int,
        accum_digest: str,
        expected_lock_rev: int | None = None,
        quarantine_events: Iterable[tuple[str, str, float, float]] = (),
    ) -> BatchCommitRecord:
        """Atomically commit a batch and optional weight snapshot with idempotency and optimistic lock."""
        with self._lock:
            existing = self._conn.execute("SELECT * FROM batch_commits WHERE batch_id = ?", (batch_id,)).fetchone()
            if existing is not None:
                if existing["payload_digest"] != payload_digest or existing["policy_version"] != policy_version:
                    raise IdempotencyConflictError(f"Batch '{batch_id}' already committed with different digest or policy")
                rec = self._row_to_commit(existing)
                return BatchCommitRecord(**{**rec.__dict__, "idempotent_replay": True})

            state = self.get_ledger_state()
            if policy_version != state.active_policy_version:
                raise StalePolicyError(f"Policy '{policy_version}' is stale; active is '{state.active_policy_version}'")
            if expected_lock_rev is not None and expected_lock_rev != state.lock_rev:
                raise OptimisticLockError(f"Expected lock_rev={expected_lock_rev}, current={state.lock_rev}")

            now = _utc_now()
            new_rev = state.lock_rev + 1
            snapshot_id: int | None = None
            if commit_status == "committed":
                self._conn.execute("UPDATE checkpoint_snapshots SET is_active = 0 WHERE is_active = 1")
                cur = self._conn.execute(
                    _INSERT_CKPT_SQL,
                    (policy_version, step_count, json.dumps(list(weights)), bias, accum_digest, new_rev, now),
                )
                snapshot_id = int(cur.lastrowid)

            self._conn.execute(
                "INSERT INTO batch_commits VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (batch_id, shift_id, shift_seq, policy_version, payload_digest,
                 valid_count, quarantined_cells, parity_delta, commit_status, snapshot_id, new_rev, now),
            )
            for cell_id, reason, measured_mv, amp_ratio in quarantine_events:
                self._conn.execute(_INSERT_QEVENT_SQL, (batch_id, cell_id, policy_version, reason, measured_mv, amp_ratio, now))

            self._conn.execute(
                "UPDATE ledger_state SET lock_rev = ?, active_shift_seq = ? WHERE id = 1",
                (new_rev, max(state.active_shift_seq, shift_seq)),
            )
            self._conn.commit()
            return self._row_to_commit(self._conn.execute("SELECT * FROM batch_commits WHERE batch_id = ?", (batch_id,)).fetchone())

    def rollback_policy(self, target_version: str, reason: str = "manual_rollback") -> RollbackResult:
        """Roll back active policy to target_version and freeze all stale downstream batches."""
        with self._lock:
            target = self.get_policy(target_version)
            later_rows = self._conn.execute(
                "SELECT version_id FROM policy_versions WHERE seq_no > ? ORDER BY seq_no ASC", (target.seq_no,)
            ).fetchall()
            rolled_back = tuple(r["version_id"] for r in later_rows)
            frozen_ids: list[str] = []
            if rolled_back:
                ph = ",".join("?" for _ in rolled_back)
                frozen_rows = self._conn.execute(
                    f"SELECT batch_id FROM batch_commits WHERE policy_version IN ({ph}) AND commit_status != 'retracted_stale'",
                    rolled_back,
                ).fetchall()
                frozen_ids = [r["batch_id"] for r in frozen_rows]
                self._conn.execute(f"UPDATE policy_versions SET status = 'rolled_back' WHERE version_id IN ({ph})", rolled_back)
                self._conn.execute(f"UPDATE batch_commits SET commit_status = 'retracted_stale' WHERE policy_version IN ({ph})", rolled_back)
            self._conn.execute("UPDATE policy_versions SET status = 'active' WHERE version_id = ?", (target_version,))

            restored_row = self._conn.execute(
                "SELECT * FROM checkpoint_snapshots WHERE policy_version = ? ORDER BY snapshot_id DESC LIMIT 1",
                (target_version,),
            ).fetchone()
            if restored_row is None:
                raise PolicyNotFoundError(f"No checkpoint snapshot exists for {target_version}")
            self._conn.execute("UPDATE checkpoint_snapshots SET is_active = 0 WHERE is_active = 1")
            self._conn.execute("UPDATE checkpoint_snapshots SET is_active = 1 WHERE snapshot_id = ?", (restored_row["snapshot_id"],))
            new_rev = self.get_ledger_state().lock_rev + 1
            self._conn.execute("UPDATE ledger_state SET active_policy_version = ?, lock_rev = ? WHERE id = 1", (target_version, new_rev))
            self._conn.execute(_INSERT_QEVENT_SQL, ("ROLLBACK", "POLICY-ROLLBACK", target_version, reason, 0.0, 0.0, _utc_now()))
            voided_chain_ids = self._void_open_shift_chains_locked(rolled_back, f"rollback:{reason}", _utc_now())
            self._conn.commit()
            return RollbackResult(
                target_version,
                rolled_back,
                tuple(frozen_ids),
                self.load_checkpoint(target_version),
                new_rev,
                voided_chain_ids,
            )

    def retract_late_batch(self, batch_id: str, reason: str = "late_batch_retraction") -> int:
        """Mark a late or corrupted batch as retracted_stale and advance lock revision."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM batch_commits WHERE batch_id = ?", (batch_id,)).fetchone()
            if row is None:
                raise KeyError(f"Unknown batch_id: {batch_id}")
            self._conn.execute("UPDATE batch_commits SET commit_status = 'retracted_stale' WHERE batch_id = ?", (batch_id,))
            new_rev = self.get_ledger_state().lock_rev + 1
            self._conn.execute("UPDATE ledger_state SET lock_rev = ? WHERE id = 1", (new_rev,))
            self._conn.execute(_INSERT_QEVENT_SQL, (batch_id, "BATCH-RETRACT", row["policy_version"], reason, 0.0, 0.0, _utc_now()))
            self._conn.commit()
            return new_rev

    def create_shift_chain(
        self,
        *,
        chain_id: str,
        shift_id: str,
        shift_seq: int,
        policy_version: str,
        expected_banks: tuple[str, ...],
        batch_size: int,
        anchor_snapshot_id: int,
        anchor_step: int,
        anchor_lock_rev: int,
        anchor_weights: tuple[float, ...],
        anchor_bias: float,
    ) -> tuple[ShiftChainRecord, bool]:
        """Create a shift continuation chain header; idempotent on identical parameters."""
        with self._lock:
            existing = self._conn.execute(
                "SELECT * FROM shift_chains WHERE chain_id = ?", (chain_id,)
            ).fetchone()
            if existing is not None:
                rec = self._row_to_chain(existing)
                if (
                    rec.shift_id != shift_id
                    or rec.shift_seq != shift_seq
                    or rec.policy_version != policy_version
                    or rec.expected_banks != tuple(expected_banks)
                    or rec.batch_size != batch_size
                ):
                    raise ChainConflictError(
                        f"Shift chain '{chain_id}' already exists with different parameters"
                    )
                return rec, False
            now = _utc_now()
            self._conn.execute(
                _INSERT_CHAIN_SQL,
                (
                    chain_id, shift_id, shift_seq, policy_version, "open",
                    json.dumps(list(expected_banks)), batch_size, anchor_snapshot_id,
                    anchor_step, anchor_lock_rev, json.dumps(list(anchor_weights)),
                    anchor_bias, None, now, now,
                ),
            )
            self._conn.commit()
            return self.get_shift_chain(chain_id), True

    def get_shift_chain(self, chain_id: str) -> ShiftChainRecord:
        """Load a shift chain header or raise ChainNotFoundError."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM shift_chains WHERE chain_id = ?", (chain_id,)
            ).fetchone()
            if row is None:
                raise ChainNotFoundError(f"Unknown shift chain: {chain_id}")
            return self._row_to_chain(row)

    def list_shift_chains(self, status: str | None = None) -> list[ShiftChainRecord]:
        """List shift chains, optionally filtered by lifecycle status."""
        with self._lock:
            if status is None:
                rows = self._conn.execute("SELECT * FROM shift_chains ORDER BY created_at ASC, chain_id ASC").fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM shift_chains WHERE status = ? ORDER BY created_at ASC, chain_id ASC",
                    (status,),
                ).fetchall()
            return [self._row_to_chain(r) for r in rows]

    def insert_chain_segment(
        self,
        *,
        chain_id: str,
        segment_id: str,
        segment_seq: int,
        busbar_bank: str,
        payload_digest: str,
        records_json: str,
        record_count: int,
        dropped_count: int,
    ) -> bool:
        """Persist a chain segment; returns False for idempotent replay, raises on conflict."""
        with self._lock:
            chain = self.get_shift_chain(chain_id)
            if chain.status != "open":
                raise ChainConflictError(
                    f"Cannot append segment to shift chain '{chain_id}' with status '{chain.status}'"
                )
            existing = self._conn.execute(
                "SELECT * FROM chain_segments WHERE chain_id = ? AND segment_id = ?",
                (chain_id, segment_id),
            ).fetchone()
            if existing is not None:
                if existing["payload_digest"] != payload_digest:
                    raise ChainConflictError(
                        f"Segment '{segment_id}' of chain '{chain_id}' replayed with different payload"
                    )
                return False
            now = _utc_now()
            self._conn.execute(
                _INSERT_SEGMENT_SQL,
                (chain_id, segment_id, segment_seq, busbar_bank, payload_digest,
                 record_count, dropped_count, records_json, now),
            )
            self._conn.execute(
                "UPDATE shift_chains SET updated_at = ? WHERE chain_id = ?", (now, chain_id)
            )
            self._conn.commit()
            return True

    def list_chain_segments(self, chain_id: str) -> list[ChainSegmentRecord]:
        """Return persisted segments of a chain in canonical (seq, id) order."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM chain_segments WHERE chain_id = ? ORDER BY segment_seq ASC, segment_id ASC",
                (chain_id,),
            ).fetchall()
            return [
                ChainSegmentRecord(
                    r["chain_id"], r["segment_id"], int(r["segment_seq"]), r["busbar_bank"],
                    r["payload_digest"], int(r["record_count"]), int(r["dropped_count"]),
                    r["records_json"], r["created_at"],
                )
                for r in rows
            ]

    def set_shift_chain_status(
        self,
        chain_id: str,
        status: str,
        *,
        sealed_batch_id: str | None = None,
    ) -> ShiftChainRecord:
        """Transition an open chain to a terminal status ('sealed' or 'void')."""
        if status not in ("sealed", "void"):
            raise ValueError(f"Unsupported terminal chain status: {status}")
        with self._lock:
            chain = self.get_shift_chain(chain_id)
            if chain.status != "open":
                raise ChainConflictError(
                    f"Shift chain '{chain_id}' already terminal with status '{chain.status}'"
                )
            self._conn.execute(
                "UPDATE shift_chains SET status = ?, sealed_batch_id = ?, updated_at = ? WHERE chain_id = ?",
                (status, sealed_batch_id, _utc_now(), chain_id),
            )
            self._conn.commit()
            return self.get_shift_chain(chain_id)

    def void_open_shift_chains(self, policy_versions: Iterable[str], reason: str) -> tuple[str, ...]:
        """Void every open chain bound to one of the given policy versions."""
        with self._lock:
            voided = self._void_open_shift_chains_locked(tuple(policy_versions), reason, _utc_now())
            self._conn.commit()
            return voided

    def _void_open_shift_chains_locked(
        self,
        policy_versions: tuple[str, ...],
        reason: str,
        now: str,
    ) -> tuple[str, ...]:
        """Void open chains of the given versions; caller must hold the lock and commit."""
        if not policy_versions:
            return ()
        ph = ",".join("?" for _ in policy_versions)
        rows = self._conn.execute(
            f"SELECT chain_id, policy_version FROM shift_chains WHERE status = 'open' AND policy_version IN ({ph})",
            policy_versions,
        ).fetchall()
        if not rows:
            return ()
        self._conn.execute(
            f"UPDATE shift_chains SET status = 'void', updated_at = ? WHERE status = 'open' AND policy_version IN ({ph})",
            (now, *policy_versions),
        )
        for row in rows:
            self._conn.execute(
                _INSERT_QEVENT_SQL,
                (row["chain_id"], "CHAIN-VOID", row["policy_version"], reason, 0.0, 0.0, now),
            )
        return tuple(r["chain_id"] for r in rows)

    def list_commits(self, limit: int = 50) -> list[BatchCommitRecord]:
        """Return recent batch commits ordered newest first."""
        with self._lock:
            rows = self._conn.execute("SELECT * FROM batch_commits ORDER BY lock_rev DESC LIMIT ?", (limit,)).fetchall()
            return [self._row_to_commit(r) for r in rows]

    def list_quarantine_events(self, limit: int = 50) -> list[QuarantineEventRecord]:
        """Return recent short-circuit and rollback audit events."""
        with self._lock:
            rows = self._conn.execute("SELECT * FROM quarantine_events ORDER BY event_id DESC LIMIT ?", (limit,)).fetchall()
            return [
                QuarantineEventRecord(int(r["event_id"]), r["batch_id"], r["cell_id"], r["policy_version"],
                                      r["reason"], float(r["measured_voltage_mv"]), float(r["amp_ratio"]), r["created_at"])
                for r in rows
            ]

    @staticmethod
    def _row_to_chain(row: sqlite3.Row) -> ShiftChainRecord:
        return ShiftChainRecord(
            row["chain_id"], row["shift_id"], int(row["shift_seq"]), row["policy_version"],
            row["status"], tuple(json.loads(row["expected_banks_json"])), int(row["batch_size"]),
            int(row["anchor_snapshot_id"]), int(row["anchor_step"]), int(row["anchor_lock_rev"]),
            tuple(float(v) for v in json.loads(row["anchor_weights_json"])), float(row["anchor_bias"]),
            row["sealed_batch_id"], row["created_at"], row["updated_at"],
        )

    @staticmethod
    def _row_to_policy(row: sqlite3.Row) -> PolicyVersion:
        return PolicyVersion(
            row["version_id"], int(row["seq_no"]), float(row["amp_baseline"]), float(row["amp_scale"]),
            float(row["voltage_baseline_mv"]), float(row["voltage_scale_mv"]), float(row["acid_ref_gpl"]),
            float(row["cu_ref_gpl"]), float(row["temp_ref_c"]), float(row["l2_lambda"]),
            float(row["learning_rate"]), float(row["lr_decay"]), float(row["grad_clip_norm"]),
            float(row["short_voltage_mv"]), float(row["short_amp_ratio"]), float(row["parity_tol"]),
            row["status"], row["created_at"],
        )

    @staticmethod
    def _row_to_snapshot(row: sqlite3.Row) -> CheckpointSnapshot:
        return CheckpointSnapshot(
            int(row["snapshot_id"]), row["policy_version"], int(row["step_count"]),
            tuple(float(v) for v in json.loads(row["weights_json"])), float(row["bias"]),
            row["accum_digest"], int(row["lock_rev"]), bool(row["is_active"]), row["created_at"],
        )

    @staticmethod
    def _row_to_commit(row: sqlite3.Row) -> BatchCommitRecord:
        return BatchCommitRecord(
            row["batch_id"], row["shift_id"], int(row["shift_seq"]), row["policy_version"],
            row["payload_digest"], int(row["valid_count"]), int(row["quarantined_cells"]),
            float(row["parity_delta"]), row["commit_status"],
            int(row["snapshot_id"]) if row["snapshot_id"] is not None else None,
            int(row["lock_rev"]), row["created_at"],
        )
