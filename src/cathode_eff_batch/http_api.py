"""Standard-library HTTP diagnostic and reconciliation API for cathode_eff_batch."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from cathode_eff_batch.cathode_reconciler import CathodeReconcilerService
from cathode_eff_batch.refinery_ckpt_db import (
    IdempotencyConflictError,
    OptimisticLockError,
    PolicyNotFoundError,
    RefineryCheckpointDB,
    StalePolicyError,
)
from cathode_eff_batch.tankhouse_ingest import IngestError

REGISTERED_ROUTES: tuple[str, ...] = (
    "GET /healthz",
    "GET /routes",
    "GET /api/v1/cathode/state",
    "POST /api/v1/cathode/batches",
    "POST /api/v1/cathode/policies/rollback",
    "GET /api/v1/cathode/audit",
)


class CathodeHTTPApp:
    """Method-and-path HTTP dispatcher backed by CathodeReconcilerService."""

    def __init__(self, db_path: str = ":memory:") -> None:
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db = RefineryCheckpointDB(db_path)
        self.reconciler = CathodeReconcilerService(db=self.db)

    def close(self) -> None:
        """Close the underlying SQLite ledger."""
        self.db.close()

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        """Route an HTTP request and return (status_code, json_payload)."""
        parsed = urlparse(raw_path)
        path = parsed.path
        query = parse_qs(parsed.query)
        upper_method = method.upper()

        try:
            if upper_method == "GET" and path == "/healthz":
                state = self.db.get_ledger_state()
                return int(HTTPStatus.OK), {
                    "status": "ok",
                    "service": "cathode_eff_batch",
                    "policy_version": state.active_policy_version,
                    "lock_rev": state.lock_rev,
                }

            if upper_method == "GET" and path == "/routes":
                return int(HTTPStatus.OK), {"routes": list(REGISTERED_ROUTES)}

            if upper_method == "GET" and path == "/api/v1/cathode/state":
                return int(HTTPStatus.OK), self.reconciler.get_state_summary().to_dict()

            if upper_method == "GET" and path == "/api/v1/cathode/audit":
                limit_raw = query.get("limit", ["30"])[0]
                limit = max(1, min(200, int(limit_raw)))
                return int(HTTPStatus.OK), self.reconciler.get_audit_summary(limit=limit).to_dict()

            if upper_method == "POST" and path == "/api/v1/cathode/batches":
                payload = self._parse_json_object(body)
                return self._handle_post_batch(payload)

            if upper_method == "POST" and path == "/api/v1/cathode/policies/rollback":
                payload = self._parse_json_object(body)
                return self._handle_post_rollback(payload)

            return int(HTTPStatus.NOT_FOUND), {
                "error": "not_found",
                "method": upper_method,
                "path": path,
            }
        except (IngestError, ValueError, TypeError, json.JSONDecodeError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": "bad_request", "detail": str(exc)}
        except (OptimisticLockError, StalePolicyError, IdempotencyConflictError) as exc:
            return int(HTTPStatus.CONFLICT), {"error": "conflict", "detail": str(exc)}
        except (PolicyNotFoundError, KeyError) as exc:
            return int(HTTPStatus.NOT_FOUND), {"error": "not_found", "detail": str(exc)}

    def _handle_post_batch(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        batch_id = payload.get("batch_id")
        shift_id = payload.get("shift_id")
        shift_seq = payload.get("shift_seq")
        samples = payload.get("samples")
        if not isinstance(batch_id, str) or not batch_id.strip():
            raise ValueError("batch_id must be a non-empty string")
        if not isinstance(shift_id, str) or not shift_id.strip():
            raise ValueError("shift_id must be a non-empty string")
        if isinstance(shift_seq, bool) or not isinstance(shift_seq, int) or shift_seq < 0:
            raise ValueError("shift_seq must be a non-negative integer")
        if not isinstance(samples, list):
            raise ValueError("samples must be a JSON array")

        batch_size = int(payload.get("batch_size", 16))
        expected_lock_rev = payload.get("expected_lock_rev")
        if expected_lock_rev is not None and (
            isinstance(expected_lock_rev, bool) or not isinstance(expected_lock_rev, int)
        ):
            raise ValueError("expected_lock_rev must be an integer when provided")
        policy_version = payload.get("policy_version")
        if policy_version is not None and not isinstance(policy_version, str):
            raise ValueError("policy_version must be a string when provided")

        report = self.reconciler.process_batch(
            batch_id=batch_id.strip(),
            shift_id=shift_id.strip(),
            shift_seq=shift_seq,
            raw_samples=samples,
            batch_size=batch_size,
            expected_lock_rev=expected_lock_rev,
            policy_version=policy_version,
        )
        return int(HTTPStatus.OK), report.to_dict()

    def _handle_post_rollback(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        target_version = payload.get("target_version")
        if not isinstance(target_version, str) or not target_version.strip():
            raise ValueError("target_version must be a non-empty string")
        reason = str(payload.get("reason", "http_rollback"))
        result = self.reconciler.rollback_policy(target_version.strip(), reason=reason)
        return int(HTTPStatus.OK), {
            "target_version": result.target_version,
            "rolled_back_versions": list(result.rolled_back_versions),
            "frozen_batch_ids": list(result.frozen_batch_ids),
            "restored_snapshot": result.restored_snapshot.to_dict(),
            "new_lock_rev": result.new_lock_rev,
        }

    @staticmethod
    def _parse_json_object(body: bytes) -> dict[str, Any]:
        if not body:
            raise ValueError("Request body cannot be empty")
        decoded = json.loads(body.decode("utf-8"))
        if not isinstance(decoded, dict):
            raise ValueError("Request body must be a JSON object")
        return decoded


class CathodeHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer bound to a CathodeHTTPApp instance."""

    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], app: CathodeHTTPApp) -> None:
        self.app = app
        super().__init__(server_address, _CathodeRequestHandler)


class _CathodeRequestHandler(BaseHTTPRequestHandler):
    server: CathodeHTTPServer

    def log_message(self, format: str, *args: object) -> None:
        return

    def do_GET(self) -> None:
        self._dispatch_request("GET")

    def do_POST(self) -> None:
        self._dispatch_request("POST")

    def _dispatch_request(self, method: str) -> None:
        content_len = int(self.headers.get("Content-Length", "0") or "0")
        body = self.rfile.read(content_len) if content_len > 0 else b""
        status, payload = self.server.app.dispatch(method, self.path, body)
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def create_server(host: str = "0.0.0.0", port: int = 8000, db_path: str = ":memory:") -> CathodeHTTPServer:
    """Create a configured CathodeHTTPServer ready for serve_forever()."""
    app = CathodeHTTPApp(db_path=db_path)
    return CathodeHTTPServer((host, port), app)
