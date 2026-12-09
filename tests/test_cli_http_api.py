"""Unit tests for HTTP API dispatch, live socket smoke check, and CLI subcommands."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import threading
import unittest
import urllib.request

from cathode_eff_batch.amp_bench_suite import generate_tankhouse_batch
from cathode_eff_batch.cli import main as cli_main
from cathode_eff_batch.http_api import CathodeHTTPApp, create_server


class TestCliHttpApi(unittest.TestCase):
    def setUp(self) -> None:
        self.app = CathodeHTTPApp(":memory:")

    def tearDown(self) -> None:
        self.app.close()

    def test_healthz_routes_and_not_found_dispatch(self) -> None:
        code, health = self.app.dispatch("GET", "/healthz")
        self.assertEqual(code, 200)
        self.assertEqual(health["status"], "ok")

        code_r, routes = self.app.dispatch("GET", "/routes")
        self.assertEqual(code_r, 200)
        self.assertIn("POST /api/v1/cathode/batches", routes["routes"])

        code_404, err = self.app.dispatch("GET", "/api/v1/unknown")
        self.assertEqual(code_404, 404)
        self.assertEqual(err["error"], "not_found")

    def test_post_batches_state_and_audit_dispatch(self) -> None:
        rows = [r.to_dict() for r in generate_tankhouse_batch(10, seed=5, include_shorted=1, include_padding=2)]
        body = json.dumps(
            {
                "batch_id": "HTTP-B1",
                "shift_id": "SHIFT-1",
                "shift_seq": 1,
                "batch_size": 4,
                "samples": rows,
            }
        ).encode("utf-8")
        code, res = self.app.dispatch("POST", "/api/v1/cathode/batches", body)
        self.assertEqual(code, 200)
        self.assertTrue(res["accepted"])
        self.assertEqual(res["quarantined_cells"], 1)

        s_code, state = self.app.dispatch("GET", "/api/v1/cathode/state")
        self.assertEqual(s_code, 200)
        self.assertEqual(state["commit_counts"]["committed"], 1)

        a_code, audit = self.app.dispatch("GET", "/api/v1/cathode/audit?limit=10")
        self.assertEqual(a_code, 200)
        self.assertEqual(len(audit["recent_commits"]), 1)

    def test_post_rollback_dispatch_and_conflict_handling(self) -> None:
        self.app.reconciler.publish_policy("pol-v2", amp_baseline=32100.0)
        rows = [r.to_dict() for r in generate_tankhouse_batch(6, seed=6, shift_seq=2)]
        body_v2 = json.dumps(
            {
                "batch_id": "HTTP-V2",
                "shift_id": "SHIFT-2",
                "shift_seq": 2,
                "policy_version": "pol-v2",
                "samples": rows,
            }
        ).encode("utf-8")
        self.assertEqual(self.app.dispatch("POST", "/api/v1/cathode/batches", body_v2)[0], 200)

        rb_body = json.dumps({"target_version": "pol-v1", "reason": "api_test"}).encode("utf-8")
        rb_code, rb_res = self.app.dispatch("POST", "/api/v1/cathode/policies/rollback", rb_body)
        self.assertEqual(rb_code, 200)
        self.assertIn("HTTP-V2", rb_res["frozen_batch_ids"])

        stale_code, stale_res = self.app.dispatch("POST", "/api/v1/cathode/batches", body_v2)
        self.assertEqual(stale_code, 409)
        self.assertEqual(stale_res["error"], "conflict")

    def test_bad_request_and_missing_rollback_target(self) -> None:
        bad_code, _ = self.app.dispatch("POST", "/api/v1/cathode/batches", b"{bad-json")
        self.assertEqual(bad_code, 400)
        miss_code, _ = self.app.dispatch(
            "POST",
            "/api/v1/cathode/policies/rollback",
            json.dumps({"target_version": "pol-unknown"}).encode("utf-8"),
        )
        self.assertEqual(miss_code, 404)

    def test_ephemeral_port_http_server_smoke(self) -> None:
        server = create_server(host="127.0.0.1", port=0, db_path=":memory:")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            server.app.close()
            thread.join(timeout=2)

    def test_cli_demo_bench_and_fault_replay(self) -> None:
        for cmd in (["demo"], ["bench", "--items", "200", "--batch-size", "25"], ["fuzz", "--seed", "13"]):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(cmd)
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertIsInstance(parsed, dict)


if __name__ == "__main__":
    unittest.main()
