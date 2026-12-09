"""Command-line interface for demo diagnostics, benchmarks, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from cathode_eff_batch.amp_bench_suite import AmpBenchSuiteService, generate_tankhouse_batch
from cathode_eff_batch.cathode_reconciler import CathodeReconcilerService
from cathode_eff_batch.http_api import create_server
from cathode_eff_batch.refinery_ckpt_db import RefineryCheckpointDB


def run_demo(db_path: str = ":memory:") -> dict[str, object]:
    """Execute end-to-end copper tankhouse batch reconciliation and five-way verification."""
    db = RefineryCheckpointDB(db_path)
    try:
        reconciler = CathodeReconcilerService(db=db)
        bench = AmpBenchSuiteService()

        samples = generate_tankhouse_batch(
            48,
            shift_id="SHIFT-20261209-A",
            shift_seq=1,
            seed=7,
            include_padding=4,
            include_sentinels=2,
            include_shorted=2,
            include_future_shift=3,
        )
        policy = db.get_active_policy()
        ckpt = db.load_checkpoint(policy.version_id)
        eq_report = bench.verify_five_way_equivalence(samples, policy, ckpt, micro_batch_size=7, seed=7)
        rec_report = reconciler.process_batch(
            batch_id="DEMO-SHIFT-001",
            shift_id="SHIFT-20261209-A",
            shift_seq=1,
            raw_samples=samples,
            batch_size=8,
        )
        state = reconciler.get_state_summary()
        return {
            "demo_batch": rec_report.to_dict(),
            "five_way_equivalence": eq_report.to_dict(),
            "ledger_state": {
                "active_policy_version": state.active_policy["version_id"],
                "lock_rev": state.lock_rev,
                "commit_counts": state.commit_counts,
            },
        }
    finally:
        db.close()


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for cathode_eff_batch CLI subcommands."""
    parser = argparse.ArgumentParser(
        prog="cathode_eff_batch.cli",
        description="Copper electrorefining cathode efficiency batch alignment CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end diagnostic batch reconciliation")
    p_demo.add_argument("--db", default=":memory:", help="SQLite ledger path (default :memory:)")

    p_bench = sub.add_parser("bench", help="Run linear latency and tracemalloc memory benchmark")
    p_bench.add_argument("--items", type=int, default=1500, help="Number of cell samples")
    p_bench.add_argument("--batch-size", type=int, default=50, help="Micro-batch size")

    p_fault = sub.add_parser(
        "fault-replay",
        aliases=["fuzz"],
        help="Run adversarial numerical, masking, and policy rollback replay suite",
    )
    p_fault.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed")

    p_serve = sub.add_parser("serve", help="Start HTTP diagnostic API server")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port")
    p_serve.add_argument(
        "--db",
        default=os.environ.get("CATHODE_DB_PATH", ":memory:"),
        help="SQLite ledger path",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit status."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        payload = run_demo(db_path=args.db)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if args.command == "bench":
        suite = AmpBenchSuiteService()
        report = suite.run_linear_bench(items=args.items, batch_size=args.batch_size)
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0 if (report.linear_ok and report.chain_linear_ok) else 1

    if args.command in {"fault-replay", "fuzz"}:
        suite = AmpBenchSuiteService()
        report = suite.run_fault_replay(seed=args.seed)
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0 if report.all_passed else 1

    if args.command == "serve":
        server = create_server(host=args.host, port=args.port, db_path=args.db)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            server.app.close()
        return 0

    parser.print_help(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
