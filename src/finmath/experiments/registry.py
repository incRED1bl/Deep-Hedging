"""Persist and resume the 4 × 5 × 50 experiment matrix on fixture seeds."""

# AI assistance: OpenAI ChatGPT. Matrix and seed conventions: research protocol #1.
import argparse
import hashlib
import json
import math
import re
import shutil
import sqlite3
import subprocess
from collections.abc import Callable, Iterator
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from typing import NotRequired, TypedDict
from uuid import uuid4

from finmath.data_release import read_seeds, sha256_file
from finmath.metrics import METRICS_SCHEMA_VERSION

POLICIES = ("bs", "leland", "band", "dl")
COST_BPS = (0, 5, 10, 20, 40)
FIXTURE_SEEDS = range(1000, 2000)
SCHEMA = """
CREATE TABLE IF NOT EXISTS provenance (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    manifest_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    ordinal INTEGER PRIMARY KEY,
    policy TEXT NOT NULL,
    cost_bps INTEGER NOT NULL,
    seed TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'done', 'failed')),
    attempts INTEGER NOT NULL DEFAULT 0,
    metrics_json TEXT,
    aggregates_json TEXT,
    elapsed_seconds REAL,
    error TEXT,
    UNIQUE (policy, cost_bps, seed)
);
CREATE TABLE IF NOT EXISTS run_errors (
    ordinal INTEGER NOT NULL REFERENCES runs(ordinal),
    attempt INTEGER NOT NULL,
    reason TEXT NOT NULL,
    PRIMARY KEY (ordinal, attempt)
);
"""


class SimulatorProvenance(TypedDict):
    commit: str
    executable_sha256: str
    build: NotRequired[object]


@dataclass(frozen=True)
class Run:
    ordinal: int
    policy: str
    cost_bps: int
    seed: int


@dataclass(frozen=True)
class Outcome:
    metrics: dict
    aggregates: list[dict]


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def fixture_plan(seeds: list[int]) -> Iterator[Run]:
    if (
        len(seeds) != 50
        or len(set(seeds)) != 50
        or any(type(seed) is not int or seed not in FIXTURE_SEEDS for seed in seeds)
    ):
        raise ValueError("expected 50 distinct seeds in the fixture range 1000–1999")
    for ordinal, (policy, cost_bps, seed) in enumerate(product(POLICIES, COST_BPS, seeds)):
        yield Run(ordinal, policy, cost_bps, seed)


def initialize(
    db: Path,
    *,
    seeds: list[int],
    commit: str,
    config: dict,
    data_hash: str,
    model_hash: str,
    simulator: SimulatorProvenance | None = None,
    hedge_orders: bool = False,
) -> None:
    if re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        raise ValueError("expected a full Git commit SHA")
    if any(re.fullmatch(r"[0-9a-f]{64}", value) is None for value in (data_hash, model_hash)):
        raise ValueError("expected SHA256 data and model digests")
    if not isinstance(config, dict):
        raise ValueError("expected a JSON object for the scenario config")
    if hedge_orders and simulator is None:
        raise ValueError("hedge order diagnostics require a market simulator")
    rows = [(run.ordinal, run.policy, run.cost_bps, str(run.seed)) for run in fixture_plan(seeds)]
    if simulator is not None and (
        set(simulator) - {"build"} != {"commit", "executable_sha256"}
        or re.fullmatch(r"[0-9a-f]{40}", simulator["commit"]) is None
        or re.fullmatch(r"[0-9a-f]{64}", simulator["executable_sha256"]) is None
    ):
        raise ValueError("expected the market simulator commit and executable SHA256")
    if simulator is not None and "build" in simulator:
        _validate_build_info(simulator["build"])
    manifest = _json(
        {
            "schema_version": 1,
            "split": "fixtures",
            "commit": commit,
            "config": config,
            "data_hash": data_hash,
            "model_hash": model_hash,
            "seeds": [str(seed) for seed in seeds],
            **({"hedge_orders": True} if hedge_orders else {}),
            **(
                {"simulator": simulator, "metrics_schema_version": METRICS_SCHEMA_VERSION}
                if simulator is not None
                else {}
            ),
        }
    )
    db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db, timeout=30)) as connection, connection:
        connection.executescript(SCHEMA)
        connection.execute("BEGIN IMMEDIATE")
        previous = connection.execute("SELECT manifest_json FROM provenance WHERE id=1").fetchone()
        if previous is None:
            connection.execute("INSERT INTO provenance VALUES (1, ?)", (manifest,))
            connection.executemany(
                "INSERT INTO runs (ordinal, policy, cost_bps, seed) VALUES (?, ?, ?, ?)", rows
            )
        elif previous[0] != manifest:
            raise ValueError("registry provenance differs; use a separate database for this plan")
        saved = connection.execute(
            "SELECT ordinal, policy, cost_bps, seed FROM runs ORDER BY ordinal"
        ).fetchall()
        if saved != rows:
            raise ValueError("registry matrix does not match the planned combinations")


def _worker_path(db: Path, worker: bytes) -> Path:
    return db.parent / f".finmath-worker-{worker.hex()}.sqlite"


@contextmanager
def _worker(db: Path) -> Iterator[bytes]:
    worker = uuid4().bytes
    path = _worker_path(db, worker)
    # SQLite releases this private lock on connection close, including process death.
    try:
        with closing(sqlite3.connect(path)) as lock:
            lock.execute("BEGIN IMMEDIATE")
            yield worker
    finally:
        path.unlink(missing_ok=True)


def _worker_active(db: Path, worker: bytes) -> bool:
    path = _worker_path(db, worker)
    with closing(sqlite3.connect(path, timeout=0)) as probe:
        try:
            probe.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as error:
            if error.sqlite_errorcode == sqlite3.SQLITE_BUSY:
                return True
            raise
    path.unlink(missing_ok=True)
    return False


def _claim_runs(
    conn: sqlite3.Connection, db: Path, worker: bytes, retry_failed: bool
) -> Iterator[Run]:
    # Create the auxiliary table on first use, including direct resumes of older databases.
    conn.execute(
        "CREATE TABLE IF NOT EXISTS run_claims ("
        "ordinal INTEGER PRIMARY KEY REFERENCES runs(ordinal), worker BLOB NOT NULL)"
    )
    candidates = conn.execute(
        "SELECT ordinal, policy, cost_bps, seed, attempts FROM runs "
        "WHERE status='pending' OR (? AND status='failed') ORDER BY seed, cost_bps, policy",
        (retry_failed,),
    ).fetchall()
    while candidates:
        deferred = []
        for candidate in candidates:
            ordinal, policy, cost_bps, seed, attempts = candidate
            with conn:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT worker FROM runs LEFT JOIN run_claims USING (ordinal) "
                    "WHERE ordinal=? AND attempts=? "
                    "AND (status='pending' OR (? AND status='failed'))",
                    (ordinal, attempts, retry_failed),
                ).fetchone()
                if row is None:
                    continue
                if row[0] is not None and _worker_active(db, row[0]):
                    deferred.append(candidate)
                    continue
                conn.execute(
                    "INSERT INTO run_claims (ordinal, worker) VALUES (?, ?) "
                    "ON CONFLICT(ordinal) DO UPDATE SET worker=excluded.worker",
                    (ordinal, worker),
                )
            yield Run(ordinal, policy, cost_bps, int(seed))
        candidates = deferred
        if candidates:
            sleep(0.1)


def run_pending(
    db: Path,
    execute: Callable[[Run], Outcome],
    *,
    retry_failed: bool = False,
    limit: int | None = None,
) -> dict[str, int]:
    if limit is not None and limit < 1:
        raise ValueError("run limit must be positive")
    db = db.resolve()
    with (
        closing(sqlite3.connect(db.as_uri() + "?mode=rw", uri=True, timeout=30)) as conn,
        _worker(db) as worker,
    ):
        for attempted, run in enumerate(_claim_runs(conn, db, worker, retry_failed), start=1):
            start = perf_counter()
            reason = None
            try:
                result = execute(run)
                for key in ("annualized_realized_volatility", "executed_shares_per_day"):
                    value = result.metrics[key]
                    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                        raise ValueError(f"invalid {key}: {value!r}")
                metrics, aggregates = _json(result.metrics), _json(result.aggregates)
            except Exception as error:
                reason = f"{type(error).__name__}: {error}"
            elapsed = perf_counter() - start
            with conn:
                released = conn.execute(
                    "DELETE FROM run_claims WHERE ordinal=? AND worker=?", (run.ordinal, worker)
                )
                if released.rowcount != 1:
                    raise RuntimeError(f"worker lost its claim on cell {run.ordinal}")
                if reason is None:
                    conn.execute(
                        """UPDATE runs SET status='done', attempts=attempts+1,
                           metrics_json=?, aggregates_json=?, elapsed_seconds=?, error=NULL
                           WHERE ordinal=?""",
                        (metrics, aggregates, elapsed, run.ordinal),
                    )
                else:
                    conn.execute(
                        "INSERT INTO run_errors "
                        "SELECT ordinal, attempts+1, ? FROM runs WHERE ordinal=?",
                        (reason, run.ordinal),
                    )
                    conn.execute(
                        """UPDATE runs SET status='failed', attempts=attempts+1,
                           elapsed_seconds=?, error=? WHERE ordinal=?""",
                        (elapsed, reason, run.ordinal),
                    )
            if attempted == limit:
                break
        return dict(conn.execute("SELECT status, COUNT(*) FROM runs GROUP BY status"))


def _fixture(run: Run) -> Outcome:
    return Outcome(
        metrics={
            "annualized_realized_volatility": (run.seed % 17) / 100,
            "executed_shares_per_day": float(run.seed % 13),
            "net_pnl_observed": -float(run.cost_bps),
        },
        aggregates=[{"observed_day": 1, "executed_shares": run.seed % 13}],
    )


def _read_build_info(executable: Path) -> object:
    try:
        result = subprocess.run(
            [executable, "--build-info"], capture_output=True, text=True, check=True, timeout=10
        )
        return json.loads(result.stdout)
    except (subprocess.SubprocessError, ValueError) as error:
        raise ValueError(f"could not read market simulator build info: {error}") from error


def _validate_build_info(build: object) -> None:
    match build:
        case {
            "rustc_version": str() as rustc_version,
            "target": str() as target,
            "profile": {
                "base": "release" | "debug",
                "opt_level": "0" | "1" | "2" | "3" | "s" | "z",
                "debug_info": bool(),
                "debug_assertions": bool(),
            },
        } if rustc_version.startswith("rustc ") and target.strip():
            return
    raise ValueError(
        "expected Rust compiler, target, and profile settings from the market simulator"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--seeds", type=Path, required=True, help="fixture seeds only")
    parser.add_argument("--config", type=Path, required=True, help="fixture scenario JSON")
    parser.add_argument("--data", type=Path, required=True, help="fixture data artifact")
    parser.add_argument("--model", type=Path, required=True, help="fixture model artifact")
    parser.add_argument("--commit", required=True)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--market-executable", type=Path, help="built Rust run_scenario fixture")
    parser.add_argument("--simulator-commit", help="Git commit used to build --market-executable")
    parser.add_argument(
        "--record-build-info", action="store_true", help="record embedded Rust build provenance"
    )
    parser.add_argument(
        "--hedge-orders", action="store_true", help="collect Rust hedge order metrics"
    )
    parser.add_argument("--limit", type=int, help="maximum runs to attempt on this invocation")
    args = parser.parse_args(argv)
    if (args.market_executable is None) != (args.simulator_commit is None):
        parser.error("--market-executable and --simulator-commit must be supplied together")
    if args.record_build_info and args.market_executable is None:
        parser.error("--record-build-info requires --market-executable")
    if args.hedge_orders and args.market_executable is None:
        parser.error("--hedge-orders requires --market-executable")
    try:
        with ExitStack() as resources:
            config = json.loads(args.config.read_text(encoding="utf-8"))
            model = args.model.read_bytes()
            execute = _fixture
            simulator: SimulatorProvenance | None = None
            if args.market_executable is not None:
                from finmath.experiments.market_fixture import run_market_fixture

                executable_dir = Path(
                    resources.enter_context(TemporaryDirectory(prefix="hedging-bin-"))
                )
                executable = executable_dir / args.market_executable.name
                shutil.copyfile(args.market_executable, executable)
                executable.chmod(0o500)
                simulator = {
                    "commit": args.simulator_commit,
                    "executable_sha256": sha256_file(executable),
                }
                if args.record_build_info:
                    simulator["build"] = _read_build_info(executable)

                def execute(run: Run) -> Outcome:
                    return Outcome(
                        *run_market_fixture(
                            executable, model, config, run, hedge_orders=args.hedge_orders
                        )
                    )

            initialize(
                args.database,
                seeds=read_seeds(args.seeds),
                commit=args.commit,
                config=config,
                data_hash=sha256_file(args.data),
                model_hash=hashlib.sha256(model).hexdigest(),
                simulator=simulator,
                hedge_orders=args.hedge_orders,
            )
            summary = run_pending(
                args.database, execute, retry_failed=args.retry_failed, limit=args.limit
            )
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"Experiment registry failed: {error}\n")
    print(_json(summary))
    if summary.get("failed", 0) or (args.limit is None and summary != {"done": 1000}):
        parser.exit(1)


if __name__ == "__main__":
    main()
