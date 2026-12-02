# AI assistance: OpenAI ChatGPT. All seeds and outcomes in this module are fixtures.
import hashlib
import json
import sqlite3
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Lock

import pytest

from finmath.experiments import market_fixture
from finmath.experiments.registry import Outcome, Run, fixture_plan, initialize, main, run_pending

SEEDS = list(range(1000, 1050))
CONFIG = {"population": 200, "burn_in_days": 500, "observed_days": 2000}


def init(db: Path, *, commit: str = "a" * 40) -> None:
    initialize(
        db, seeds=SEEDS, commit=commit, config=CONFIG, data_hash="b" * 64, model_hash="c" * 64
    )


def success(_: Run) -> Outcome:
    return Outcome(
        {"annualized_realized_volatility": 0.2, "executed_shares_per_day": 0.0, "net_pnl": -20.0},
        [{"traded_lots": 0}],
    )


def test_unique_matrix_and_fixture_seed_boundary() -> None:
    runs = list(fixture_plan(SEEDS))
    assert len({(run.policy, run.cost_bps, run.seed) for run in runs}) == 1000
    assert {run.policy for run in runs} == {"bs", "leland", "band", "dl"}
    assert {run.cost_bps for run in runs} == {0, 5, 10, 20, 40}
    assert {run.seed for run in runs if run.policy == "bs"} == set(SEEDS)
    for bad_seeds in (SEEDS[:-1], SEEDS[:-1] + [SEEDS[0]], SEEDS[:-1] + [20_000]):
        with pytest.raises(ValueError, match="fixture range"):
            list(fixture_plan(bad_seeds))


def test_resume_records_failures_and_keeps_economic_losses(tmp_path: Path) -> None:
    db = tmp_path / "runs.sqlite"
    init(db)

    def fail_once(run: Run) -> Outcome:
        if run.ordinal == 9:
            raise RuntimeError("fixture journal missing")
        return success(run)

    assert run_pending(db, fail_once) == {"done": 999, "failed": 1}
    init(db)
    with closing(sqlite3.connect(db)) as connection:
        assert connection.execute("SELECT error FROM runs WHERE ordinal=9").fetchone() == (
            "RuntimeError: fixture journal missing",
        )
        persisted = connection.execute("SELECT metrics_json FROM runs WHERE ordinal=0").fetchone()
        assert json.loads(persisted[0])["net_pnl"] == -20.0
    assert run_pending(db, success) == {"done": 999, "failed": 1}
    assert run_pending(db, success, retry_failed=True) == {"done": 1000}
    with closing(sqlite3.connect(db)) as connection:
        assert connection.execute("SELECT SUM(attempts) FROM runs").fetchone() == (1001,)
        assert connection.execute("SELECT ordinal, attempt, reason FROM run_errors").fetchall() == [
            (9, 1, "RuntimeError: fixture journal missing")
        ]
    with pytest.raises(ValueError, match="provenance differs"):
        init(db, commit="f" * 40)


def test_concurrent_resumes_do_not_repeat_successes(tmp_path: Path) -> None:
    db = tmp_path / "parallel.sqlite"
    init(db)
    seen: set[int] = set()
    guard = Lock()

    def record(run: Run) -> Outcome:
        with guard:
            assert run.ordinal not in seen
            seen.add(run.ordinal)
        return success(run)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run_pending, db, record) for _ in range(2)]
        assert futures[-1].result() == {"done": 1000}
        assert futures[0].result() == {"done": 1000}
    assert len(seen) == 1000
    with closing(sqlite3.connect(db)) as connection:
        assert connection.execute("SELECT SUM(attempts) FROM runs").fetchone() == (1000,)


def test_initialize_rejects_float_seeds_before_creating_db(tmp_path: Path) -> None:
    db = tmp_path / "invalid.sqlite"
    with pytest.raises(ValueError, match="fixture range"):
        initialize(
            db,
            seeds=[1000.0, *SEEDS[1:]],
            commit="a" * 40,
            config=CONFIG,
            data_hash="b" * 64,
            model_hash="c" * 64,
        )
    assert not db.exists()


def test_limit_resumes_with_all_policies_and_costs_of_a_seed(tmp_path: Path) -> None:
    db = tmp_path / "limited.sqlite"
    init(db)
    assert run_pending(db, success, limit=3) == {"done": 3, "pending": 997}
    assert run_pending(db, success, limit=17) == {"done": 20, "pending": 980}
    with closing(sqlite3.connect(db)) as connection:
        assert connection.execute(
            "SELECT DISTINCT seed, attempts FROM runs WHERE status='done'"
        ).fetchall() == [("1000", 1)]

    with pytest.raises(ValueError, match="provenance differs"):
        initialize(
            db,
            seeds=SEEDS,
            commit="a" * 40,
            config=CONFIG,
            data_hash="b" * 64,
            model_hash="c" * 64,
            simulator={"commit": "d" * 40, "executable_sha256": "e" * 64},
        )


@pytest.mark.parametrize("record_build_info", [False, True])
def test_market_cli_executes_the_hashed_copy_after_source_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record_build_info: bool
) -> None:
    db = tmp_path / "market.sqlite"
    seeds = tmp_path / "seeds.json"
    seeds.write_text(json.dumps([str(seed) for seed in SEEDS]))
    config = tmp_path / "config.json"
    config.write_text(json.dumps(CONFIG))
    source = tmp_path / "run_scenario"
    source.write_bytes(b"first executable")
    replacement = tmp_path / "rebuilt"
    replacement.write_bytes(b"rebuilt executable")
    executions = []
    probed_executables = []
    build_info = {
        "rustc_version": "rustc 1.100.1 (20ddd0171 2026-11-25)",
        "target": "x86_64-unknown-linux-gnu",
        "profile": {
            "base": "release",
            "opt_level": "2",
            "debug_info": False,
            "debug_assertions": True,
        },
    }

    def probe_copy(command: list, **kwargs: object) -> subprocess.CompletedProcess:
        executable, flag = command
        assert flag == "--build-info"
        assert executable != source
        assert executable.read_bytes() == b"first executable"
        probed_executables.append(executable)
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(build_info))

    monkeypatch.setattr(subprocess, "run", probe_copy)

    def run_copy(
        executable: Path, model: bytes, config: dict, run: Run, *, hedge_orders: bool
    ) -> tuple[dict, list[dict]]:
        assert not hedge_orders
        assert executable != source
        assert executable.read_bytes() == b"first executable"
        executions.append(executable)
        if len(executions) == 1:
            replacement.replace(source)
        result = success(run)
        return result.metrics, result.aggregates

    monkeypatch.setattr(market_fixture, "run_market_fixture", run_copy)
    main(
        [
            "--database",
            str(db),
            "--seeds",
            str(seeds),
            "--config",
            str(config),
            "--data",
            str(seeds),
            "--model",
            str(seeds),
            "--commit",
            "a" * 40,
            "--market-executable",
            str(source),
            "--simulator-commit",
            "b" * 40,
            "--limit",
            "2",
            *(["--record-build-info"] if record_build_info else []),
        ]
    )
    assert len(executions) == 2 and executions[0] == executions[1]
    assert source.read_bytes() == b"rebuilt executable"
    assert not executions[0].exists()
    with closing(sqlite3.connect(db)) as connection:
        (manifest,) = connection.execute("SELECT manifest_json FROM provenance").fetchone()
    simulator = json.loads(manifest)["simulator"]
    assert simulator["executable_sha256"] == hashlib.sha256(b"first executable").hexdigest()
    assert probed_executables == ([executions[0]] if record_build_info else [])
    assert simulator.get("build") == (build_info if record_build_info else None)


def test_legacy_market_database_is_preserved_and_requires_new_metrics_database(
    tmp_path: Path,
) -> None:
    db = tmp_path / "legacy.sqlite"
    options = dict(
        seeds=SEEDS,
        commit="a" * 40,
        config=CONFIG,
        data_hash="b" * 64,
        model_hash="c" * 64,
        simulator={"commit": "d" * 40, "executable_sha256": "e" * 64},
    )
    initialize(db, **options)
    with pytest.raises(ValueError, match="provenance differs"):
        initialize(db, **options, hedge_orders=True)
    run_pending(db, success, limit=1)
    with closing(sqlite3.connect(db)) as connection, connection:
        manifest = json.loads(
            connection.execute("SELECT manifest_json FROM provenance").fetchone()[0]
        )
        assert manifest.pop("metrics_schema_version") == 2
        legacy = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
        connection.execute("UPDATE provenance SET manifest_json=?", (legacy,))
        old_runs = connection.execute("SELECT * FROM runs").fetchall()
    with pytest.raises(ValueError, match="use a separate database"):
        initialize(db, **options)
    with closing(sqlite3.connect(db)) as connection:
        assert connection.execute("SELECT manifest_json FROM provenance").fetchone() == (legacy,)
        assert connection.execute("SELECT * FROM runs").fetchall() == old_runs
