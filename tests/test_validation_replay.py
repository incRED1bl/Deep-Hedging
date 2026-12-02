"""Static and synthetic coverage for paired validation replay and candidate preparation."""

import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import pytest
from test_validation_jobs import make_planned_bundles

from finmath import validation_jobs, validation_replay
from finmath.data_release import sha256_file
from finmath.finance import funded_european_call
from finmath.kaggle_package import stage_release
from finmath.strategies.classical import ClassicalPolicy
from finmath.training.preflight import TRAIN_SEEDS, VALIDATION_SEEDS
from finmath.training.replay import ReplayConfig, ReplayEpisode, replay_episode
from finmath.training_artifacts import prepare_freeze
from finmath.validation_selection import (
    CHECKPOINTS,
    FEES_BPS,
    ReplayResult,
    select_replay,
)

ROOT = Path(__file__).resolve().parents[1]
TERMS = ReplayConfig(
    commission=0.001,
    size_shares=10,
    annual_funding_rate=0.02,
    max_order_shares=0.3,
    max_position_shares=0.5,
)
EPISODE = ReplayEpisode((100, 103, 105), (0.20, 0.17, 0.40), 100, 3)


def test_classical_replay_sees_actual_holdings_and_executes_at_next_close(monkeypatch):
    observations = []
    original = ClassicalPolicy.target

    def observe(policy, observation):
        observations.append(observation)
        return original(policy, observation)

    monkeypatch.setattr(ClassicalPolicy, "target", observe)
    terms = replace(TERMS, commission=0.004)
    policy = ClassicalPolicy("band", band_width=0.05, annual_funding_rate=TERMS.annual_funding_rate)
    result = validation_replay.replay_classical_episode(EPISODE, terms, policy)
    assert [row.shares_held for row in observations] == [0.0, 0.3]
    assert [row.annualized_volatility for row in observations] == [0.20, 0.17]
    assert [row.commission for row in observations] == [0.004, 0.004]
    assert [(row.call.moneyness, row.call.remaining_days) for row in observations] == [
        (1.0, 2),
        (1.03, 1),
    ]
    assert [step.filled_shares for step in result.steps] == [0.3, 0.2]
    assert [step.fee for step in result.steps] == pytest.approx(
        [0.3 * 103 * 0.004, 0.2 * 105 * 0.004]
    )
    assert result.steps[0].funding == pytest.approx(30 * 0.02 / 252)
    assert result.payoff == 50
    assert result == replay_episode(EPISODE, terms, lambda _: 0.05)


def test_classical_grid_evaluates_all_policies_on_shared_fixture_keys():
    episodes = {(1002, "0"): EPISODE}
    rows = validation_replay._classical_rows(episodes, TERMS)
    results = {(row["policy"], row["band_width"], row["fee_bps"]): row["episodes"] for row in rows}
    assert len(rows) == len(results) == 40
    assert all(
        [(row["seed"], row["episode_id"]) for row in series] == list(episodes)
        for series in results.values()
    )
    for fee in FEES_BPS:
        assert results["bs", None, fee] == results["band", 0.0, fee]
    assert results["bs", None, 0] == results["leland", None, 0]
    assert (
        results["bs", None, 0][0]["normalized_pnl"] > (results["bs", None, 40][0]["normalized_pnl"])
    )


def _static_classical_rows(episodes, _terms):
    def risk(method, width, fee):
        if method == "bs":
            return -0.02 + fee / 10_000
        if method == "leland":
            return -0.01 + fee / 10_000
        if width == 0:
            return 4e-9
        if width == 0.01:
            return 0
        return width

    return [
        {
            "policy": method,
            "band_width": width,
            "fee_bps": fee,
            "episodes": [
                {
                    "seed": seed,
                    "episode_id": episode_id,
                    "normalized_pnl": -risk(method, width, fee),
                }
                for seed, episode_id in episodes
            ],
        }
        for method, width, fee in validation_replay.CANDIDATES
    ]


@pytest.fixture
def static_replay_and_registry(tmp_path):
    validation_seeds = tuple(sorted(VALIDATION_SEEDS, reverse=True))
    episodes = frozenset((seed, "0") for seed in validation_seeds)
    hashes = {field: "a" * 64 for field in validation_replay.RELEASE_FILES}
    release_seeds = {
        "train": json.dumps(list(map(str, sorted(TRAIN_SEEDS)))),
        "validation": json.dumps(list(map(str, validation_seeds))),
    }
    seed_hashes = {
        split: sha256(text.encode()).hexdigest() for split, text in release_seeds.items()
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "files": [
                    {"path": filename, "sha256": (hashes | seed_hashes)[field]}
                    for field, filename in (
                        validation_replay.RELEASE_FILES | validation_replay.SEED_FILES
                    ).items()
                ]
            }
        ),
        encoding="utf-8",
    )
    pin = {
        "dataset": "example-owner/example-release",
        "dataset_version": 3,
        "release_id": "example-release",
        "manifest_sha256": sha256_file(manifest_path),
        "generator_commit": "a" * 40,
    }
    instrument = {
        "lot_size_micros": 1,
        "tick_value_per_share": 1,
        "cash_decimal_places": 2,
    }
    registry = validation_jobs.CandidateRegistry(
        sha256="d" * 64,
        dataset_pin=pin,
        source_commit="b" * 40,
        local_release_path=tmp_path / "release",
        episodes=episodes,
        checkpoints=dict.fromkeys(
            CHECKPOINTS,
            ReplayResult(
                {fee: dict.fromkeys(episodes, -0.01) for fee in FEES_BPS},
                checkpoint_sha256="b" * 64,
            ),
        ),
        normalization_sha256="c" * 64,
        validation_seeds=validation_seeds,
        replay_terms=asdict(TERMS),
        replay_instrument=instrument,
        fill_model=validation_replay.FILL_MODEL,
        horizon=20,
        jobs=(),
    )
    payload = {
        "schema_version": 1,
        "split": "validation",
        "release_manifest": manifest_path.read_text(encoding="utf-8"),
        "release_seeds": release_seeds,
        "provenance": {
            "dataset_pin": pin.copy(),
            **hashes,
            "replay_code_sha256": validation_replay._replay_code(),
            "validation_seeds": list(validation_seeds),
            "replay_terms": asdict(TERMS),
            "replay_instrument": instrument,
            "fill_model": registry.fill_model,
            "horizon": registry.horizon,
        },
        "candidates": _static_classical_rows(sorted(episodes), TERMS),
    }
    return payload, registry


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("other_pin", "dataset pin differs"),
        ("other_config", "simulation_config_sha256 differs"),
        ("changed_manifest", "manifest differs from the dataset pin"),
        ("changed_train_seeds", "train seed file differs from the release manifest"),
        ("different_seed_order", "validation episodes differ"),
        ("different_terms", "replay_terms differs"),
        ("different_code", "source files differ"),
        ("different_extended_pricer", "source files differ"),
        ("duplicate_candidate", "duplicate classical replay candidate"),
        ("duplicate_episode", "duplicate classical replay episode"),
        ("unexpected_episode", "unexpected episode"),
    ],
)
def test_selection_rejects_mismatched_or_ambiguous_evidence(
    static_replay_and_registry, change, error
):
    replay, registry = static_replay_and_registry
    source = replay["provenance"]
    first = replay["candidates"][0]
    if change == "other_pin":
        source["dataset_pin"]["dataset_version"] += 1
    elif change == "other_config":
        source["simulation_config_sha256"] = "0" * 64
    elif change == "changed_manifest":
        replay["release_manifest"] += "\n"
    elif change == "changed_train_seeds":
        replay["release_seeds"]["train"] += "\n"
    elif change == "different_seed_order":
        source["validation_seeds"].reverse()
    elif change == "different_terms":
        source["replay_terms"]["max_order_shares"] = 1.0
    elif change == "different_code":
        source["replay_code_sha256"]["training/replay.py"] = "0" * 64
    elif change == "different_extended_pricer":
        name = "finance/_extended_black_scholes.py"
        path = ROOT / "src" / "finmath" / name
        hashes = source["replay_code_sha256"]
        assert hashes[name] == sha256_file(path)
        hashes[name] = sha256(path.read_bytes() + b"\n# changed\n").hexdigest()
    elif change == "duplicate_candidate":
        replay["candidates"].append(first)
    elif change == "duplicate_episode":
        first["episodes"].append(first["episodes"][0])
    else:
        first["episodes"][0]["seed"] = 1001

    with pytest.raises(ValueError, match=error):
        validation_replay._selection_report(registry, replay, "a" * 64)


def test_missing_replay_is_unreported_and_failure_keeps_episode_evidence(
    tmp_path, static_replay_and_registry, monkeypatch, capsys
):
    replay, registry = static_replay_and_registry
    band_rows = [row for row in replay["candidates"] if row["policy"] == "band"]
    band_rows[0]["episodes"][0].pop("normalized_pnl")
    band_rows[0]["episodes"][0]["failure"] = "ValueError: test observation failure"
    band_rows[1]["episodes"].pop()
    replay["candidates"].remove(band_rows[2])
    monkeypatch.setattr(validation_jobs, "load_registry", lambda _path: registry)

    classical = tmp_path / "classical.json"
    selection = tmp_path / "selection.json"
    metadata = validation_replay._publish(classical, replay)
    command = [
        "select",
        "--registry",
        str(tmp_path / "registry.json"),
        "--classical",
        str(classical),
        "--output",
        str(selection),
    ]
    assert validation_replay.main(command) == 1
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "blocked"
    assert summary["comparison_status"] == "complete"
    report = json.loads(selection.read_bytes())
    for fee, status in ((0, "failed"), (5, "unreported"), (10, "unreported")):
        row = report["band_candidates_by_fee_bps"][str(fee)][0]
        assert row["status"] == status
    failed = report["band_candidates_by_fee_bps"]["0"][0]
    assert failed["failed_episodes"][0]["failure"] == "ValueError: test observation failure"
    assert report["band_candidates_by_fee_bps"]["5"][0]["unreported_episodes"]
    assert report["provenance"]["classical_replay_sha256"] == metadata["sha256"]

    classical.write_bytes(classical.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA256 differs"):
        validation_replay.select_validation(
            tmp_path / "registry.json", classical, tmp_path / "tampered-selection.json"
        )


@pytest.mark.parametrize(
    ("method", "gap"), [("bs", "method"), ("leland", "episode"), ("bs", "failure")]
)
def test_incomplete_classical_comparison_blocks_research_selection(
    tmp_path, static_replay_and_registry, monkeypatch, capsys, method, gap
):
    replay, registry = static_replay_and_registry
    rows = replay["candidates"]
    affected = next(row for row in rows if row["policy"] == method and row["fee_bps"] == 10)
    if gap == "method":
        replay["candidates"] = [row for row in rows if row["policy"] != method]
    elif gap == "episode":
        missing = affected["episodes"].pop()
    else:
        failed = affected["episodes"][0]
        del failed["normalized_pnl"]
        failed["failure"] = "test observation failure"

    monkeypatch.setattr(validation_jobs, "load_registry", lambda _path: registry)
    classical = tmp_path / "classical.json"
    selection = tmp_path / "selection.json"
    validation_replay._publish(classical, replay)
    code = validation_replay.main(
        [
            "select",
            "--registry",
            "registry.json",
            "--classical",
            str(classical),
            "--output",
            str(selection),
        ]
    )
    assert code == 1
    summary = json.loads(capsys.readouterr().out)
    report = json.loads(selection.read_bytes())
    assert summary["comparison_status"] == report["comparison_status"] == "incomplete"
    assert summary["status"] == report["status"] == "blocked"
    fees = "0, 5, 10, 20, 40" if gap == "method" else "10"
    assert (
        summary["blockers"] == report["blockers"] == [f"incomplete {method} baseline at {fees} bps"]
    )
    assert report["model"] is not None
    assert set(report["band_width_by_fee_bps"]) == set(map(str, FEES_BPS))

    baseline = report["classical_baselines"][method]
    assert baseline["risk"] is None
    cell = baseline["by_fee_bps"]["10"]
    if gap == "method":
        assert all(row["status"] == "unreported" for row in baseline["by_fee_bps"].values())
    elif gap == "episode":
        assert cell["status"] == "unreported"
        assert cell["unreported_episodes"] == [[missing["seed"], missing["episode_id"]]]
    else:
        assert cell["status"] == "failed"
        assert cell["failed_episodes"] == [failed]


def _synthetic_release(tmp_path, *, terms=TERMS):
    np = pytest.importorskip("numpy")
    source = tmp_path / "release-inputs"
    source.mkdir()
    (source / "calibration.json").write_text('{"purpose":"synthetic fixture"}', encoding="utf-8")
    (source / "DATA_CARD.md").write_text("# Synthetic fixture\n", encoding="utf-8")
    config_path = ROOT / "crates/market-sim/tests/fixtures/simulation-config.json"
    config = json.loads(config_path.read_bytes())
    config["call"]["size_shares"] = terms.size_shares
    config["annual_funding_rate"] = terms.annual_funding_rate
    config["instrument"]["lot_size_micros"] = 100_000
    config["limits"] = {"max_order_lots": 3, "max_abs_position_lots": 5}
    (source / "simulation-config.json").write_text(json.dumps(config), encoding="utf-8")
    for name, seeds in (("train", TRAIN_SEEDS), ("validation", VALIDATION_SEEDS)):
        ordered = tuple(sorted(seeds, reverse=name == "validation"))
        (source / f"{name}-seeds.json").write_text(json.dumps(list(map(str, ordered))))
        np.savez(
            source / f"{name}-paths.npz",
            episode_seed=np.asarray(ordered, dtype=np.uint64),
            spot=np.broadcast_to([100.0, 103.0, *([105.0] * 19)], (len(seeds), 21)),
            vol_observed=np.full((len(seeds), 21), 0.2, dtype=np.float64),
            strike=np.full(len(seeds), 100.0, dtype=np.float64),
        )
    release = tmp_path / "release"
    pin = stage_release(
        source,
        release,
        dataset="example-owner/example-release",
        title="Synthetic fixture",
        mode="exogenous_pretrain",
        created_at="2026-11-27T21:00:00Z",
        commit="a" * 40,
        lockfile=ROOT / "uv.lock",
        protocol=ROOT / "research/protocol-v1.json",
    )
    (release / "dataset-metadata.json").unlink()
    pin_path = tmp_path / "artifact-pin.json"
    pin_path.write_text(json.dumps(pin | {"dataset_version": 3}), encoding="utf-8")
    return release, pin_path, config["instrument"]


def test_static_four_bundle_selection_uses_protocol_ties_and_prepares_exact_checkpoint(
    tmp_path, monkeypatch, capsys
):
    release, pin, instrument = _synthetic_release(tmp_path)

    def verify_premium_and_load_static_pnl(episodes, terms):
        assert len(episodes) == 50
        assert terms == TERMS
        episode = next(iter(episodes.values()))
        assert episode.premium_per_share == funded_european_call(100, 100, 20, 0.2, 0.02, 252).price
        return _static_classical_rows(episodes, terms)

    monkeypatch.setattr(validation_replay, "_classical_rows", verify_premium_and_load_static_pnl)
    classical = tmp_path / "classical.json"
    assert (
        validation_replay.main(
            [
                "classical",
                "--release",
                str(release),
                "--pin",
                str(pin),
                "--output",
                str(classical),
            ]
        )
        == 0
    )
    classical_summary = json.loads(capsys.readouterr().out)
    assert Path(classical_summary["sha256_file"]).read_text().strip() == sha256_file(classical)

    def risk_offset(width, rate, epoch):
        if (width, rate, epoch) == (32, 0.001, 10):
            return 4e-9 - epoch / 1000
        if (width, rate, epoch) == (64, 0.0003, 15):
            return -epoch / 1000
        return 0.1

    plan = make_planned_bundles(
        tmp_path,
        dataset_pin=json.loads(pin.read_bytes()),
        replay_terms=asdict(TERMS),
        replay_instrument={
            key: instrument[key]
            for key in (
                "cash_decimal_places",
                "tick_value_per_share",
                "lot_size_micros",
            )
        },
        validation_seeds=sorted(VALIDATION_SEEDS, reverse=True),
        risk_offset=risk_offset,
    )
    registry_path = tmp_path / "registry.json"
    registry_summary = validation_jobs.collect_results(plan, registry_path)
    assert registry_summary["verified"] == 80
    selection = tmp_path / "selection.json"
    selected = validation_replay.select_validation(registry_path, classical, selection)
    assert selected["status"] == "selected"
    assert selected["comparison_status"] == "complete"
    assert Path(selected["sha256_file"]).read_text().strip() == sha256_file(selection)

    report = json.loads(selection.read_bytes())
    registry = validation_jobs.load_registry(registry_path)
    independent = select_replay(
        split="validation",
        episodes=registry.episodes,
        checkpoints=registry.checkpoints,
        bands={
            (row["fee_bps"], row["band_width"]): ReplayResult(
                {
                    row["fee_bps"]: {
                        (item["seed"], item["episode_id"]): item["normalized_pnl"]
                        for item in row["episodes"]
                    }
                }
            )
            for row in json.loads(classical.read_bytes())["candidates"]
            if row["policy"] == "band"
        },
    )
    assert report["model"] == independent["model"]
    assert report["band_width_by_fee_bps"] == independent["band_width_by_fee_bps"]
    assert set(report["band_width_by_fee_bps"].values()) == {0.0}
    assert report["classical_baselines"]["bs"]["risk"] < report["model"]["risk"]
    assert report["model_candidates"][0]["episode_coverage_by_fee_bps"]["0"] == {
        "expected": 50,
        "finite_pnl": 50,
    }
    assert report["provenance"]["registry_sha256"] == sha256_file(registry_path)
    winner = report["model"]
    key = winner["width"], winner["learning_rate"], winner["epoch"]
    assert key == (32, 0.001, 10)
    job = registry.source_for(key)
    checkpoint_path = job.results_path / "epoch-010/checkpoint.json"
    expected_checkpoint = checkpoint_path.read_bytes()
    preparation = prepare_freeze(
        job.results_path,
        job.freeze_path,
        receipt_path=job.receipt_path,
        selection_path=selection,
        selection_sha256=selected["sha256"],
    )
    assert preparation["checkpoint_epoch"] == 10
    assert preparation["kernel_version"] == 2
    assert preparation["checkpoint_sha256"] == winner["checkpoint_sha256"]
    assert (job.freeze_path / "checkpoint.json").read_bytes() == expected_checkpoint
    assert checkpoint_path.read_bytes() == expected_checkpoint
    assert not (job.freeze_path / "interactive-validation.json").exists()

    original_run = registry.jobs[0].verified.checkpoints[5].run
    original_run["train_seeds"] = list(reversed(original_run["train_seeds"]))
    with pytest.raises(ValueError, match="train seed order differs"):
        validation_replay._selection_report(
            registry, json.loads(classical.read_bytes()), classical_summary["sha256"]
        )
