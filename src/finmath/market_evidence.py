"""Read schema v1 market handoffs and verify the evidence of their execution.

See the static transfer and inference tests.
"""

import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable
from itertools import product
from pathlib import Path
from re import Pattern
from xml.etree import ElementTree

from finmath.data_release import parse_finite_json, sha256_file
from finmath.experiments.market_fixture import POLICY_ARGUMENTS, effective_shock_scales
from finmath.finance import Instrument
from finmath.finance.accounting import SHARE_SCALE
from finmath.hedge_diagnostics import HedgeDay, HedgeTrace, render_figure
from finmath.market_source import SOURCE_NAME, source_rows
from finmath.metrics import ContractOutcome, RunMetricsRow, aggregate_contract_errors
from finmath.png import is_readable_png
from finmath.research_protocol import DAYS_PER_YEAR, PROTOCOL, REPLAY_HORIZON
from finmath.training.replay import _directional_target_lots, _shares, features
from finmath.validation_evidence import (
    ACTION_TOLERANCE,
    COMMIT,
    FEES_BPS,
    FIGURE_NAME,
    SHA256,
    VALIDATION_SEEDS,
    sha256_bytes,
)

PLAN_NAME = "market-plan.json"
CONFIG_NAME = "market-config.json"
POLICIES = tuple(PROTOCOL["policies"])
PROTOCOL_POPULATION = PROTOCOL["population"]
EVIDENCE_NAME = "interactive-validation.json"
ACTIONS_NAME = "actions.json"
EVIDENCE_PURPOSE = "interactive_market_validation"


def encode_evidence(value: dict | list) -> bytes:
    """Serialize an evidence object in the canonical handoff representation."""
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def matches_pattern(pattern: Pattern[str], value: object) -> bool:
    """Check a string field against its complete schema pattern."""
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def parse_evidence_object(data: bytes, name: str) -> dict:
    """Parse a finite JSON object from the named artifact."""
    value = parse_finite_json(data, source=name)
    if not isinstance(value, dict):
        raise ValueError(f"{name}: expected an object")
    return value


def read_evidence_file(path: Path, sha: str | None = None) -> bytes:
    """Read a regular file and check its independent pin when supplied."""
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected a regular file: {path}")
    data = path.read_bytes()
    if sha is not None and sha256_bytes(data) != sha:
        raise ValueError(f"{path.name}: SHA256 differs from its pin")
    return data


def check_output_destination(output: Path, *inputs: Path) -> None:
    """Require a fresh destination outside all given input paths."""
    if output.exists() or output.is_symlink():
        raise ValueError(f"destination already exists: {output}")
    if any(output.resolve().is_relative_to(source.resolve()) for source in inputs):
        raise ValueError("the destination must be outside the input directories")


def parse_market_config(data: bytes) -> dict:
    """Read the baseline configuration required for interactive validation."""
    config = parse_evidence_object(data, CONFIG_NAME)
    expected = {
        "schema_version": 1,
        "population": PROTOCOL_POPULATION,
        "burn_in_days": PROTOCOL["burn_in_days"],
        "observed_days": PROTOCOL["observed_days"],
        "trading_days_per_year": DAYS_PER_YEAR,
        "annual_funding_rate": PROTOCOL["funding_rate"],
        "initial_annualized_volatility": PROTOCOL["observation_volatility"][
            "initial_annualized_sigma"
        ],
    }
    if (
        any(config.get(key) != value for key, value in expected.items())
        or config["call"]["maturity_days"] != REPLAY_HORIZON
    ):
        raise ValueError("market config differs from the baseline validation protocol")
    for value in (
        config["instrument"]["lot_size_micros"],
        config["call"]["size_shares"],
        config["limits"]["max_order_lots"],
        config["limits"]["max_abs_position_lots"],
    ):
        if type(value) is not int or value <= 0:
            raise ValueError("market config must declare positive lot, exposure and limit units")
    return config


def verify_market_release_config(config: dict, release: Path) -> None:
    released = parse_evidence_object(
        read_evidence_file(release / "simulation-config.json"), "simulation-config.json"
    )
    if effective_shock_scales(config) != effective_shock_scales(released):
        raise ValueError("market config shock_scales differs from the pinned release")
    for field in (
        "instrument",
        "limits",
        "call",
        "annual_funding_rate",
        "trading_days_per_year",
        "initial_annualized_volatility",
    ):
        if config[field] != released[field]:
            raise ValueError(f"market config {field} differs from the pinned release")


def read_release_provenance(release: Path) -> dict:
    """Hash the release inputs that the market plan binds."""
    return {
        key: sha256_file(release / name)
        for key, name in (
            ("calibration_sha256", "calibration.json"),
            ("simulation_config_sha256", "simulation-config.json"),
            ("validation_paths_sha256", "validation-paths.npz"),
        )
    }


def build_market_cells(
    config: dict, selection: dict, checkpoint_sha256: str, seeds: Iterable[int], split: str
) -> list[dict]:
    """Construct the paired policy and fee grid for a verified seed set."""
    cells = []
    for seed, policy, fee in product(seeds, POLICIES, FEES_BPS):
        rate = fee / 10_000
        cells.append(
            {
                "scenario_id": f"{split}-{seed}-{policy}-{fee}bps",
                "seed": str(seed),
                "policy": policy,
                "cost_bps": fee,
                "effective_config_sha256": sha256_bytes(
                    encode_evidence(config | {"seed": seed, "one_way_commission": rate})
                ),
                "requested": {
                    "method": POLICY_ARGUMENTS[policy],
                    "one_way_commission": rate,
                    "band_half_width": (
                        selection["band_width_by_fee_bps"][str(fee)] if policy == "band" else None
                    ),
                    "checkpoint_sha256": checkpoint_sha256 if policy == "dl" else None,
                },
            }
        )
    return cells


def build_market_plan(config: dict, selection: dict, provenance: dict) -> dict:
    """Build the schema v1 validation plan from the verified configuration and selection."""
    return {
        "schema_version": 1,
        "purpose": "interactive_validation_plan",
        "split": "validation",
        "status": "planned",
        "final_test_included": False,
        "provenance": provenance,
        "cells": build_market_cells(
            config, selection, provenance["checkpoint_sha256"], VALIDATION_SEEDS, "validation"
        ),
    }


def build_plan_provenance(
    *,
    market_commit: str,
    market_config_sha256: str,
    release_provenance: dict,
    dataset_pin: dict,
    run: dict,
    checkpoint_sha256: str,
    selection_sha256: str,
    normalization_sha256: str,
) -> dict:
    """Bind the plan to the dataset, code and checkpoint identifiers."""
    if not matches_pattern(COMMIT, market_commit):
        raise ValueError("market source commit must be a full Git SHA")
    return {
        **release_provenance,
        "dataset_pin": dataset_pin,
        "market_source_commit": market_commit,
        "market_config_sha256": market_config_sha256,
        "training_source_commit": run["source_commit"],
        "kaggle": run["kaggle"],
        "checkpoint_sha256": checkpoint_sha256,
        "selection_sha256": selection_sha256,
        "normalization_sha256": normalization_sha256,
    }


def read_handoff(handoff: Path, pin: str) -> tuple[dict, dict[str, bytes]]:
    """Return the pinned candidate preparation manifest and the handoff payload bytes."""
    if handoff.is_symlink() or not matches_pattern(SHA256, pin):
        raise ValueError("supply a regular handoff directory and an independent handoff SHA256")
    manifest = parse_evidence_object(
        read_evidence_file(handoff / "handoff.json", pin), "handoff.json"
    )
    if (
        manifest["schema_version"] != 1
        or manifest["purpose"] != "selected_candidate_market_handoff"
        or manifest["split"] != "validation"
        or manifest["final_test_included"] is not False
        or manifest["files"].keys() != {PLAN_NAME, CONFIG_NAME}
        or not all(matches_pattern(SHA256, digest) for digest in manifest["files"].values())
        or not matches_pattern(SHA256, manifest["candidate_preparation_sha256"])
    ):
        raise ValueError("invalid validation handoff manifest")
    files = {
        name: read_evidence_file(handoff / name, digest)
        for name, digest in manifest["files"].items()
    }
    candidate = handoff / "candidate"
    if candidate.is_symlink():
        raise ValueError("expected a regular candidate directory")
    preparation = parse_evidence_object(
        read_evidence_file(
            candidate / "preparation.json", manifest["candidate_preparation_sha256"]
        ),
        "preparation.json",
    )
    expected = {
        "checkpoint.json",
        "run.json",
        "selection.json",
        "dataset-pin.json",
        "submission.json",
        "provenance.json",
        "validation-pnl.json",
    }
    if (
        preparation["schema_version"] != 1
        or preparation["purpose"] != "validation_selected_candidate"
        or preparation["final_test_included"] is not False
        or preparation["files"].keys() != expected
        or not all(matches_pattern(SHA256, digest) for digest in preparation["files"].values())
    ):
        raise ValueError("invalid prepared training candidate")
    for name, digest in preparation["files"].items():
        data = read_evidence_file(candidate / name, digest)
        if name in {"checkpoint.json", "run.json", "selection.json", "dataset-pin.json"}:
            files[name] = data
    return preparation, files


def read_planned_market_cell(
    handoff: Path, handoff_sha256: str, scenario_id: str
) -> tuple[bytes, str, list[str]]:
    """Return the pinned cell config bytes, Rust method and policy arguments."""
    _, files = read_handoff(handoff, handoff_sha256)
    plan = json.loads(files[PLAN_NAME])
    matches = [cell for cell in plan["cells"] if cell["scenario_id"] == scenario_id]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one planned cell for {scenario_id}")
    cell = matches[0]
    requested = cell["requested"]
    config = json.loads(files[CONFIG_NAME]) | {
        "seed": int(cell["seed"]),
        "one_way_commission": requested["one_way_commission"],
    }
    config_bytes = encode_evidence(config)
    if sha256_bytes(config_bytes) != cell["effective_config_sha256"]:
        raise ValueError("effective market config differs from the planned cell")

    policy_args = []
    if cell["policy"] == "dl":
        if sha256_bytes(files["checkpoint.json"]) != requested["checkpoint_sha256"]:
            raise ValueError("the candidate differs from the planned checkpoint")
        policy_args.extend(["--checkpoint", str(handoff.resolve() / "candidate/checkpoint.json")])
    elif cell["policy"] == "band":
        policy_args.extend(["--band-width", str(requested["band_half_width"])])

    return config_bytes, requested["method"], policy_args


def read_interactive_evidence(
    directory: Path, pin: str | None, *, missing_source: bool
) -> dict[str, bytes]:
    """Read the pinned interactive evidence and its declared artifact inventory."""
    if directory.is_symlink():
        raise ValueError("expected a regular interactive evidence directory")
    required = {EVIDENCE_NAME, ACTIONS_NAME}
    missing = {name for name in required if not (directory / name).is_file()}
    if missing_source:
        missing.add(f"{SOURCE_NAME} from the research runner")
    if EVIDENCE_NAME in missing:
        missing.add("declared positions and trades figures")
        raise ValueError(f"missing interactive validation artifacts: {', '.join(sorted(missing))}")
    if not matches_pattern(SHA256, pin):
        detail = (
            f"missing interactive validation artifacts: {', '.join(sorted(missing))}. "
            if missing
            else ""
        )
        raise ValueError(f"{detail}supply an independent interactive validation evidence SHA256")
    evidence_data = read_evidence_file(directory / EVIDENCE_NAME, pin)
    evidence = parse_evidence_object(evidence_data, EVIDENCE_NAME)
    if not evidence.get("figures"):
        missing.add("positions and trades figures")
        raise ValueError(f"missing interactive validation artifacts: {', '.join(sorted(missing))}")
    figures = evidence["figures"]
    if not isinstance(figures, list) or not all(
        matches_pattern(FIGURE_NAME, name) for name in figures
    ):
        raise ValueError("invalid interactive validation figure names")
    missing.update(name for name in figures if not (directory / name).is_file())
    if missing:
        raise ValueError(f"missing interactive validation artifacts: {', '.join(sorted(missing))}")
    if {entry.name for entry in directory.iterdir()} != required | set(figures):
        raise ValueError("interactive evidence inventory differs from its declared artifacts")
    return {
        EVIDENCE_NAME: evidence_data,
        **{name: read_evidence_file(directory / name) for name in [ACTIONS_NAME, *figures]},
    }


def _verify_execution(
    record: dict, config: dict, cell: dict, opening_metadata: dict
) -> tuple[int, str | None]:
    scenario_id = cell["scenario_id"]
    label = f"{scenario_id}: invalid term or reconciliation in booked execution sample"
    burn_in = config["burn_in_days"]
    first_hedger = sum(PROTOCOL_POPULATION.values()) - PROTOCOL_POPULATION["hedgers"]
    fields = (
        "observation_step",
        "hedger_id",
        "opening_lots",
        "requested_lots",
        "submitted_lots",
        "closing_lots",
    )
    if (
        any(type(record.get(key)) is not int for key in fields)
        or type(record.get("limit_hit")) is not bool
    ):
        raise ValueError(label)
    opening, requested, submitted, closing = (record[key] for key in fields[2:])
    max_order = config["limits"]["max_order_lots"]
    max_position = config["limits"]["max_abs_position_lots"]
    limited = max(
        -max_order, -max_position - opening, min(requested, max_order, max_position - opening)
    )
    if (
        not burn_in <= record["observation_step"] < burn_in + config["observed_days"]
        or not first_hedger <= record["hedger_id"] < sum(PROTOCOL_POPULATION.values())
        or max(abs(opening), abs(closing)) > max_position
        or submitted != limited
        or record["limit_hit"] != (submitted != requested)
    ):
        raise ValueError(label)
    fills = record["fills"]
    if not isinstance(fills, list):
        raise ValueError(label)
    filled = 0
    stock_cash_delta = 0
    currency = config["instrument"]["quote_currency"]
    instrument = Instrument(
        config["instrument"]["cash_decimal_places"],
        config["instrument"]["tick_value_per_share"],
        config["instrument"]["lot_size_micros"],
    )
    hedger = record["hedger_id"]
    for fill in fills:
        buyer, seller, lots = (fill[key] for key in ("buyer", "seller", "lots"))
        if (
            any(
                type(agent) is not int or not 0 <= agent < sum(PROTOCOL_POPULATION.values())
                for agent in (buyer, seller)
            )
            or (buyer == hedger) == (seller == hedger)
            or type(lots) is not int
            or lots <= 0
            or (buyer == hedger) != (submitted > 0)
            or fill["type"] != "fill"
            or fill["fee_account"] != opening_metadata["fee_account"]
        ):
            raise ValueError(label)
        notional = instrument.stock_value(fill["price_ticks"], lots)
        fee = instrument.fee(notional, cell["requested"]["one_way_commission"])
        if any(
            not isinstance(fill.get(field), dict)
            or type(fill[field].get("units")) is not int
            or fill[field] != {"currency": currency, "units": units}
            for field, units in (("notional", notional), ("fee_per_side", fee))
        ):
            raise ValueError(
                f"{scenario_id}: booked notional or commission differs from the ledger"
            )
        filled += lots if buyer == hedger else -lots
        stock_cash_delta += (-notional if buyer == hedger else notional) - fee
    if (
        not min(submitted, 0) <= filled <= max(submitted, 0)
        or opening + filled != closing
        or type(record["stock_cash_delta_units"]) is not int
        or record["stock_cash_delta_units"] != stock_cash_delta
    ):
        raise ValueError(label)
    if not submitted:
        return filled, None
    if not filled:
        return filled, "unfilled_orders"
    return filled, "full_fill_orders" if filled == submitted else "partial_fill_orders"


def _execution_orders(action: dict, execution: dict, config: dict) -> None:
    scenario_id = action["scenario_id"]
    for field in ("observation_step", "hedger_id"):
        if type(action[field]) is not int or action[field] != execution[field]:
            raise ValueError(f"{scenario_id}: action key differs from the booked execution sample")
    exposure = config["call"]["size_shares"]
    lot_micros = config["instrument"]["lot_size_micros"]
    action_features = action["features"]
    opening = execution["opening_lots"]
    opening_shares = _shares(opening, lot_micros)
    observation = execution["observation"]
    close, strike, expiry, vol = (
        observation[key]
        for key in ("close_ticks", "strike_ticks", "expires_at", "annualized_volatility")
    )
    remaining = expiry - execution["observation_step"]
    if (
        any(type(ticks) is not int or ticks <= 0 for ticks in (close, strike))
        or type(expiry) is not int
        or not 1 <= remaining <= config["call"]["maturity_days"]
        or type(vol) not in (int, float)
        or vol < 0
    ):
        raise ValueError(f"{scenario_id}: invalid short-call market observation")
    expected = features(
        close,
        strike,
        remaining,
        config["trading_days_per_year"],
        vol,
        opening_shares,
        exposure,
        action["fee_bps"] / 10_000,
    )
    if any(
        not math.isclose(actual, reference, rel_tol=0, abs_tol=ACTION_TOLERANCE)
        for actual, reference in zip(action_features, expected, strict=True)
    ):
        raise ValueError(
            f"{scenario_id}: action features differ from actual holdings or short exposure"
        )
    target = float(execution["target_shares"])
    if (
        not math.isclose(
            target, action["target_fraction"] * exposure, rel_tol=0, abs_tol=ACTION_TOLERANCE
        )
        or _directional_target_lots(target, opening, lot_micros) - opening
        != execution["requested_lots"]
    ):
        raise ValueError(f"{scenario_id}: action target differs from the requested order")
    if (
        action["features"] != execution["features"]
        or action["target_fraction"] != execution["target_fraction"]
    ):
        raise ValueError(f"{scenario_id}: action vector differs from the original market sample")


def _opening(source: dict, cell: dict, config: dict) -> dict:
    identifier = cell["scenario_id"]
    opening = source["opening"]
    metadata = opening["metadata"]
    instrument = config["instrument"]
    requested = cell["requested"]
    if (
        opening["step"] != 0
        or opening["close_ticks"] != instrument["initial_close_ticks"]
        or metadata["seed"] != int(cell["seed"])
        or effective_shock_scales(metadata) != effective_shock_scales(config)
        or any(
            metadata[field] != config[field]
            for field in (
                "population",
                "limits",
                "call",
                "annual_funding_rate",
                "burn_in_days",
                "observed_days",
                "trading_days_per_year",
            )
        )
        or metadata["one_way_commission"] != requested["one_way_commission"]
        or metadata["lot_size_micros"] != instrument["lot_size_micros"]
        or metadata["cash_decimal_places"] != instrument["cash_decimal_places"]
        or metadata["tick_value_per_share"]
        != {"units": instrument["tick_value_per_share"], "currency": instrument["quote_currency"]}
    ):
        raise ValueError(f"{identifier}: original market opening differs from the effective config")
    policy = metadata["policy"]
    checkpoint = policy.get("checkpoint_json")
    applied = {
        "method": policy["method"],
        "one_way_commission": metadata["one_way_commission"],
        "band_half_width": policy.get("half_width"),
        "checkpoint_sha256": sha256_bytes(checkpoint.encode("utf-8"))
        if isinstance(checkpoint, str)
        else None,
    }
    if (
        applied != requested
        or policy["trading_days_per_year"] != config["trading_days_per_year"]
        or (
            cell["policy"] != "dl"
            and policy["annual_funding_rate"] != config["annual_funding_rate"]
        )
    ):
        raise ValueError(f"{identifier}: applied inputs in the original market opening differ")
    return metadata


def _source_observations(source: dict, cell: dict, config: dict) -> tuple[dict, Counter[str]]:
    metadata = _opening(source, cell, config)
    config_hash = sha256_bytes(source["effective_config_json"].encode("utf-8"))
    if config_hash != cell["effective_config_sha256"]:
        raise ValueError(
            f"{cell['scenario_id']}: original effective config SHA256 differs from the plan"
        )
    observations = {}
    sampled = Counter()
    # A posting may be present in both hedgers' samples. Keep multiplicity for
    # identical postings in a single auction, including split orders at the same price.
    bilateral = defaultdict(Counter)
    for record in source["observations"]:
        filled, case = _verify_execution(record, config, cell, metadata)
        key = (record["observation_step"], record["hedger_id"])
        if key in observations:
            raise ValueError(f"{cell['scenario_id']}: duplicate original observation {key}")
        observations[key] = record
        if case is not None:
            sampled[case] += 1
        absolute_filled = abs(filled)
        sampled["hedger_requested_lots"] += abs(record["submitted_lots"])
        sampled["hedger_unfilled_lots"] += abs(record["submitted_lots"]) - absolute_filled
        sampled["hedger_filled_lots"] += absolute_filled
        for fill in record["fills"]:
            fingerprint = (
                record["observation_step"],
                fill["buyer"],
                fill["seller"],
                fill["lots"],
                fill["price_ticks"],
                fill["notional"]["units"],
                fill["fee_per_side"]["units"],
            )
            bilateral[fingerprint][record["hedger_id"]] += 1
    if not observations:
        raise ValueError(f"{cell['scenario_id']}: missing original market observations")

    first_hedger = sum(PROTOCOL_POPULATION.values()) - PROTOCOL_POPULATION["hedgers"]
    trade_days = set()
    for (step, buyer, seller, lots, _, notional, fee), copies in bilateral.items():
        if (
            (step, buyer) in observations
            and (step, seller) in observations
            and copies[buyer] != copies[seller]
        ):
            raise ValueError(f"{cell['scenario_id']}: inconsistent bilateral fill samples")
        count = max(copies.values())
        trade_days.add(step)
        sampled["market_filled_lots"] += lots * count
        sampled["market_notional_units"] += notional * count
        if cell["cost_bps"]:
            sampled["positive_cost_fills"] += count
            outcome = "nonzero_booked_fee_fills" if fee else "zero_booked_fee_fills"
            sampled[outcome] += count
        for hedger in (buyer, seller):
            if hedger >= first_hedger:
                sampled["hedger_commission_cash_units"] += fee * count
                if hedger not in copies:
                    # An unsampled hedger counterpart necessarily submitted these filled lots.
                    sampled["hedger_requested_lots"] += lots * count
                    sampled["hedger_filled_lots"] += lots * count
    sampled["market_trade_days"] = len(trade_days)
    return observations, sampled


def _verify_contract_errors(source: dict, row: RunMetricsRow, config: dict) -> None:
    scenario_id = source["scenario_id"]
    message = f"{scenario_id}: missing or inconsistent completed contract accounting"
    records = source.get("contract_outcomes")
    if not isinstance(records, list) or len(records) != row.complete_contracts_count:
        raise ValueError(message)
    remaining = _completed_contract_rotation(config)
    outcomes = []
    fields = (
        "id",
        "issued_at",
        "expires_at",
        "size_shares",
        "issue_close_ticks",
        "net_pnl_cash_units",
    )
    call = config["call"]
    tick_value = config["instrument"]["tick_value_per_share"]
    for record in records:
        if not isinstance(record, dict) or any(type(record.get(key)) is not int for key in fields):
            raise ValueError(message)
        identifier, issue, expiry, size, close, pnl = (record[key] for key in fields)
        if size != call["size_shares"] or close <= 0 or record.get("settled") is not True:
            raise ValueError(message)
        contract = (identifier, issue, expiry)
        if contract not in remaining:
            raise ValueError(
                f"{message}: unexpected or repeated contract {identifier} at steps {issue}–{expiry}"
            )
        remaining.remove(contract)
        # Net P&L and issuance spot use the same exact cash units, so scale cancels.
        outcomes.append(ContractOutcome(issue, expiry, size, close * tick_value, pnl))
    if remaining:
        identifier, issue, expiry = min(remaining)
        raise ValueError(f"{message}: missing contract {identifier} at steps {issue}–{expiry}")
    expected = aggregate_contract_errors(
        outcomes,
        burn_in_days=config["burn_in_days"],
        observed_days=config["observed_days"],
    )
    pairs = (
        (row.hedging_error_mean, expected.hedging_error_mean),
        (row.hedging_error_rmse, expected.hedging_error_rmse),
        (row.hedging_error_tail_loss, expected.hedging_error_tail_loss),
    )
    rmse = expected.hedging_error_rmse
    # The RMS scale also bounds quote-currency rounding when errors cancel in the mean.
    if rmse is None or any(
        observed is None
        or reference is None
        or not math.isclose(
            observed, reference, rel_tol=0, abs_tol=8 * math.ulp(max(abs(reference), rmse))
        )
        for observed, reference in pairs
    ):
        raise ValueError(
            f"{scenario_id}: hedging error metrics differ from completed contract accounting"
        )


def _cash_matches(value: float, units: int, scale: int) -> bool:
    # At high magnitudes the nearest binary64 value may be more than half a unit away.
    if value == units / scale:
        return True
    numerator, denominator = value.as_integer_ratio()
    return 2 * abs(numerator * scale - units * denominator) < denominator


def _daily_volume_floor(units: int, units_per_whole: int, days: int) -> float:
    # summarize_run aggregates rounded daily shares and notionals (sometimes shares
    # times price), then rounds fsum and the division by days. Allow eight binary64
    # steps below the integer-derived mean for those operations on nonnegative values.
    return math.nextafter(units / (units_per_whole * days), 0.0, steps=8)


def _verify_run(run: dict, source: dict, cell: dict, config: dict) -> dict:
    scenario_id = cell["scenario_id"]
    if (
        run.get("status") != "completed"
        or run.get("effective_config_sha256") != cell["effective_config_sha256"]
        or not matches_pattern(SHA256, source.get("journal_sha256"))
        or run.get("journal_sha256") != source["journal_sha256"]
        or run.get("source_record_sha256") != sha256_bytes(encode_evidence(source))
        or run["applied"] != cell["requested"]
    ):
        raise ValueError(f"{scenario_id}: applied inputs do not match the requested market cell")
    row = RunMetricsRow.from_dict(run["metrics"])
    totals = source["ledger_totals"]
    requested, unfilled, commission_units, equity_anchor, equity_end, positive_fills, zero_fees = (
        totals[key]
        for key in (
            "hedger_requested_lots",
            "hedger_unfilled_lots",
            "hedger_commission_cash_units",
            "hedger_equity_burn_in_cash_units",
            "hedger_equity_terminal_cash_units",
            "positive_cost_fills",
            "zero_booked_fee_fills",
        )
    )
    complete_contracts = totals["complete_contracts_count"]
    if (
        type(complete_contracts) is not int
        or complete_contracts <= 0
        or complete_contracts != row.complete_contracts_count
    ):
        raise ValueError(f"{scenario_id}: missing or inconsistent completed contract accounting")
    case_counts = {
        label: totals[label]
        for label in ("full_fill_orders", "partial_fill_orders", "unfilled_orders")
    }
    if any(type(count) is not int or count < 0 for count in case_counts.values()):
        raise ValueError(f"{scenario_id}: invalid counts of fill outcomes")
    if (
        any(
            type(value) is not int
            for value in (
                requested,
                unfilled,
                commission_units,
                equity_anchor,
                equity_end,
                positive_fills,
                zero_fees,
            )
        )
        or not 0 <= unfilled <= requested
        or sum(case_counts.values()) > requested
        or bool(requested - unfilled)
        != bool(case_counts["full_fill_orders"] + case_counts["partial_fill_orders"])
        or bool(unfilled)
        != bool(case_counts["partial_fill_orders"] + case_counts["unfilled_orders"])
        or not 0 <= zero_fees <= positive_fills
        or commission_units < 0
        or (not row.cost_bps and any((commission_units, positive_fills)))
    ):
        raise ValueError(f"{scenario_id}: invalid booked ledger totals")
    lot_micros = config["instrument"]["lot_size_micros"]
    observed_shares = (requested - unfilled) * lot_micros / SHARE_SCALE
    demand_share_matches = (
        row.unfilled_hedge_demand_share is None
        if requested == 0
        else row.unfilled_hedge_demand_share is not None
        and math.isclose(
            row.unfilled_hedge_demand_share, unfilled / requested, rel_tol=0, abs_tol=1e-12
        )
    )
    cash_scale = 10 ** config["instrument"]["cash_decimal_places"]
    net_pnl_units = equity_end - equity_anchor
    zero_fee_share = zero_fees / positive_fills if positive_fills else None
    if (
        row.fixture_only
        or not _cash_matches(row.total_commission_paid, commission_units, cash_scale)
        or not _cash_matches(row.net_pnl_observed, net_pnl_units, cash_scale)
        or row.zero_booked_fee_share != zero_fee_share
        or (row.seed, row.policy, row.cost_bps)
        != (int(cell["seed"]), cell["policy"], cell["cost_bps"])
        or (row.burn_in_days, row.observed_days, row.days_per_year, row.hedger_count)
        != (
            config["burn_in_days"],
            config["observed_days"],
            config["trading_days_per_year"],
            config["population"]["hedgers"],
        )
        or any(
            value is None
            for value in (
                row.lifetime_net_pnl,
                row.negative_equity_days,
                row.min_hedger_equity,
            )
        )
        or row.equity_observed_days != config["observed_days"]
        or not _cash_matches(row.net_pnl_per_hedger, net_pnl_units, cash_scale * row.hedger_count)
        or (row.cost_bps == 0 and row.total_commission_paid != 0)
        or not 0 <= row.no_trade_day_share <= 1
        or not demand_share_matches
        or not math.isclose(
            row.hedger_executed_shares_per_day,
            observed_shares / row.observed_days,
            rel_tol=0,
            abs_tol=1e-12,
        )
        or not 0 <= row.negative_equity_days <= row.observed_days
    ):
        raise ValueError(f"{scenario_id}: incomplete or inconsistent research market metrics")
    _verify_contract_errors(source, row, config)
    observations, sampled = _source_observations(source, cell, config)
    bounds = {
        "hedger_requested_lots": requested,
        "hedger_filled_lots": requested - unfilled,
        "hedger_unfilled_lots": unfilled,
        "hedger_commission_cash_units": commission_units,
        "positive_cost_fills": positive_fills,
        "zero_booked_fee_fills": zero_fees,
        "nonzero_booked_fee_fills": positive_fills - zero_fees,
        **case_counts,
    }
    for field, bound in bounds.items():
        if sampled[field] > bound:
            raise ValueError(f"{scenario_id}: sampled {field} exceeds the booked ledger total")
    lots = sampled["market_filled_lots"]
    notional = sampled["market_notional_units"]
    days = row.observed_days
    min_shares = _daily_volume_floor(lots * lot_micros, SHARE_SCALE, days)
    min_turnover = _daily_volume_floor(notional, cash_scale, days)
    max_no_trade_share = (days - sampled["market_trade_days"]) / days
    if (
        row.executed_shares_per_day < min_shares
        or row.dollar_volume_per_day < min_turnover
        or row.no_trade_day_share > max_no_trade_share
    ):
        raise ValueError(
            f"{scenario_id}: sampled market activity requires executed_shares_per_day >= "
            f"{min_shares}, dollar_volume_per_day >= {min_turnover} and "
            f"no_trade_day_share <= {max_no_trade_share}"
        )
    if any(count and not sampled[label] for label, count in case_counts.items()):
        raise ValueError(f"{scenario_id}: observed samples do not cover the recorded fill outcomes")
    limit_hits = sum(record["limit_hit"] for record in observations.values())
    if limit_hits > row.limit_hit_count:
        raise ValueError(f"{scenario_id}: original limit hits are absent from aggregate metrics")
    return observations


def _valid_figure(name: str, data: bytes) -> bool:
    if name.endswith(".png"):
        return is_readable_png(data)
    try:
        root = ElementTree.fromstring(data)
    except ElementTree.ParseError:
        return False
    return root.tag in {"svg", "{http://www.w3.org/2000/svg}svg"}


def _verify_figures(
    windows: dict, files: dict, cell: dict, config: dict, observations: dict
) -> None:
    for name, window in windows.items():
        trace = _figure_trace(window, cell, observations, config)
        expected = render_figure(
            trace,
            label=cell["scenario_id"],
            measurements=tuple(window["measurements"]),
            opening_anchor=window["first_step"] == config["burn_in_days"],
            suffix=Path(name).suffix,
        )
        if files[name] != expected:
            raise ValueError(
                f"{name}: figure differs from the sampled market executions and positions"
            )


def verify_interactive_transfer(
    files: dict, manifest: dict, release: Path, *, cell_directory: Path | None = None
) -> None:
    """Check that the frozen evidence accounts for the complete, originally planned transfer."""
    config = parse_market_config(files[CONFIG_NAME])
    verify_market_release_config(config, release)
    plan = parse_evidence_object(files[PLAN_NAME], PLAN_NAME)
    selection = parse_evidence_object(files["selection.json"], "selection.json")
    provenance = build_plan_provenance(
        market_commit=manifest["source_commit"],
        market_config_sha256=manifest["files"][CONFIG_NAME],
        release_provenance=read_release_provenance(release),
        dataset_pin=parse_evidence_object(files["dataset-pin.json"], "dataset-pin.json"),
        run=parse_evidence_object(files["run.json"], "run.json"),
        checkpoint_sha256=manifest["files"]["checkpoint.json"],
        selection_sha256=manifest["files"]["selection.json"],
        normalization_sha256=manifest["normalization_sha256"],
    )
    if encode_evidence(plan) != encode_evidence(build_market_plan(config, selection, provenance)):
        raise ValueError("market plan differs from the pinned inputs and protocol scope")
    evidence = parse_evidence_object(files[EVIDENCE_NAME], EVIDENCE_NAME)
    if (
        evidence.get("purpose") != EVIDENCE_PURPOSE
        or evidence.get("final_test_included") is not False
        or evidence.get("fixture_only") is not False
        or evidence.get("plan_sha256") != manifest["files"][PLAN_NAME]
        or evidence.get("source_sha256") != manifest["files"][SOURCE_NAME]
        or evidence.get("provenance") != provenance
        or not matches_pattern(SHA256, evidence.get("executable_sha256"))
    ):
        raise ValueError(
            "interactive validation evidence must come from the pinned research market and plan"
        )
    expected_artifacts = {
        name: manifest["files"][name] for name in [ACTIONS_NAME, *evidence["figures"]]
    }
    if evidence.get("artifact_sha256") != expected_artifacts:
        raise ValueError("interactive validation artifact SHA256 differs from the frozen files")
    source = parse_evidence_object(files[SOURCE_NAME], SOURCE_NAME)
    if (
        type(source.get("schema_version")) is not int
        or source["schema_version"] not in (1, 2)
        or source.get("purpose") != "interactive_market_runner_source"
        or source.get("split") != "validation"
        or source.get("fixture_only") is not False
        or source.get("final_test_included") is not False
        or source.get("source_commit") != provenance["market_source_commit"]
        or source.get("executable_sha256") != evidence["executable_sha256"]
        or source.get("plan_sha256") != manifest["files"][PLAN_NAME]
    ):
        raise ValueError(
            "original research market source differs from the validated plan and executable"
        )
    cells = {cell["scenario_id"]: cell for cell in plan["cells"]}
    reports = evidence.get("runs")
    by_id = {}
    if not isinstance(reports, list):
        raise ValueError("missing interactive validation artifacts: completed market cell reports")
    for run in reports:
        identifier = run["scenario_id"]
        if identifier in by_id or identifier not in cells:
            raise ValueError(f"duplicate or unexpected market cell: {identifier}")
        by_id[identifier] = run
    if missing := sorted(cells.keys() - by_id.keys()):
        raise ValueError(f"missing {len(missing)} completed market cells, first is {missing[0]}")

    dl_ids = {key for key, cell in cells.items() if cell["policy"] == "dl"}
    if set(evidence["scenario_ids"]) != dl_ids:
        raise ValueError("declared interactive scenarios must cover all 250 planned DL cells")
    actions = defaultdict(dict)
    for action in parse_evidence_object(files[ACTIONS_NAME], ACTIONS_NAME)["records"]:
        identifier = action["scenario_id"]
        key = (action["observation_step"], action["hedger_id"])
        if (
            identifier not in dl_ids
            or key in actions[identifier]
            or action["fee_bps"] != cells[identifier]["cost_bps"]
        ):
            raise ValueError(
                f"{identifier}: duplicate or mismatched DL action scenario, observation or fee"
            )
        actions[identifier][key] = action

    windows_by_cell = _figure_windows_by_cell(evidence, files, cells, config)
    journal_digests = set()
    for row in source_rows(source, cell_directory):
        identifier = row["scenario_id"]
        if identifier not in by_id:
            raise ValueError(f"duplicate or unexpected original market cell: {identifier}")
        digest = row["journal_sha256"]
        if not matches_pattern(SHA256, digest) or digest in journal_digests:
            raise ValueError(f"{identifier}: invalid or reused original journal SHA256")
        journal_digests.add(digest)
        observations = _verify_run(by_id.pop(identifier), row, cells[identifier], config)
        _verify_figures(
            windows_by_cell.get(identifier, {}), files, cells[identifier], config, observations
        )
        if identifier in dl_ids:
            cell_actions = actions.pop(identifier, {})
            if observations.keys() != cell_actions.keys():
                raise ValueError(
                    "DL action coverage differs from the original interactive observations"
                )
            for key, action in cell_actions.items():
                _execution_orders(action, observations[key], config)
    if by_id:
        raise ValueError(f"missing {len(by_id)} original market cells, first is {min(by_id)}")


def _completed_contract_rotation(config: dict) -> set[tuple[int, int, int]]:
    """Return (contract ID, issue step, expiry step) for the observed window."""
    hedgers = config["population"]["hedgers"]
    tenor = config["call"]["maturity_days"]
    first_issue = config["burn_in_days"]
    last_issue = first_issue + config["observed_days"] - tenor
    # Rust Rotation::issue_due_with assigns seller i to phase i % tenor.
    return {
        (issue * hedgers + seller_index, issue, issue + tenor)
        for issue in range(first_issue, last_issue + 1)
        for seller_index in range(issue % tenor, hedgers, tenor)
    }


def _figure_trace(window: dict, cell: dict, observations: dict, config: dict) -> HedgeTrace:
    agent = window["hedger_id"]
    first, last = window["first_step"], window["last_step"]
    anchor = first == config["burn_in_days"]
    days = []
    # Decisions at close t book their fills and closing balance in auction t+1.
    for step in range(first if anchor else first - 1, last):
        record = observations.get((step, agent))
        if record is None:
            raise ValueError(f"{cell['scenario_id']}: missing figure observation {(step, agent)}")
        if anchor and step == first:
            days.append(HedgeDay(step, record["opening_lots"], 0, 0))
        if days and days[-1].closing_lots != record["opening_lots"]:
            raise ValueError(
                f"{cell['scenario_id']}: discontinuous figure position at close {step}"
            )
        bought = sum(fill["lots"] for fill in record["fills"] if fill["buyer"] == agent)
        sold = sum(fill["lots"] for fill in record["fills"] if fill["seller"] == agent)
        days.append(HedgeDay(step + 1, record["closing_lots"], bought, sold))
    return HedgeTrace(
        agent,
        int(cell["seed"]),
        cell["requested"]["one_way_commission"],
        config["instrument"]["lot_size_micros"],
        tuple(days),
    )


def _figure_windows_by_cell(evidence: dict, files: dict, cells: dict, config: dict) -> dict:
    windows = evidence["figure_windows"]
    fields = set()
    by_cell = defaultdict(dict)
    if windows.keys() != set(evidence["figures"]):
        raise ValueError("positions and trades figure windows must cover the declared figures")
    for name, window in windows.items():
        first = window["first_step"]
        last = window["last_step"]
        kinds = window["measurements"]
        if (
            window["scenario_id"] not in cells
            or type(window["hedger_id"]) is not int
            or not 160 <= window["hedger_id"] < 200
            or type(first) is not int
            or type(last) is not int
            or not config["burn_in_days"]
            <= first
            < last
            <= config["burn_in_days"] + config["observed_days"]
            or not isinstance(kinds, list)
            or not kinds
            or not all(kind in ("positions", "trades") for kind in kinds)
        ):
            raise ValueError(f"{name}: invalid validation figure window")
        if not _valid_figure(name, files[name]):
            raise ValueError(f"{name}: file contents do not match the declared PNG or SVG format")
        by_cell[window["scenario_id"]][name] = window
        fields.update(kinds)
    if fields != {"positions", "trades"}:
        raise ValueError("missing interactive validation artifacts: positions and trades figures")
    return by_cell
