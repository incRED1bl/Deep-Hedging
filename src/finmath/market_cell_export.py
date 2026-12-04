"""Export one completed interactive validation cell from its Rust ledger and decisions."""

# AI assistance: OpenAI Codex. Market accounting and transfer contracts: issues #14 and #16.

import argparse
import json
import math
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

from finmath.data_release import sha256_file
from finmath.experiments.market_fixture import _money_units, summarize_journal
from finmath.experiments.registry import Run
from finmath.finance import Instrument
from finmath.market_evidence import (
    PLAN_NAME,
    _execution_orders,
    _verify_run,
    check_output_destination,
    encode_evidence,
    parse_evidence_object,
    read_evidence_file,
    read_handoff,
)
from finmath.metrics import ContractOutcome, RunMetricsRow, aggregate_contract_errors
from finmath.mlp_checkpoint import MlpCheckpoint
from finmath.validation_evidence import ACTION_TOLERANCE, sha256_bytes


def _journal_digest(directory: Path) -> str:
    paths = sorted(directory.iterdir())
    # The journal reader checks the configured horizon and record sequence.
    if (
        not paths
        or len({p.suffix for p in paths}) != 1
        or any(
            p.is_symlink()
            or not p.is_file()
            or p.suffix not in {".json", ".jsonl"}
            or len(p.stem) != 10
            or not p.stem.isascii()
            or not p.stem.isdigit()
            for p in paths
        )
    ):
        raise ValueError("unexpected file in the completed market journal")
    files = [
        {"path": p.name, "size_bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in paths
    ]
    return sha256_bytes(encode_evidence({"files": files}))


class _CellEvidence:
    def __init__(self, config: dict, cell: dict, figure_windows: Sequence[Sequence[int]]):
        self.burn_in = config["burn_in_days"]
        self.currency = config["instrument"]["quote_currency"]
        self.cell = cell
        population = config["population"]
        self.hedgers = range(
            sum(population.values()) - population["hedgers"], sum(population.values())
        )
        last_close = self.burn_in + config["observed_days"]
        self.figure_keys = set()
        for agent, first, last in figure_windows:
            if (
                any(type(value) is not int for value in (agent, first, last))
                or agent not in self.hedgers
                or not self.burn_in <= first < last <= last_close
            ):
                raise ValueError(f"invalid figure window {(agent, first, last)}")
            # Auction t+1 books the decision from close t. At burn-in the figure
            # starts at that close's opening balance for the observed window.
            first_observation = max(self.burn_in, first - 1)
            self.figure_keys.update((step, agent) for step in range(first_observation, last))
        self.opening = {}
        self.initial_equity = {}
        self.active = {}
        self.contracts = []
        self.observations = {}
        self.fill_samples = {}
        self.totals = dict.fromkeys(
            (
                "hedger_requested_lots",
                "hedger_unfilled_lots",
                "hedger_commission_cash_units",
                "positive_cost_fills",
                "zero_booked_fee_fills",
                "full_fill_orders",
                "partial_fill_orders",
                "unfilled_orders",
            ),
            0,
        )
        self.minimum_equities = []
        self.previous_close = self.previous_volatility = None
        instrument = config["instrument"]
        self.instrument = Instrument(
            instrument["cash_decimal_places"],
            instrument["tick_value_per_share"],
            instrument["lot_size_micros"],
        )

    def record(self, day: dict) -> None:
        step = day["step"]
        if step == 0:
            self.opening = day
            self.initial_equity = {
                p["agent"]: _money_units(p["cash"], self.currency)
                + self.instrument.stock_value(day["close_ticks"], p["net_lots"])
                for p in day["postings"]
                if p["type"] == "opening" and p["agent"] in self.hedgers
            }
            if self.initial_equity.keys() != set(self.hedgers):
                raise ValueError("missing opening hedger portfolios")
            pnl = dict.fromkeys(self.hedgers, 0)
        else:
            if "hedge_orders" not in day:
                raise ValueError("validation cell needs a journal recorded with --hedge-orders")
            pnl = {
                order["agent"]: _money_units(order["closing_lifetime_pnl"], self.currency)
                for order in day["hedge_orders"]
            }
        if step > self.burn_in:
            self._orders(day)
        for posting in day["postings"]:
            if posting["type"] not in ("call_issue", "call_settlement"):
                continue
            contract = posting["contract"]
            agent = contract["seller"]
            if posting["type"] == "call_issue":
                self.active[agent] = (contract, day["close_ticks"], pnl[agent])
            else:
                issued, close, issue_pnl = self.active.pop(agent)
                if issued != contract:
                    raise ValueError("settlement differs from issued contract")
                if contract["issued_at"] >= self.burn_in:
                    # At a roll the next ATM call's mark exactly offsets its premium. The
                    # change in marked equity transfers carried stock at both endpoint closes.
                    self.contracts.append(
                        {
                            **{
                                k: contract[k]
                                for k in ("id", "issued_at", "expires_at", "size_shares")
                            },
                            "issue_close_ticks": close,
                            "net_pnl_cash_units": pnl[agent] - issue_pnl,
                            "settled": True,
                        }
                    )
        equity = [self.initial_equity[a] + pnl[a] for a in self.hedgers]
        if step == self.burn_in:
            self.totals["hedger_equity_burn_in_cash_units"] = sum(equity)
        if step > self.burn_in:
            self.minimum_equities.append(min(equity))
        if day["terminal"] is not None:
            self.totals["hedger_equity_terminal_cash_units"] = sum(equity)
            self.totals["complete_contracts_count"] = len(self.contracts)
        self.previous_close = day["close_ticks"]
        self.previous_volatility = day["annualized_volatility"]

    def _orders(self, day: dict) -> None:
        fills_by_agent = defaultdict(list)
        for fill in day["postings"]:
            if fill["type"] != "fill":
                continue
            fee = _money_units(fill["fee_per_side"], self.currency)
            if self.cell["cost_bps"]:
                self.totals["positive_cost_fills"] += 1
                self.totals["zero_booked_fee_fills"] += fee == 0
            for party in (fill["buyer"], fill["seller"]):
                if party in self.hedgers:
                    self.totals["hedger_commission_cash_units"] += fee
                    fills_by_agent[party].append(fill)
        for order in day["hedge_orders"]:
            agent = order["agent"]
            submitted, filled = int(order["submitted_lots"]), int(order["filled_lots"])
            self.totals["hedger_requested_lots"] += abs(submitted)
            self.totals["hedger_unfilled_lots"] += abs(submitted) - abs(filled)
            case = None
            if submitted:
                case = (
                    "unfilled_orders"
                    if not filled
                    else "full_fill_orders"
                    if filled == submitted
                    else "partial_fill_orders"
                )
                self.totals[case] += 1
            key = (day["step"] - 1, agent)
            if (case in self.fill_samples and key not in self.figure_keys) or (
                self.cell["policy"] == "dl" and agent not in self.active
            ):
                continue
            fills = fills_by_agent[agent]
            sample = {
                "observation_step": key[0],
                "hedger_id": agent,
                **{
                    k: order[k]
                    for k in ("opening_lots", "closing_lots", "limit_hit", "target_shares")
                },
                "requested_lots": int(order["requested_lots"]),
                "submitted_lots": submitted,
                "fills": fills,
                "stock_cash_delta_units": sum(
                    f["notional"]["units"] * (-1 if f["buyer"] == agent else 1)
                    - f["fee_per_side"]["units"]
                    for f in fills
                ),
            }
            if self.cell["policy"] == "dl":
                contract = self.active[agent][0]
                sample.update(
                    observation={
                        "close_ticks": self.previous_close,
                        "strike_ticks": contract["strike_ticks"],
                        "expires_at": contract["expires_at"],
                        "annualized_volatility": self.previous_volatility,
                    },
                    features=order["features"],
                    target_fraction=order["target_fraction"],
                )
            self.fill_samples.setdefault(case, key)
            self.observations[key] = sample

    def samples(self) -> list[dict]:
        missing = self.figure_keys - self.observations.keys()
        if missing:
            raise ValueError(f"missing original figure observation {min(missing)}")
        no_order = self.fill_samples.get(None)
        if no_order is not None and len(self.fill_samples) > 1 and no_order not in self.figure_keys:
            del self.observations[no_order]
        return list(self.observations.values())


def export_cell(
    config_path: Path,
    journal: Path,
    cell: dict,
    *,
    figure_windows: Sequence[Sequence[int]] = (),
) -> tuple[dict, dict, list[dict]]:
    """Produce and verify one source row, run row and its originally recorded DL actions."""
    config_data = read_evidence_file(config_path, cell["effective_config_sha256"])
    config = parse_evidence_object(config_data, "effective market config")
    evidence = _CellEvidence(config, cell, figure_windows)
    digest = _journal_digest(journal)
    metrics, _ = summarize_journal(
        journal,
        config,
        run=Run(0, cell["policy"], cell["cost_bps"], int(cell["seed"])),
        band_half_width=cell["requested"]["band_half_width"],
        observe_day=evidence.record,
    )
    if _journal_digest(journal) != digest:
        raise ValueError("journal files changed during the export")
    source = {
        "scenario_id": cell["scenario_id"],
        "effective_config_json": config_data.decode("utf-8"),
        "opening": evidence.opening,
        "journal_sha256": digest,
        "contract_outcomes": evidence.contracts,
        "ledger_totals": evidence.totals,
        "observations": evidence.samples(),
    }
    tick = config["instrument"]["tick_value_per_share"]
    errors = aggregate_contract_errors(
        [
            ContractOutcome(
                c["issued_at"],
                c["expires_at"],
                c["size_shares"],
                c["issue_close_ticks"] * tick,
                c["net_pnl_cash_units"],
            )
            for c in evidence.contracts
        ],
        burn_in_days=config["burn_in_days"],
        observed_days=config["observed_days"],
    )
    scale = 10 ** config["instrument"]["cash_decimal_places"]
    metrics.update(
        fixture_only=False,
        hedging_error_mean=errors.hedging_error_mean,
        hedging_error_rmse=errors.hedging_error_rmse,
        hedging_error_tail_loss=errors.hedging_error_tail_loss,
        equity_observed_days=len(evidence.minimum_equities),
        negative_equity_days=sum(v < 0 for v in evidence.minimum_equities),
        min_hedger_equity=min(evidence.minimum_equities) / scale,
    )
    # Divide exact cash units once, including for the per-hedger binary64 result.
    net = (
        evidence.totals["hedger_equity_terminal_cash_units"]
        - evidence.totals["hedger_equity_burn_in_cash_units"]
    )
    metrics["net_pnl_per_hedger"] = net / (scale * len(evidence.hedgers))
    run = {
        "scenario_id": cell["scenario_id"],
        "status": "completed",
        "applied": cell["requested"],
        "effective_config_sha256": cell["effective_config_sha256"],
        "journal_sha256": digest,
        "source_record_sha256": sha256_bytes(encode_evidence(source)),
        "metrics": RunMetricsRow.from_dict(metrics).to_dict(),
    }
    samples = _verify_run(run, source, cell, config)
    actions = []
    if cell["policy"] == "dl":
        model = MlpCheckpoint.loads(evidence.opening["metadata"]["policy"]["checkpoint_json"])
        for record in samples.values():
            action = {
                "scenario_id": cell["scenario_id"],
                "fee_bps": cell["cost_bps"],
                **{
                    k: record[k]
                    for k in ("observation_step", "hedger_id", "features", "target_fraction")
                },
            }
            _execution_orders(action, record, config)
            (actual,) = model.target_fractions([action["features"]])
            if not math.isclose(
                actual, action["target_fraction"], rel_tol=0, abs_tol=ACTION_TOLERANCE
            ):
                raise ValueError("checkpoint inference differs from the original market decision")
            actions.append(action)
    return source, run, actions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoff", type=Path, required=True)
    parser.add_argument("--handoff-sha256", required=True)
    parser.add_argument("--scenario-id", required=True)
    parser.add_argument("--cell-dir", type=Path, required=True)
    parser.add_argument(
        "--figure-window",
        type=int,
        nargs=3,
        action="append",
        default=[],
        metavar=("HEDGER_ID", "FIRST_STEP", "LAST_STEP"),
        help="Retain original observations for an inclusive figure window. Repeat as needed.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        check_output_destination(args.output, args.handoff, args.cell_dir)
        _, files = read_handoff(args.handoff, args.handoff_sha256)
        cells = [
            c for c in json.loads(files[PLAN_NAME])["cells"] if c["scenario_id"] == args.scenario_id
        ]
        if len(cells) != 1:
            raise ValueError("expected exactly one matching validation cell")
        source, run, actions = export_cell(
            args.cell_dir / "config.json",
            args.cell_dir / "journal",
            cells[0],
            figure_windows=args.figure_window,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as temp:
            draft = Path(temp) / "cell"
            draft.mkdir()
            for name, row in (
                ("source.json", source),
                ("run.json", run),
                ("actions.json", {"records": actions}),
            ):
                (draft / name).write_bytes(encode_evidence(row))
            check_output_destination(args.output, args.handoff, args.cell_dir)
            draft.rename(args.output)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Market cell export failed: {error}\n")


if __name__ == "__main__":
    main()
