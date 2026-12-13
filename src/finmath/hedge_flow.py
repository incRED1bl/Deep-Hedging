"""Summarize executed hedger flow in completed market journals (protocol §4.3)."""

import argparse
import json
from math import log
from pathlib import Path
from statistics import correlation

from finmath.experiments.market_fixture import POLICY_ARGUMENTS, _integer
from finmath.finance.accounting import SHARE_SCALE
from finmath.market_cell_export import _journal_digest
from finmath.market_journal import journal_days
from finmath.metrics import _check_seed, validate_no_trade_close
from finmath.research_protocol import COMMISSION_GRID
from finmath.statistics.analysis import _quantile_sorted

POLICIES = {method: policy for policy, method in POLICY_ARGUMENTS.items()}


def _auction(day: dict, hedgers: range) -> tuple[int, int, int]:
    """Return net lots, gross lots and distinct active hedgers from booked fills."""
    active = set()
    bought = sold = traded = 0
    for fill in day["postings"]:
        if fill["type"] != "fill":
            continue
        lots = _integer(fill["lots"], "filled lots", minimum=1)
        buyer = _integer(fill["buyer"], "buyer", minimum=0)
        seller = _integer(fill["seller"], "seller", minimum=0)
        if buyer == seller or max(buyer, seller) >= hedgers.stop:
            raise ValueError(f"journal {day['step']}: invalid fill parties")
        traded += lots
        if buyer in hedgers:
            active.add(buyer)
            bought += lots
        if seller in hedgers:
            active.add(seller)
            sold += lots
    if traded != _integer(day["traded_lots"], "traded lots", minimum=0):
        raise ValueError(f"journal {day['step']}: traded lots differ from bilateral fills")
    return bought - sold, bought + sold, len(active)


def summarize_hedge_flow(journal: Path) -> dict:
    """Use all observed auctions, with both members of each lag pair inside the window."""
    digest = _journal_digest(journal)
    metadata = next(journal_days(journal, 0, complete=False))["metadata"]
    _check_seed(metadata["seed"])
    policy = POLICIES.get(metadata["policy"]["method"])
    rate = metadata["one_way_commission"]
    if policy is None or type(rate) not in (int, float) or rate not in COMMISSION_GRID:
        raise ValueError("unexpected market policy or commission")
    burn_in = _integer(metadata["burn_in_days"], "burn-in days", minimum=0)
    days = _integer(metadata["observed_days"], "observed days", minimum=1)
    lot_size = _integer(metadata["lot_size_micros"], "lot size", minimum=1) / SHARE_SCALE
    population = metadata["population"]
    first = sum(
        _integer(population[name], name, minimum=0)
        for name in ("fundamentalists", "trend_traders", "noise_traders")
    )
    hedgers = range(first, first + _integer(population["hedgers"], "hedgers", minimum=1))
    flows, volumes, returns = [], [], []
    active_count = 0
    previous = None
    for day in journal_days(journal, burn_in + days, complete=True):
        step = day["step"]
        if day["included_in_metrics"] is not (step > burn_in):
            raise ValueError(f"journal {step}: inconsistent burn-in marker")
        close = _integer(day["close_ticks"], "close ticks", minimum=1)
        net, gross, active = _auction(day, hedgers)
        if step:
            validate_no_trade_close(step, previous, close, day["traded_lots"])
        if step > burn_in:
            flows.append(net)
            volumes.append(gross)
            active_count += active
            returns.append(log(close / previous))
        previous = close

    # At auction t the last known return is r[t-1]. Never use the final close as a predictor.
    lagged, current = returns[:-1], flows[1:]
    rho = None
    if len(set(lagged)) > 1 and len(set(current)) > 1:
        rho = correlation(lagged, current)
    volumes.sort()
    return {
        "journal_sha256": digest,
        "seed": str(metadata["seed"]),
        "policy": policy,
        "cost_bps": round(rate * 10000),
        "first_step": burn_in + 1,
        "last_step": burn_in + days,
        "observed_days": days,
        "mean_signed_flow_shares": sum(flows) * lot_size / days,
        "mean_volume_shares": sum(volumes) * lot_size / days,
        "mean_active_share": active_count / (days * len(hedgers)),
        "volume_p95_shares": _quantile_sorted(volumes, 0.95) * lot_size,
        "volume_p99_shares": _quantile_sorted(volumes, 0.99) * lot_size,
        "lag_pairs": len(lagged),
        "lag_return_correlation": rho,
    }


def summarize_work(work: Path) -> dict:
    """Read the runner's cells and reconcile a published matrix when present."""
    cells = sorted(path for path in (work / "cells").iterdir() if path.is_dir())
    if not cells:
        raise ValueError("no market cells")
    matrix = work / "matrix"
    expected = {}
    if matrix.exists():
        rows = json.loads((matrix / "runs.json").read_bytes())["runs"]
        expected = {row["scenario_id"]: row["journal_sha256"] for row in rows}
        if len(expected) != len(rows) or expected.keys() != {path.name for path in cells}:
            raise ValueError("market cells differ from the published matrix")
    split = "final-test" if cells[0].name.startswith("final-test-") else "validation"
    runs = []
    for path in cells:
        row = summarize_hedge_flow(path / "journal")
        identifier = f"{split}-{row['seed']}-{row['policy']}-{row['cost_bps']}bps"
        if identifier != path.name:
            raise ValueError(f"{path.name}: scenario ID differs from journal metadata")
        if expected and row["journal_sha256"] != expected[identifier]:
            raise ValueError(f"{identifier}: journal SHA256 differs from the published matrix")
        runs.append({"scenario_id": identifier, **row})
    return {"schema_version": 1, "split": split, "matrix_checked": bool(expected), "runs": runs}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="market runner work directory")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(summarize_work(args.work), allow_nan=False, indent=2))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"hedge flow analysis failed: {error}\n")


if __name__ == "__main__":
    main()
