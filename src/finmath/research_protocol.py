"""Registered v1 rules shared by training, selection, market handoff and freeze."""

import json
from importlib.resources import files
from itertools import product

from finmath.data_release import parse_finite_json

RESOURCE = "protocol-v1.json"
SOURCE = f"research/{RESOURCE}"


def read_protocol(data: bytes) -> dict:
    document = parse_finite_json(data, source=SOURCE)
    if (
        not isinstance(document, dict)
        or type(document.get("schema_version")) is not int
        or document["schema_version"] != 1
        or document.get("protocol_version") != "1.0-draft"
    ):
        raise ValueError(f"{SOURCE}: unsupported research protocol version")
    # These settings describe implemented operations, including the checkpoint layout.
    selection = document.get("dl_selection")
    supported = {
        "policy": "one-commission-conditional-mlp",
        "hidden_layers": 2,
        "activation": "tanh",
        "risk": "entropic",
        "cost_aggregation": "mean-of-five-per-cost-entropic-risks",
    }
    if not isinstance(selection, dict) or any(
        type(selection.get(key)) is not type(value) or selection[key] != value
        for key, value in supported.items()
    ):
        raise ValueError(f"{SOURCE}: unsupported training recipe")
    return document


PROTOCOL = read_protocol(files("finmath").joinpath(RESOURCE).read_bytes())


def verify_committed_protocol(data: bytes) -> None:
    # Preserve JSON types in the comparison. Python equality equates true with 1.
    committed = read_protocol(data)
    if json.dumps(committed, sort_keys=True) != json.dumps(PROTOCOL, sort_keys=True):
        raise ValueError(f"{SOURCE}: committed protocol differs from the packaged revision")


def seed_range(split: str) -> range:
    first, last = PROTOCOL["seed_ranges_inclusive"][split]
    return range(first, last + 1)


_selection = PROTOCOL["dl_selection"]
COMMISSION_GRID = tuple(map(float, PROTOCOL["one_way_commissions"]))
FEES_BPS = tuple(round(rate * 10_000) for rate in COMMISSION_GRID)
if (
    len(COMMISSION_GRID) != 5
    or len(set(FEES_BPS)) != 5
    or tuple(fee / 10_000 for fee in FEES_BPS) != COMMISSION_GRID
):
    raise ValueError(
        f"{SOURCE}: selection requires five distinct commissions in whole basis points"
    )
BAND_WIDTHS = tuple(sorted(map(float, PROTOCOL["band_width_candidates"])))
WIDTHS = tuple(sorted(_selection["widths"]))
LEARNING_RATES = tuple(sorted(_selection["learning_rates"]))
TRAINING_SEED = _selection["training_seed"]
BATCH_SIZE = _selection["batch_episodes_per_cost"]
RISK_AVERSION = float(_selection["risk_aversion"])
CHECKPOINT_INTERVAL = _selection["checkpoint_interval_epochs"]
MAX_EPOCHS = _selection["max_epochs"]
CHECKPOINT_EPOCHS = tuple(range(CHECKPOINT_INTERVAL, MAX_EPOCHS + 1, CHECKPOINT_INTERVAL))
CHECKPOINTS = tuple(product(WIDTHS, LEARNING_RATES, CHECKPOINT_EPOCHS))
REPLAY_HORIZON = PROTOCOL["call"]["maturity_days"]
DAYS_PER_YEAR = PROTOCOL["trading_days_per_year"]
CRITERION = _selection["cost_aggregation"]
# Protocol §7.2 breaks ties against the global minimum.
TIE_TOLERANCE = 1e-8
RECIPE = {
    "hidden_layers": _selection["hidden_layers"],
    "activation": _selection["activation"],
    "loss": _selection["risk"],
    "cost_aggregation": CRITERION,
    "checkpoint_interval_epochs": CHECKPOINT_INTERVAL,
}
