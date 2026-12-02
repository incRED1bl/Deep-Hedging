"""Check the portable checkpoint contract without importing PyTorch."""

# AI assistance: OpenAI ChatGPT, 2026-11-28 (portable inference test cases).

import json
import math

import pytest

from finmath.mlp_checkpoint import MlpCheckpoint


def _checkpoint() -> dict:
    return {
        "schema_version": 2,
        "normalization": {"mean": [1, 0, 0, 0, 0, 0], "scale": [2, 1, 1, 1, 1, 1]},
        "layers": [
            {"weights": [[2, 0, 0, 0, 0, 0]], "bias": [0]},
            {"weights": [[3]], "bias": [0.25]},
            {"weights": [[4]], "bias": [-0.5]},
        ],
    }


def test_batch_and_roundtrip(tmp_path):
    data = _checkpoint()
    path = tmp_path / "checkpoint.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    model = MlpCheckpoint.load(path)
    rows = [[first, 0, 0, 0, 0, 0] for first in (0.5, 1.0, 2.0)]
    logits = [4 * math.tanh(3 * math.tanh(row[0] - 1) + 0.25) - 0.5 for row in rows]
    assert model.target_fractions(rows) == pytest.approx(
        [1 / (1 + math.exp(-logit)) for logit in logits], rel=1e-14
    )
    assert model.target_fractions([]) == []


@pytest.mark.parametrize("logit, expected", [(1000, 1.0), (-1000, 0.0)])
def test_target_stays_bounded(logit, expected):
    data = _checkpoint()
    data["layers"][2] = {"weights": [[0]], "bias": [logit]}
    model = MlpCheckpoint.loads(json.dumps(data))
    assert model.target_fractions([[0] * 6]) == [expected]


@pytest.mark.parametrize(
    "changes",
    [
        {"schema_version": 1},
        {"schema_version": True},
        {"extra": 1},
        {"normalization": {"mean": [0] * 6, "scale": [1, 1, 1, 1, 1, 0]}},
        {"normalization": {"mean": [0] * 6, "scale": [1, 1, 1, 1, 1, float("nan")]}},
        {"layers": []},
        {"layers": _checkpoint()["layers"][:2] + [{"weights": [[0, 0]], "bias": [0]}]},
    ],
)
def test_rejects_invalid_checkpoint(changes):
    with pytest.raises(ValueError):
        MlpCheckpoint.loads(json.dumps(_checkpoint() | changes))


def test_rejects_nonfinite_and_malformed_features():
    model = MlpCheckpoint.loads(json.dumps(_checkpoint()))
    for row in ([0] * 5, [float("inf")] * 6):
        with pytest.raises(ValueError):
            model.target_fractions([row])


def test_rejects_duplicate_fields_and_non_utf8_checkpoints():
    valid = json.dumps(_checkpoint())
    duplicate = valid.replace('"schema_version": 2', '"schema_version": 2, "schema_version": 2')
    with pytest.raises(ValueError, match="duplicate JSON field"):
        MlpCheckpoint.loads(duplicate)
    with pytest.raises(UnicodeError):
        MlpCheckpoint.loads(valid.encode("utf-16"))
