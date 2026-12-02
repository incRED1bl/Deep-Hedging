"""Portable inference for the two-hidden-layer hedge policy."""

# AI assistance: OpenAI ChatGPT, 2026-11-28 (schema and inference implementation).

import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

FEATURES = (
    "log_moneyness",
    "time_to_expiry_years",
    "annualized_volatility",
    "position_fraction",
    "hedge_direction",
    "one_way_commission",
)


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("checkpoint contains a duplicate JSON field")
    return fields


def _fields(value: object, *names: str) -> dict:
    if not isinstance(value, dict) or value.keys() != set(names):
        raise ValueError(f"expected an object with fields {', '.join(names)}")
    return value


def _vector(value: object, size: int) -> tuple[float, ...]:
    if not isinstance(value, list) or len(value) != size:
        raise ValueError(f"expected a vector of length {size}")
    try:
        if any(type(item) not in (int, float) or not math.isfinite(item) for item in value):
            raise ValueError("expected finite numeric values")
        return tuple(map(float, value))
    except OverflowError as error:
        raise ValueError("expected finite numeric values") from error


@dataclass(frozen=True)
class _Layer:
    weights: tuple[tuple[float, ...], ...]
    bias: tuple[float, ...]

    @classmethod
    def parse(cls, data: object, input_size: int, output_size: int) -> "_Layer":
        fields = _fields(data, "weights", "bias")
        weights = fields["weights"]
        if not isinstance(weights, list) or len(weights) != output_size:
            raise ValueError(f"expected {output_size} rows of weights")
        return cls(
            tuple(_vector(row, input_size) for row in weights),
            _vector(fields["bias"], output_size),
        )

    def evaluate(self, row: Sequence[float]) -> tuple[float, ...]:
        values = tuple(
            bias + sum(weight * value for weight, value in zip(weights, row, strict=True))
            for bias, weights in zip(self.bias, self.weights, strict=True)
        )
        if not all(map(math.isfinite, values)):
            raise ValueError("non-finite affine output")
        return values


@dataclass(frozen=True)
class MlpCheckpoint:
    """Checkpoint v2, with normalization embedded alongside weights."""

    mean: tuple[float, ...]
    scale: tuple[float, ...]
    layers: tuple[_Layer, _Layer, _Layer]

    @property
    def width(self) -> int:
        return len(self.layers[0].bias)

    @classmethod
    def load(cls, path: Path) -> "MlpCheckpoint":
        return cls.loads(path.read_bytes())

    @classmethod
    def loads(cls, text: str | bytes) -> "MlpCheckpoint":
        if isinstance(text, bytes):
            text = text.decode("utf-8")
        data = _fields(
            json.loads(text, object_pairs_hook=_unique_object),
            "schema_version",
            "normalization",
            "layers",
        )
        if type(data["schema_version"]) is not int or data["schema_version"] != 2:
            raise ValueError("expected checkpoint schema version 2")
        normalization = _fields(data["normalization"], "mean", "scale")
        size = len(FEATURES)
        mean = _vector(normalization["mean"], size)
        scale = _vector(normalization["scale"], size)
        if any(value <= 0 for value in scale):
            raise ValueError("normalization scale must be positive")
        layers = data["layers"]
        if not isinstance(layers, list) or len(layers) != 3:
            raise ValueError("expected three affine layers")
        first = _fields(layers[0], "weights", "bias")
        if not isinstance(first["bias"], list) or not first["bias"]:
            raise ValueError("expected a nonempty hidden layer")
        width = len(first["bias"])
        return cls(
            mean,
            scale,
            (
                _Layer.parse(first, size, width),
                _Layer.parse(layers[1], width, width),
                _Layer.parse(layers[2], width, 1),
            ),
        )

    def target_fractions(self, rows: Iterable[Sequence[float]]) -> list[float]:
        """Return one sigmoid fraction per raw feature row."""
        targets = []
        for row in rows:
            values = _vector(list(row), len(FEATURES))
            values = tuple(
                (value - mean) / scale
                for value, mean, scale in zip(values, self.mean, self.scale, strict=True)
            )
            for layer in self.layers[:2]:
                values = tuple(map(math.tanh, layer.evaluate(values)))
            (logit,) = self.layers[2].evaluate(values)
            targets.append(0.5 + 0.5 * math.tanh(logit / 2))
        return targets
