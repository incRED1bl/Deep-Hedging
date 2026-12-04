"""Generate fixed train and validation paths with a pinned Rust reference market."""

# AI assistance: OpenAI Codex. Simulated closes and causal vol are exported by Rust.
import argparse
import csv
import math
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType

from finmath.calibration.objective import verify_replay_calibration
from finmath.data_release import parse_finite_json, read_seeds, sha256_file
from finmath.training_input import REPLAY_SEED_RANGES

_OBSERVED_VOLATILITY_MODEL = "rolling_sample_sd_log_returns_20_v1"
_COLUMNS = ["seed", "step", "close_ticks", "annualized_volatility"]


def _read_object(path: Path) -> dict:
    content = path.read_bytes()
    if b"REPLACE_WITH" in content:
        raise ValueError(f"{path.name}: template placeholder")
    value = parse_finite_json(content, source=path.name)
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{path.name}: expected a populated JSON object")
    return value


def _write_paths(
    source: Path,
    destination: Path,
    seeds: list[int],
    *,
    np: ModuleType,
    burn_in: int,
    horizon: int,
    tick: float,
) -> None:
    spot = np.empty((len(seeds), horizon + 1), dtype=np.float64)
    vol = np.empty_like(spot)
    with source.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != _COLUMNS:
            raise ValueError("unexpected market export columns")
        for row, seed in enumerate(seeds):
            for day in range(horizon + 1):
                record = next(reader, None)
                step = burn_in + day
                if record is None or len(record) != 4 or record[:2] != [str(seed), str(step)]:
                    raise ValueError(f"market export expected seed {seed}, close {step}")
                ticks, sigma = int(record[2]), float(record[3])
                if not 0 < ticks < 2**64 or not math.isfinite(sigma) or sigma < 0:
                    raise ValueError(f"invalid close or sigma for seed {seed}, close {step}")
                spot[row, day] = ticks * tick
                vol[row, day] = sigma
        if next(reader, None) is not None:
            raise ValueError("market export contains extra observations")
    np.savez(
        destination,
        spot=spot,
        vol_observed=vol,
        episode_seed=np.asarray(seeds, dtype=np.uint64),
        strike=spot[:, 0],
    )


def generate_payload(
    destination: Path,
    *,
    executable: Path,
    config: Path,
    calibration: Path,
    data_card: Path,
    train_seeds: Path,
    validation_seeds: Path,
    fixture: bool = False,
) -> None:
    """Write all seven exogenous pretraining payload files into a new directory."""
    if destination.exists() or destination.is_symlink():
        raise ValueError(f"payload directory already exists: {destination}")
    try:
        import numpy as np
    except ImportError as error:
        raise ValueError("replay generation requires NumPy from the uv release group") from error
    files = {
        "simulation-config.json": config,
        "calibration.json": calibration,
        "DATA_CARD.md": data_card,
        "train-seeds.json": train_seeds,
        "validation-seeds.json": validation_seeds,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        work = Path(temp)
        payload = work / "payload"
        payload.mkdir()
        for name, source in files.items():
            shutil.copyfile(source, payload / name)
        scenario = payload / "simulation-config.json"
        settings = _read_object(scenario)
        verify_replay_calibration(
            _read_object(payload / "calibration.json"), sha256_file(scenario), fixture=fixture
        )
        if (
            settings.get("observed_volatility_model", _OBSERVED_VOLATILITY_MODEL)
            != _OBSERVED_VOLATILITY_MODEL
        ):
            raise ValueError(
                "simulation-config.json has an unsupported observed_volatility_model, "
                f"expected {_OBSERVED_VOLATILITY_MODEL}"
            )
        card = payload / "DATA_CARD.md"
        card_text = card.read_text(encoding="utf-8").rstrip()
        if not card_text or "REPLACE_WITH" in card_text:
            raise ValueError("DATA_CARD.md must describe the supplied market and calibration")
        splits = {}
        for name, (lower, upper) in REPLAY_SEED_RANGES.items():
            seeds = read_seeds(payload / f"{name}-seeds.json")
            if min(seeds) < lower or max(seeds) > upper:
                raise ValueError(f"{name}: seeds must be within [{lower}, {upper}]")
            splits[name] = seeds

        binary = work / "export_replay_paths"
        shutil.copyfile(executable, binary)
        binary.chmod(0o500)
        binary_hash = sha256_file(binary)
        model = subprocess.run(
            [str(binary.resolve()), "--observed-volatility-model"],
            capture_output=True,
            text=True,
            check=False,
        )
        if model.returncode or model.stdout.strip() != _OBSERVED_VOLATILITY_MODEL:
            raise ValueError(
                f"Rust exporter must report observed_volatility_model {_OBSERVED_VOLATILITY_MODEL}"
            )
        for name, seeds in splits.items():
            observations = work / f"{name}.csv"
            with observations.open("wb") as stream:
                result = subprocess.run(
                    [
                        str(binary.resolve()),
                        str(scenario),
                        str(payload / f"{name}-seeds.json"),
                    ],
                    stdout=stream,
                    stderr=subprocess.PIPE,
                    check=False,
                )
            if result.returncode:
                stderr = result.stderr.decode(errors="replace").strip()
                raise ValueError(f"{name}: market export failed: {stderr}")
            instrument = settings["instrument"]
            _write_paths(
                observations,
                payload / f"{name}-paths.npz",
                seeds,
                np=np,
                burn_in=settings["burn_in_days"],
                horizon=settings["call"]["maturity_days"],
                tick=instrument["tick_value_per_share"] / 10 ** instrument["cash_decimal_places"],
            )
        card.write_text(
            card_text + "\n\n"
            "## Replay generation\n\n"
            "Each ordered seed runs the reference market with Black–Scholes hedgers. "
            "The path starts at the burn-in close and continues for one call maturity. "
            "The strike is ATM at that first close. Observed annualized volatility "
            "comes from the simulator state at each close. The training policy takes "
            "these price paths as given.\n\n"
            f"Observed volatility model `{_OBSERVED_VOLATILITY_MODEL}`.\n\n"
            f"Rust exporter SHA256 `{binary_hash}`.\n",
            encoding="utf-8",
        )
        payload.rename(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--fixture", action="store_true", help="generate an explicitly uncalibrated fixture"
    )
    for name in (
        "executable",
        "config",
        "calibration",
        "data-card",
        "train-seeds",
        "validation-seeds",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    try:
        generate_payload(**vars(parser.parse_args()))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.exit(1, f"Replay payload failed: {exc}\n")


if __name__ == "__main__":
    main()
