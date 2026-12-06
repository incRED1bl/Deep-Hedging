"""Authenticate the registered inference settings and final market seed manifest."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from finmath.data_release import parse_finite_json, parse_seeds

# The package carries the repository protocol. Analysis callers supply only the private manifest.
REGISTERED_PROTOCOL = Path(__file__).resolve().parents[1] / "protocol-v1.json"
# Ratified Protocol v1.0 (Issue #1 / Issue #9); pinned to the exact approved bytes.
APPROVED_PROTOCOL_SHA256 = "75dcf6811b8844885f39701796fefd953ba8fabd21fed16885214391a8d7282e"


@dataclass(frozen=True)
class FinalProtocol:
    seeds: tuple[int, ...]
    protocol_sha256: str
    seed_manifest_sha256: str
    alpha: float
    ci_level: float
    bootstrap_resamples: int
    bootstrap_seed: int


def load_final_protocol(seed_manifest: Path) -> FinalProtocol:
    protocol_bytes = REGISTERED_PROTOCOL.read_bytes()
    protocol = parse_finite_json(protocol_bytes, source="inference protocol")
    if protocol["status"] != "approved" or protocol["team_review_completed"] is not True:
        raise ValueError("final analysis requires team approval of the registered protocol")
    protocol_sha256 = sha256(protocol_bytes).hexdigest()
    if protocol_sha256 != APPROVED_PROTOCOL_SHA256:
        raise ValueError("registered revision does not match the approved protocol SHA256")
    bootstrap = protocol["bootstrap"]
    manifest = protocol["final_test_seed_manifest"]
    if (
        protocol["schema_version"] != 1
        or protocol["multiple_testing"] != "holm-3-hypotheses"
        or protocol["ci_coverage"] != "marginal"
        or bootstrap["unit"] != "whole-market-seed-block"
        or manifest["seed_encoding"] != "uint64-decimal-string"
        or manifest["count"] != 50
    ):
        raise ValueError("unsupported final inference protocol")
    if manifest.get("used_for_runs") is not True:
        raise ValueError(
            "final analysis requires issue #17 freeze release "
            "(final_test_seed_manifest.used_for_runs must be true)"
        )

    manifest_bytes = seed_manifest.read_bytes()
    manifest_sha256 = sha256(manifest_bytes).hexdigest()
    if manifest_sha256 != manifest["sha256"]:
        raise ValueError("seed manifest SHA256 differs from the registered protocol")
    values = parse_finite_json(manifest_bytes, source="seed manifest")
    # Seed files may use a bare array or a manifest object with a seeds array.
    if isinstance(values, dict):
        values = values.get("seeds")
    seeds = parse_seeds(values, source="seed manifest")
    if len(seeds) != manifest["count"]:
        raise ValueError("final seed manifest must contain exactly 50 seeds")

    return FinalProtocol(
        seeds=tuple(seeds),
        protocol_sha256=protocol_sha256,
        seed_manifest_sha256=manifest_sha256,
        alpha=protocol["alpha"],
        ci_level=protocol["ci_level"],
        bootstrap_resamples=bootstrap["resamples"],
        bootstrap_seed=bootstrap["seed"],
    )
