"""Verify that a failed scenario keeps its evidence and its planned path can be retried."""

# AI assistance: OpenAI Codex. The overflow fixture reaches the first funding operation.
import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory


def snapshot(directory: Path) -> dict[str, bytes]:
    return {entry.name: entry.read_bytes() for entry in directory.iterdir()}


def check_retry(simulator: Path, work: Path) -> None:
    fixtures = Path(__file__).resolve().parents[1] / "crates/market-sim/tests/fixtures"
    scenario = json.loads((fixtures / "integrated-scenario.json").read_text())
    scenario.update(burn_in_days=0, observed_days=2, annual_funding_rate=9e9)
    scenario["instrument"]["cash_decimal_places"] = 9
    config = work / "scenario.json"
    config.write_text(json.dumps(scenario))
    planned = work / "journal"

    def run(destination: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [simulator, config, "neural", destination, fixtures / "prototype-model.json"],
            capture_output=True,
            text=True,
        )

    failed = run(planned)
    assert failed.returncode != 0 and "Overflow" in failed.stderr, failed
    was_published = planned.exists()

    scenario["annual_funding_rate"] = 0.0
    config.write_text(json.dumps(scenario))
    retry = run(planned)
    assert retry.returncode == 0, retry.stderr
    assert not was_published, "a partial journal occupied the planned path"
    fresh = work / "fresh"
    assert run(fresh).returncode == 0
    complete = snapshot(fresh)
    assert sorted(complete) == [f"{step:010}.json" for step in range(3)]
    assert json.loads(complete["0000000002.json"])["terminal"] is not None
    assert snapshot(planned) == complete
    assert run(planned).returncode != 0
    assert snapshot(planned) == complete

    race = work / "race"
    with ThreadPoolExecutor(max_workers=2) as workers:
        racers = list(workers.map(run, [race, race]))
    assert sum(racer.returncode == 0 for racer in racers) == 1, racers
    assert snapshot(race) == complete

    label = "Journal attempt retained at "
    [recovery] = [
        Path(line.removeprefix(label))
        for line in failed.stderr.splitlines()
        if line.startswith(label)
    ]
    assert recovery != planned
    records = snapshot(recovery)
    assert list(records) == ["0000000000.json"]
    assert json.loads(records["0000000000.json"])["metadata"]["annual_funding_rate"] == 9e9


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("simulator", type=Path)
    with TemporaryDirectory() as directory:
        check_retry(parser.parse_args().simulator.resolve(strict=True), Path(directory))
