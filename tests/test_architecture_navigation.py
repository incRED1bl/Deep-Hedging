# AI-assisted (OpenAI Codex). Checks simulator entry points against the repository tree.
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LINK_DESTINATION = re.compile(r"\[[^\]\n]+\]\(([^)\n]+)\)")


def test_documentation_index_reaches_current_simulator_entry_points():
    index = ROOT / "docs/README.md"
    blueprint_link = "architecture/blueprint.md#current-simulator-entry-points"
    assert blueprint_link in LINK_DESTINATION.findall(index.read_text(encoding="utf-8"))

    blueprint = index.parent / blueprint_link.split("#")[0]
    current_section = re.search(
        r"^## Current simulator entry points\n(.*?)(?=^## |\Z)",
        blueprint.read_text(encoding="utf-8"),
        re.MULTILINE | re.DOTALL,
    )
    assert current_section is not None, f"Missing heading for {blueprint_link}"

    linked_files = {
        (blueprint.parent / link.split("#")[0]).resolve()
        for link in LINK_DESTINATION.findall(current_section[1])
    }
    missing_files = [path for path in sorted(linked_files) if not path.is_file()]
    assert not missing_files, f"Broken simulator navigation links: {missing_files}"

    crate = ROOT / "crates/market-sim"
    expected_entry_points = {
        crate / "src/lib.rs",
        crate / "examples/run_scenario.rs",
        crate / "src/application/simulation.rs",
        crate / "tests/contracts.rs",
        crate / "tests/simulation.rs",
        blueprint.parent / "strategy-integration.md",
    }
    assert expected_entry_points <= linked_files
