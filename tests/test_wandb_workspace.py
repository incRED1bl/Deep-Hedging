import json
from types import SimpleNamespace

import pytest

pytest.importorskip("wandb_workspaces")

from finmath import wandb_workspace as target  # noqa: E402

RUNS = ("model32a", "model32b", "model64a", "model64b")
ARGS = ["--entity", "team", "--project", "mlp", "--results"]
RISK_RANGE = (-0.15, 0.15)
CANDIDATES = dict(zip(((32, 0.001), (32, 0.0003), (64, 0.001), (64, 0.0003)), RUNS, strict=True))
URL = "https://wandb.ai/team/mlp?nw=abcdefghijk"


@pytest.fixture
def results(tmp_path):
    dirs = []
    for index, ((width, lr), run_id) in enumerate(CANDIDATES.items()):
        directory = tmp_path / run_id
        wandb_file = directory / "wandb" / f"run-{run_id}.wandb"
        wandb_file.parent.mkdir(parents=True)
        wandb_file.write_bytes(b"offline run")
        summary = {
            "config": {"width": width, "learning_rate": lr},
            "seed": 3,
            "source_commit": "a" * 40,
            "dataset_manifest_sha256": "b" * 64,
            "wandb_run": str(wandb_file.relative_to(directory)),
            "metrics": [
                {
                    "validation_risk_by_fee_bps": {
                        str(fee): (index + (fee - 20) / 5) * 0.01 for fee in target.FEE_BPS
                    },
                }
            ],
        }
        (directory / "training-summary.json").write_text(json.dumps(summary))
        dirs.append(directory)
    return dirs


def test_dry_run_serializes_native_charts_and_cohort(monkeypatch, capsys, results):
    def unexpected_api(*args, **kwargs):
        pytest.fail("dry-run must not ask for a W&B client")

    monkeypatch.setattr(target.wandb, "Api", unexpected_api)
    target.main([*ARGS, *map(str, reversed(results)), "--dry-run"])
    wire = json.loads(capsys.readouterr().out)
    assert wire["displayName"] == target.VIEW_NAME
    section = wire["spec"]["section"]
    assert section["settings"]["shouldAutoGeneratePanels"] is False
    runset = section["runSets"][0]
    assert runset["filters"]["filters"] == [
        {
            "key": {"section": "run", "name": "name"},
            "op": "IN",
            "value": list(RUNS),
            "disabled": False,
        }
    ]
    assert section["customRunColors"] == dict(
        zip(RUNS, ("#2563EB", "#B85100", "#007969", "#9B408A"), strict=True)
    )
    assert runset["runFeed"]["columnVisible"]["summary:checkpoint/epoch"]

    sections = section["panelBankConfig"]["sections"]
    assert [len(group["panels"]) for group in sections] == [2, 5]
    metrics = [
        "validation/mean_risk",
        "train/loss",
        "validation/risk_0bps",
        "validation/risk_5bps",
        "validation/risk_10bps",
        "validation/risk_20bps",
        "validation/risk_40bps",
    ]
    panels = [panel for group in sections for panel in group["panels"]]
    for panel, metric in zip(panels, metrics, strict=True):
        assert panel["viewType"] == "Run History Line Plot"
        config = panel["config"]
        assert config["metrics"] == [metric]
        assert config["xAxis"] == "epoch"
        assert config["xAxisTitle"] == "Эпоха"
        assert config["yAxisTitle"] == target.RISK_AXIS
        assert config["yLogScale"] is False
        assert config["ignoreOutliers"] is False
        assert config["smoothingType"] == "none"
        if metric in metrics[:2]:
            assert "yAxisMin" not in config and "yAxisMax" not in config
        else:
            assert config["yAxisMin"] == pytest.approx(-0.0488)
            assert config["yAxisMax"] == pytest.approx(0.0788)
        assert config["legendPosition"] == "south"
        series = [f"{run_id}:{metric}" for run_id in RUNS]
        assert [config["overrideSeriesTitles"][key] for key in series] == [
            "MLP 32×32 · LR 0.001",
            "MLP 32×32 · LR 0.0003",
            "MLP 64×64 · LR 0.001",
            "MLP 64×64 · LR 0.0003",
        ]
        assert [config["overrideMarks"][key] for key in series] == [
            "solid",
            "dashed",
            "dotted",
            "dotdash",
        ]


def test_apply_refuses_a_different_saved_view(monkeypatch):
    existing = target.build_workspace("team", "mlp", CANDIDATES, RISK_RANGE)
    existing.name = "Unrelated view"
    monkeypatch.setattr(target.ws.Workspace, "from_url", lambda _: existing)

    def unexpected_save(*args, **kwargs):
        pytest.fail("unrelated view must not be saved")

    monkeypatch.setattr(target.ws.Workspace, "save", unexpected_save)
    with pytest.raises(ValueError, match="dedicated saved view"):
        target.apply_workspace(
            target.build_workspace("team", "mlp", CANDIDATES, RISK_RANGE),
            CANDIDATES,
            view_url=URL,
        )


def test_reordered_subset_preserves_colors_and_run_bindings(results):
    ordered, bounds = target.read_results([results[0], results[3]])
    reversed_runs, reverse_bounds = target.read_results([results[3], results[0]])
    assert bounds == reverse_bounds
    assert bounds[0] < -0.04 < 0.07 < bounds[1]
    for candidates in (ordered, reversed_runs):
        workspace = target.build_workspace("team", "mlp", candidates, bounds)
        section = workspace._to_model().model_dump(by_alias=True)["spec"]["section"]
        assert section["customRunColors"] == {RUNS[0]: "#2563EB", RUNS[3]: "#9B408A"}
        config = section["panelBankConfig"]["sections"][1]["panels"][0]["config"]
        assert config["limit"] == 2
        assert config["overrideMarks"] == {
            f"{RUNS[0]}:validation/risk_0bps": "solid",
            f"{RUNS[3]}:validation/risk_0bps": "dotdash",
        }


def test_rejects_duplicate_candidate(results):
    with pytest.raises(ValueError, match="duplicate MLP 32 / LR 0.001"):
        target.read_results([results[0], results[0]])


def test_apply_accepts_comparable_runs_with_different_epoch_counts(monkeypatch):
    configs = {
        RUNS[0]: {"width": 32, "learning_rate": 0.001, "epochs": 5},
        RUNS[3]: {"width": 64, "learning_rate": 0.0003, "epochs": 10},
    }
    common = {
        "protocol": "1.0-draft §7.2",
        "dataset_manifest_sha256": "a" * 64,
        "source_commit": "b" * 40,
        "seed": 3,
        "optimizer": "Adam",
        "fee_bps": list(target.FEE_BPS),
    }

    def run(path):
        return SimpleNamespace(config=common | configs[path.rsplit("/", 1)[1]])

    monkeypatch.setattr(target.wandb, "Api", lambda: SimpleNamespace(run=run))
    monkeypatch.setattr(target.ws.Workspace, "save", lambda self: self)
    candidates = {(32, 0.001): RUNS[0], (64, 0.0003): RUNS[3]}
    workspace = target.build_workspace("team", "mlp", candidates, RISK_RANGE)
    assert target.apply_workspace(workspace, candidates) is workspace
