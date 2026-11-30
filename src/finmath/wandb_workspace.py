"""Build or explicitly publish the native W&B comparison view for training under §7.2.

AI assistance: OpenAI ChatGPT. Workspace API from https://github.com/wandb/wandb-workspaces.
Native view serialization checked locally with SDK 0.4.13.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import wandb
from wandb_workspaces import expr
from wandb_workspaces import workspaces as ws
from wandb_workspaces.reports import v2 as wr

from finmath.training.tracking import TRAINING_PROTOCOL

VIEW_NAME = "Сравнение MLP · Deep Hedging"
FEE_BPS = (0, 5, 10, 20, 40)
RISK_AXIS = "Энтропийный риск (доля S₀ × Q)"
# Candidate order, color and dash are fixed by architecture and learning rate.
CANDIDATES = (
    (32, 0.001, "#2563EB", "solid"),
    (32, 0.0003, "#B85100", "dashed"),
    (64, 0.001, "#007969", "dotted"),
    (64, 0.0003, "#9B408A", "dotdash"),
)


def read_results(
    directories: Sequence[Path],
) -> tuple[dict[tuple[int, float], str], tuple[float, float]]:
    """Match the W&B run ids recorded in the training exports to candidate slots."""
    if not 1 <= len(directories) <= len(CANDIDATES):
        raise ValueError("Provide one to four tracked result directories.")
    runs = {}
    cohort = None
    risks = []
    for directory in directories:
        summary = json.loads((directory / "training-summary.json").read_text(encoding="utf-8"))
        config = summary["config"]
        candidate = (config["width"], config["learning_rate"])
        current = (summary["dataset_manifest_sha256"], summary["seed"], summary["source_commit"])
        if any(value is None or value == "" for value in current):
            raise ValueError(f"{directory}: missing manifest, seed or source commit.")
        if cohort is not None and current != cohort:
            raise ValueError("The results must share the input manifest, seed and source commit.")
        cohort = current
        if candidate in runs:
            raise ValueError(f"{directory}: duplicate MLP {candidate[0]} / LR {candidate[1]}.")
        run_path = Path(summary.get("wandb_run") or "")
        run_file = directory / run_path
        match = re.fullmatch(r"run-([A-Za-z0-9_-]+)\.wandb", run_file.name)
        if (
            run_path.is_absolute()
            or ".." in run_path.parts
            or not match
            or not run_file.is_file()
            or not run_file.resolve().is_relative_to(directory.resolve())
            or not run_file.stat().st_size
        ):
            raise ValueError(f"{directory}: expected a non-empty relative W&B run file.")
        runs[candidate] = match[1]
        history = [
            epoch["validation_risk_by_fee_bps"][str(fee)]
            for epoch in summary["metrics"]
            for fee in FEE_BPS
        ]
        if not history or not all(math.isfinite(risk) for risk in history):
            raise ValueError(f"{directory}: expected finite validation risks by fee.")
        risks.extend(history)
    low, high = min(risks), max(risks)
    padding = max((high - low) * 0.08, max(abs(low), abs(high)) * 0.02, 1e-12)
    return runs, (low - padding, high + padding)


def build_workspace(
    entity: str,
    project: str,
    candidates: Mapping[tuple[int, float], str],
    fee_range: tuple[float, float],
) -> ws.Workspace:
    """Bind the known candidates in a fixed order regardless of supplied results order."""
    runs = [
        (candidates[width, lr], (width, lr, color, mark))
        for width, lr, color, mark in CANDIDATES
        if (width, lr) in candidates
    ]
    if not runs or len(runs) != len(candidates):
        raise ValueError("Expected MLP width 32 or 64 and learning rate 0.001 or 0.0003.")
    run_ids = [run_id for run_id, _ in runs]
    if len(set(run_ids)) != len(run_ids):
        raise ValueError("Each result must have a distinct W&B run ID.")

    def panel(
        title: str, metric: str, range_y: tuple[float | None, float | None] = (None, None)
    ) -> wr.LinePlot:
        return wr.LinePlot(
            title=title,
            x="epoch",
            y=[metric],
            title_x="Эпоха",
            title_y=RISK_AXIS,
            range_y=range_y,
            log_x=False,
            log_y=False,
            ignore_outliers=False,
            smoothing_type="none",
            smoothing_factor=0,
            legend_position="south",
            font_size="medium",
            max_runs_to_show=len(runs),
            point_visualization_method="bucketing-gorilla",
            line_titles={
                f"{run_id}:{metric}": f"MLP {width}×{width} · LR {lr:g}"
                for run_id, (width, lr, _, _) in runs
            },
            line_marks={f"{run_id}:{metric}": mark for run_id, (_, _, _, mark) in runs},
        )

    return ws.Workspace(
        entity=entity,
        project=project,
        name=VIEW_NAME,
        auto_generate_panels=False,
        settings=ws.WorkspaceSettings(x_axis="epoch", max_runs=len(runs)),
        runset_settings=ws.RunsetSettings(
            filters=f"ID in {json.dumps(run_ids)}",
            order=[
                expr.Ordering(expr.Config("width"), ascending=True),
                expr.Ordering(expr.Config("learning_rate"), ascending=False),
            ],
            run_settings={run_id: ws.RunSettings(color=color) for run_id, (_, _, color, _) in runs},
            pinned_columns=[
                "run:displayName",
                "run:state",
                "config:release_version",
                "config:seed",
                "config:epochs",
                "summary:checkpoint/epoch",
            ],
        ),
        sections=[
            ws.Section(
                name="Среднее по пяти комиссиям",
                is_open=True,
                layout_settings=ws.SectionLayoutSettings(columns=2, rows=1),
                panels=[
                    panel("Валидация · средний риск", "validation/mean_risk"),
                    panel("Обучение · средний риск", "train/loss"),
                ],
            ),
            ws.Section(
                name="Валидация по комиссиям",
                is_open=True,
                layout_settings=ws.SectionLayoutSettings(columns=2, rows=3),
                panels=[
                    panel(f"Комиссия {fee} б.п.", f"validation/risk_{fee}bps", fee_range)
                    for fee in FEE_BPS
                ],
            ),
        ],
    )


def _check_comparable_runs(
    entity: str, project: str, candidates: Mapping[tuple[int, float], str]
) -> None:
    api = wandb.Api()
    cohort = []
    metadata_keys = (
        "dataset_manifest_sha256",
        "seed",
        "source_commit",
        "optimizer",
    )
    for (width, lr), run_id in candidates.items():
        run = api.run(f"{entity}/{project}/{run_id}")
        cfg = run.config
        if (cfg.get("protocol"), cfg.get("width"), cfg.get("learning_rate")) != (
            TRAINING_PROTOCOL,
            width,
            lr,
        ):
            raise ValueError(
                f"Run {run_id} does not match {TRAINING_PROTOCOL}, width {width} and LR {lr:g}."
            )
        metadata = tuple(cfg.get(key) for key in metadata_keys)
        if any(value is None or value == "" for value in metadata) or cfg.get("fee_bps") != list(
            FEE_BPS
        ):
            raise ValueError(f"Run {run_id} is missing cohort metadata or differs in fee grid.")
        cohort.append(metadata)
    if any(config != cohort[0] for config in cohort[1:]):
        raise ValueError(
            "The runs must share the input manifest, seed, source commit and optimizer."
        )


def apply_workspace(
    workspace: ws.Workspace,
    candidates: Mapping[tuple[int, float], str],
    *,
    view_url: str | None = None,
) -> ws.Workspace:
    """Create a curated view or update only the deliberately identified saved view."""
    existing = None
    if view_url is not None:
        parsed = urlsplit(view_url)
        names = parse_qs(parsed.query).get("nw", [])
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.path.removesuffix("/workspace") != f"/{workspace.entity}/{workspace.project}"
            or len(names) != 1
            or not re.fullmatch(r"[A-Za-z0-9]{11}", names[0])
        ):
            raise ValueError("Use this project's saved W&B Workspace URL with its nw parameter.")
        existing = ws.Workspace.from_url(
            parsed._replace(path=parsed.path.removesuffix("/workspace")).geturl()
        )
        if existing.name != VIEW_NAME or existing.auto_generate_panels is not False:
            raise ValueError(f"Only the dedicated saved view {VIEW_NAME!r} can be updated.")
    _check_comparable_runs(workspace.entity, workspace.project, candidates)
    if existing is None:
        return workspace.save()
    existing.sections = workspace.sections
    existing.settings = workspace.settings
    existing.runset_settings = workspace.runset_settings
    return existing.save()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entity", required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument(
        "--results",
        required=True,
        nargs="+",
        type=Path,
        metavar="DIR",
        help="One to four tracked result directories containing training-summary.json.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Print native SDK JSON (default).")
    mode.add_argument("--apply", action="store_true", help="Save the view to W&B.")
    parser.add_argument(
        "--view-url", help="Update this dedicated saved view instead of creating it."
    )
    args = parser.parse_args(argv)
    if args.view_url and not args.apply:
        parser.error("--view-url requires --apply")
    try:
        candidates, fee_range = read_results(args.results)
        workspace = build_workspace(args.entity, args.project, candidates, fee_range)
        if args.apply:
            print(apply_workspace(workspace, candidates, view_url=args.view_url).url)
        else:
            # The SDK save path serializes this same W&B view model.
            print(workspace._to_model().model_dump_json(by_alias=True, exclude_none=True, indent=2))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
