"""Reproducible CLI for confirmatory and descriptive statistical analysis.

Implements the CLI runner for research protocol #1 (docs/metrics-and-statistics.md)
and issue #13:
- Loads run-level metric rows from `.sqlite`/`.db`, `.jsonl`/`.ndjson`, or `.json`.
- Optionally loads pinned uint64 decimal seeds via `finmath.data_release.parse_seeds`.
- Runs `analyze_protocol_matrix` with explicit `fixture` or `final` mode.
- Writes non-clobbering, atomic canonical JSON (`allow_nan=False`, `sort_keys=True`)
  and/or Markdown reports.
"""

# Protocol #1 and docs/metrics-and-statistics.md.

from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
import os
import sqlite3
import sys
import unicodedata
from collections.abc import Mapping, Sequence
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from finmath.data_release import parse_finite_json
from finmath.metrics import RunMetricsRow
from finmath.statistics._seed_manifest import parse_manifest_seeds
from finmath.statistics.analysis import (
    DEFAULT_ALPHA,
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
    DEFAULT_C0_BPS,
    DEFAULT_CI_LEVEL,
    ConfidenceInterval,
    DescriptiveContrastRow,
    ProtocolAnalysisResult,
    analyze_protocol_matrix,
)

_SQLITE_SUFFIXES = frozenset({".sqlite", ".db"})
_JSONL_SUFFIXES = frozenset({".jsonl", ".ndjson"})
_JSON_SUFFIXES = frozenset({".json"})

REGISTERED_PROTOCOL_PATH = Path(__file__).resolve().parents[3] / "research" / "protocol-v1.json"
# Protocol v1.0 after the #17 freeze, including the final manifest release for #18.
APPROVED_PROTOCOL_SHA256 = "dad44f0ed04a05fe91529c1c71c3f22f30a3db8fd182d18e10ac2d18f1008516"
_FINAL_SEED_COUNT = 50


def load_metric_rows(path: Path) -> list[dict[str, Any]]:
    """Load run-level metric dictionaries from SQLite, JSONL/NDJSON, or JSON."""
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"input file does not exist or is not a regular file: {path}")

    suffix = path.suffix.lower()
    if suffix in _SQLITE_SUFFIXES:
        return _load_sqlite_rows(path)
    if suffix in _JSONL_SUFFIXES:
        return _load_jsonl_rows(path)
    if suffix in _JSON_SUFFIXES:
        return _load_json_rows(path)
    raise ValueError(
        f"unsupported input format {path.suffix!r} for {path}; "
        "expected .sqlite, .db, .jsonl, .ndjson, or .json"
    )


def _load_sqlite_rows(path: Path) -> list[dict[str, Any]]:
    uri = path.resolve().as_uri() + "?mode=ro"
    try:
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            cursor = conn.execute(
                "SELECT metrics_json FROM runs WHERE status='done' ORDER BY ordinal"
            )
            raw_rows = cursor.fetchall()
    except sqlite3.Error as error:
        raise ValueError(f"{path}: failed to read runs table: {error}") from error

    if not raw_rows:
        raise ValueError(f"{path}: no completed runs (status='done') found in SQLite database")

    rows: list[dict[str, Any]] = []
    for idx, (metrics_json,) in enumerate(raw_rows):
        if not isinstance(metrics_json, str) or not metrics_json.strip():
            raise ValueError(f"{path}: completed run #{idx} has empty or non-text metrics_json")
        parsed = parse_finite_json(metrics_json, source=f"{path}:runs[{idx}]")
        if not isinstance(parsed, dict):
            raise ValueError(f"{path}: completed run #{idx} metrics_json must be a JSON object")
        rows.append(parsed)
    return rows


def _load_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    rows: list[dict[str, Any]] = []
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parsed = parse_finite_json(line, source=f"{path}:{lineno}")
        if not isinstance(parsed, dict):
            raise ValueError(f"{path}:{lineno}: expected a JSON object per line")
        rows.append(parsed)
    if not rows:
        raise ValueError(f"{path}: JSONL file contains no metric rows")
    return rows


def _load_json_rows(path: Path) -> list[dict[str, Any]]:
    payload = parse_finite_json(path.read_text(encoding="utf-8"), source=str(path))
    if isinstance(payload, dict):
        if "rows" not in payload:
            raise ValueError(f"{path}: JSON object input must contain a 'rows' array")
        raw_rows = payload["rows"]
    else:
        raw_rows = payload

    if not isinstance(raw_rows, list) or not raw_rows:
        raise ValueError(f"{path}: expected a nonempty JSON array of metric objects")

    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_rows):
        if not isinstance(item, dict):
            raise ValueError(f"{path}: row #{idx} must be a JSON object")
        rows.append(item)
    return rows


def load_expected_seeds(path: Path) -> list[int]:
    """Load pinned expected seeds from a JSON array or {'seeds': [...]} object."""
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected-seeds file does not exist or is not a regular file: {path}")

    payload = parse_finite_json(path.read_text(encoding="utf-8"), source=str(path))
    return parse_manifest_seeds(payload, source=path.name)


def _load_final_protocol_module() -> Any | None:
    try:
        return importlib.import_module("finmath.statistics.final_protocol")
    except ImportError:
        return None


def _resolve_registered_protocol_path() -> Path:
    if REGISTERED_PROTOCOL_PATH.is_file():
        return REGISTERED_PROTOCOL_PATH
    raise ValueError(
        "--mode final requires a repository checkout containing "
        f"research/protocol-v1.json (not found: {REGISTERED_PROTOCOL_PATH})"
    )


def _is_exact_int(value: object, expected: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value == expected


def _verify_and_load_final_manifest(
    manifest_path: Path,
) -> tuple[list[int], dict[str, Any], str, str]:
    """Verify the registered protocol and SHA256-pinned 50-seed manifest for final analysis."""
    protocol_path = _resolve_registered_protocol_path()
    protocol_bytes = protocol_path.read_bytes()
    protocol_sha256 = hashlib.sha256(protocol_bytes).hexdigest()
    protocol = parse_finite_json(protocol_bytes.decode("utf-8"), source=str(protocol_path))
    if not isinstance(protocol, dict):
        raise ValueError(f"{protocol_path}: registered protocol must be a JSON object")

    if protocol.get("status") != "approved" or protocol.get("team_review_completed") is not True:
        raise ValueError("final analysis requires team approval of the registered protocol")
    if protocol_sha256 != APPROVED_PROTOCOL_SHA256:
        raise ValueError("registered revision does not match the approved protocol SHA256")

    bootstrap = protocol.get("bootstrap")
    manifest_spec = protocol.get("final_test_seed_manifest")
    if (
        not _is_exact_int(protocol.get("schema_version"), 1)
        or protocol.get("multiple_testing") != "holm-3-hypotheses"
        or protocol.get("ci_coverage") != "marginal"
        or not isinstance(bootstrap, dict)
        or bootstrap.get("unit") != "whole-market-seed-block"
        or not _is_exact_int(bootstrap.get("resamples"), DEFAULT_BOOTSTRAP_RESAMPLES)
        or not _is_exact_int(bootstrap.get("seed"), DEFAULT_BOOTSTRAP_SEED)
        or not isinstance(manifest_spec, dict)
        or manifest_spec.get("seed_encoding") != "uint64-decimal-string"
        or not _is_exact_int(manifest_spec.get("count"), _FINAL_SEED_COUNT)
    ):
        raise ValueError(f"{protocol_path}: registered protocol violates final-mode contract")

    expected_sha256 = manifest_spec.get("sha256")
    if not isinstance(expected_sha256, str) or not expected_sha256.strip():
        raise ValueError(f"{protocol_path}: registered protocol is missing manifest sha256")

    for key in ("alpha", "ci_level"):
        val = protocol.get(key)
        if isinstance(val, bool) or not isinstance(val, int | float):
            raise ValueError(f"{protocol_path}: registered protocol field {key!r} must be numeric")

    if manifest_spec.get("used_for_runs") is not True:
        raise ValueError(
            "final analysis requires issue #17 freeze release "
            "(final_test_seed_manifest.used_for_runs must be true)"
        )

    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError(
            f"expected-seeds file does not exist or is not a regular file: {manifest_path}"
        )

    manifest_bytes = manifest_path.read_bytes()
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    if manifest_sha256 != expected_sha256:
        raise ValueError("seed manifest SHA256 differs from the registered protocol")

    payload = parse_finite_json(manifest_bytes.decode("utf-8"), source=str(manifest_path))
    seeds = parse_manifest_seeds(payload, source=manifest_path.name)
    if len(seeds) != _FINAL_SEED_COUNT:
        raise ValueError(
            f"{manifest_path}: final seed manifest must contain exactly {_FINAL_SEED_COUNT} seeds"
        )
    return seeds, protocol, protocol_sha256, manifest_sha256


def run_analysis(
    rows: Sequence[RunMetricsRow | Mapping[str, Any]],
    *,
    mode: str = "fixture",
    expected_seeds: Sequence[int] | None = None,
    seed_manifest: str | Path | None = None,
    alpha: float = DEFAULT_ALPHA,
    ci_level: float = DEFAULT_CI_LEVEL,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    c0_bps: int = DEFAULT_C0_BPS,
) -> ProtocolAnalysisResult:
    """Run protocol #1 confirmatory and descriptive analysis with explicit parameters."""
    kwargs: dict[str, Any] = {
        "mode": mode,
        "alpha": alpha,
        "ci_level": ci_level,
        "bootstrap_resamples": bootstrap_resamples,
        "bootstrap_seed": bootstrap_seed,
        "c0_bps": c0_bps,
    }
    if "seed_manifest" in inspect.signature(analyze_protocol_matrix).parameters and (
        mode == "final" or seed_manifest is not None
    ):
        kwargs["seed_manifest"] = seed_manifest
    else:
        kwargs["expected_seeds"] = expected_seeds
    return analyze_protocol_matrix(rows, **kwargs)


def _format_float(value: float | None, *, fmt: str = ".6g") -> str:
    if value is None:
        return "NA"
    return format(value, fmt)


def _format_ci(ci: ConfidenceInterval | None) -> str:
    if ci is None or ci.degenerate or ci.lower is None or ci.upper is None:
        return "NA"
    return f"[{ci.lower:.6g}, {ci.upper:.6g}]"


def _contrast_table(
    rows: Sequence[DescriptiveContrastRow], *, mark_degenerate: bool = False
) -> list[str]:
    lines = [
        "| Metric | Comparator | Cost (bps) | Pairs (complete/total) | "
        "Estimate | Rel. Change | Bootstrap CI |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        ci = row.bootstrap_ci
        interval = _format_ci(ci)
        if mark_degenerate and ci is not None and ci.degenerate:
            interval = f"{_format_float(ci.lower)} (degenerate)"
        lines.append(
            f"| {row.metric} | {row.comparator} | {row.cost_bps} | "
            f"{row.n_complete_pairs}/{row.n_seeds} | {_format_float(row.estimate)} | "
            f"{_format_float(row.relative_change)} | {interval} |"
        )
    return lines


def _render_markdown(result: ProtocolAnalysisResult) -> str:
    to_markdown = getattr(result, "to_markdown", None)
    if callable(to_markdown):
        return str(to_markdown())

    lines = [
        "# Protocol #1 Statistical Analysis Report",
        "",
        f"- **Analysis mode**: `{result.analysis_mode}`",
        f"- **Seeds (`n_seeds`)**: `{result.n_seeds}`",
        f"- **Alpha / CI level**: `{result.alpha}` / `{result.ci_level}`",
        f"- **Multiple testing**: `{result.multiple_testing}`",
        f"- **Bootstrap**: `{result.bootstrap_unit}` "
        f"({result.bootstrap_resamples} resamples, seed `{result.bootstrap_seed}`)",
        "",
        "## Confirmatory Hypotheses (H1-H3)",
        "",
        "| Hypothesis | Endpoint | Estimate | SE | Statistic | p_raw | p_adjusted | "
        "Rejected | t-CI | Bootstrap CI |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for h in result.hypotheses:
        rejected_str = "NA" if h.rejected is None else ("yes" if h.rejected else "no")
        lines.append(
            "| "
            + " | ".join(
                [
                    h.hypothesis_id,
                    h.endpoint,
                    _format_float(h.estimate),
                    _format_float(h.se),
                    _format_float(h.statistic),
                    _format_float(h.p_raw),
                    _format_float(h.p_adjusted),
                    rejected_str,
                    _format_ci(h.t_ci),
                    _format_ci(h.bootstrap_ci),
                ]
            )
            + " |"
        )

    if result.descriptive_contrasts:
        lines.extend(["", "## Descriptive Contrasts", ""])
        lines.extend(_contrast_table(result.descriptive_contrasts))
    if result.failure_contrasts:
        treatment = result.failure_contrasts[0].treatment
        lines.extend(
            [
                "",
                "## Failure Diagnostics",
                "",
                f"Each estimate averages paired differences (`{treatment}` minus comparator) "
                "over equally weighted market seeds.",
                "Tail loss is the mean normalized shortfall across the worst 5% of completed "
                "contracts in each run, rounding the count up.",
                f"The seed-block bootstrap gives marginal {100 * result.ci_level:.6g}% intervals. "
                "A degenerate point has no coverage guarantee.",
                "A missing pair makes the estimate and interval NA. "
                "Relative change is also NA when the comparator mean is zero.",
                "",
            ]
        )
        lines.extend(_contrast_table(result.failure_contrasts, mark_degenerate=True))

    lines.append("")
    return "\n".join(lines)


def _write_text_atomic(path: Path, content: str) -> str:
    """Write UTF-8 text atomically without overwriting an existing file; return sha256."""
    _validate_output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = content.encode("utf-8")
    digest = hashlib.sha256(data).hexdigest()

    tmp_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(data)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"refusing to overwrite existing output file: {path}")
        os.link(tmp_path, path)
        tmp_path.unlink()
        tmp_path = None
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return digest


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m finmath.statistics.cli",
        description="Run confirmatory and descriptive statistical analysis for protocol #1.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to run-level metrics (.json, .jsonl, .ndjson, .sqlite, or .db).",
    )
    parser.add_argument(
        "--mode",
        choices=("fixture", "final"),
        default="fixture",
        help="Analysis mode (default: fixture).",
    )
    parser.add_argument(
        "--expected-seeds",
        "--seed-manifest",
        dest="expected_seeds",
        type=Path,
        default=None,
        help=(
            "Path to pinned expected seeds / seed manifest JSON (.json); "
            "required when --mode final."
        ),
    )
    parser.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=None,
        help=(
            f"Number of seed-block bootstrap resamples (default: {DEFAULT_BOOTSTRAP_RESAMPLES}; "
            "overrides permitted only in --mode fixture)."
        ),
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=None,
        help=(
            f"PRNG seed for bootstrap resampling (default: {DEFAULT_BOOTSTRAP_SEED}; "
            "overrides permitted only in --mode fixture)."
        ),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional output path for canonical JSON report (must not exist).",
    )
    parser.add_argument(
        "--output-markdown",
        type=Path,
        default=None,
        help="Optional output path for Markdown report (must not exist).",
    )
    return parser


def _directory_aliases(path: Path, first: str, second: str) -> bool:
    while not path.exists():
        path = path.parent
    prefix = f".report-{first}-"
    with NamedTemporaryFile(prefix=prefix, dir=path) as probe:
        name = Path(probe.name)
        alias = f".report-{second}-" + name.name[len(prefix) :]
        return name.with_name(alias).exists()


def _case_insensitive_directory(path: Path) -> bool:
    return _directory_aliases(path, "a", "A")


def _check_output_parent_dir(parent: Path) -> None:
    if (parent.exists() or parent.is_symlink()) and not parent.is_dir():
        raise NotADirectoryError(f"output parent is not a directory: {parent}")


def _validate_output_path(out_path: Path) -> None:
    if out_path.exists() or out_path.is_symlink():
        raise FileExistsError(f"refusing to overwrite existing output file: {out_path}")
    if out_path.name in ("", ".."):
        raise ValueError(f"output path must name a file: {out_path}")
    for parent in out_path.parents:
        _check_output_parent_dir(parent)
    try:
        for parent in reversed(out_path.parents):
            if parent.name not in ("", ".."):
                _check_output_parent_dir(parent.parent.resolve() / parent.name)
        resolved_parent = out_path.parent.resolve()
    except RuntimeError as error:
        raise ValueError(f"cannot resolve output path: {error}") from error
    for parent in (resolved_parent, *resolved_parent.parents):
        _check_output_parent_dir(parent)
    resolved_target = resolved_parent / out_path.name
    if resolved_target.exists() or resolved_target.is_symlink():
        raise FileExistsError(f"refusing to overwrite existing output file: {out_path}")


def _check_output_paths(first: Path, second: Path) -> None:
    try:
        outputs = first.resolve(), second.resolve()
        # mkdir traverses the original paths, including directories erased by resolving "..".
        traversed = [
            parent.parent.resolve()
            for path in (first, second)
            for parent in path.parents
            if parent.name == ".."
        ]
    except RuntimeError as error:
        raise ValueError(f"cannot resolve output paths: {error}") from error
    _check_resolved_paths(*outputs)
    for directory in traversed:
        for output in outputs:
            # A report may live under this directory, but cannot be the directory or its parent.
            if len(output.parts) <= len(directory.parts):
                _check_resolved_paths(output, directory)


def _check_resolved_paths(first: Path, second: Path) -> None:
    first_parts, second_parts = first.parts, second.parts
    common = min(len(first_parts), len(second_parts))
    overlaps = first_parts[:common] == second_parts[:common]
    normalized_first = tuple(unicodedata.normalize("NFC", part).casefold() for part in first_parts)
    normalized_second = tuple(
        unicodedata.normalize("NFC", part).casefold() for part in second_parts
    )
    if not overlaps and normalized_first[:common] == normalized_second[:common]:
        if _directory_aliases(first.parent, "\u00e9", "e\u0301"):
            first_parts = tuple(unicodedata.normalize("NFC", part) for part in first_parts)
            second_parts = tuple(unicodedata.normalize("NFC", part) for part in second_parts)
        if _case_insensitive_directory(first.parent):
            first_parts = tuple(part.casefold() for part in first_parts)
            second_parts = tuple(part.casefold() for part in second_parts)
        overlaps = first_parts[:common] == second_parts[:common]
    if overlaps:
        raise ValueError("JSON and Markdown outputs must use distinct paths without nesting")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point returning 0 on success and 1 on validation or I/O errors."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.mode == "final" and args.expected_seeds is None:
            raise ValueError("--expected-seeds is required when --mode is 'final'")

        for out_path in (args.output_json, args.output_markdown):
            if out_path is not None:
                _validate_output_path(out_path)
        if args.output_json is not None and args.output_markdown is not None:
            _check_output_paths(args.output_json, args.output_markdown)

        protocol_sha256: str | None = None
        manifest_sha256: str | None = None
        if args.mode == "final":
            final_protocol_mod = _load_final_protocol_module()
            if final_protocol_mod is not None:
                registered = final_protocol_mod.load_final_protocol(args.expected_seeds)
                if args.bootstrap_resamples not in (None, registered.bootstrap_resamples):
                    raise ValueError(
                        f"--bootstrap-resamples cannot differ from protocol value "
                        f"{registered.bootstrap_resamples} in final mode"
                    )
                if args.bootstrap_seed not in (None, registered.bootstrap_seed):
                    raise ValueError(
                        f"--bootstrap-seed cannot differ from protocol value "
                        f"{registered.bootstrap_seed} in final mode"
                    )
                rows = load_metric_rows(args.input)
                result = run_analysis(
                    rows,
                    mode="final",
                    seed_manifest=args.expected_seeds,
                    alpha=float(registered.alpha),
                    ci_level=float(registered.ci_level),
                    bootstrap_resamples=registered.bootstrap_resamples,
                    bootstrap_seed=registered.bootstrap_seed,
                )
                protocol_sha256 = (
                    getattr(result, "protocol_sha256", None) or registered.protocol_sha256
                )
                manifest_sha256 = (
                    getattr(result, "seed_manifest_sha256", None) or registered.seed_manifest_sha256
                )
            else:
                expected_seeds, protocol, protocol_sha256, manifest_sha256 = (
                    _verify_and_load_final_manifest(args.expected_seeds)
                )
                protocol_resamples = protocol["bootstrap"]["resamples"]
                protocol_seed = protocol["bootstrap"]["seed"]
                if args.bootstrap_resamples not in (None, protocol_resamples):
                    raise ValueError(
                        f"--bootstrap-resamples cannot differ from protocol value "
                        f"{protocol_resamples} in final mode"
                    )
                if args.bootstrap_seed not in (None, protocol_seed):
                    raise ValueError(
                        f"--bootstrap-seed cannot differ from protocol value "
                        f"{protocol_seed} in final mode"
                    )
                rows = load_metric_rows(args.input)
                if "seed_manifest" in inspect.signature(analyze_protocol_matrix).parameters:
                    result = run_analysis(
                        rows,
                        mode="final",
                        seed_manifest=args.expected_seeds,
                        alpha=float(protocol["alpha"]),
                        ci_level=float(protocol["ci_level"]),
                        bootstrap_resamples=protocol_resamples,
                        bootstrap_seed=protocol_seed,
                    )
                else:
                    result = run_analysis(
                        rows,
                        mode="final",
                        expected_seeds=expected_seeds,
                        alpha=float(protocol["alpha"]),
                        ci_level=float(protocol["ci_level"]),
                        bootstrap_resamples=protocol_resamples,
                        bootstrap_seed=protocol_seed,
                    )
        else:
            rows = load_metric_rows(args.input)
            expected_seeds = (
                load_expected_seeds(args.expected_seeds)
                if args.expected_seeds is not None
                else None
            )
            bootstrap_resamples = (
                DEFAULT_BOOTSTRAP_RESAMPLES
                if args.bootstrap_resamples is None
                else args.bootstrap_resamples
            )
            bootstrap_seed = (
                DEFAULT_BOOTSTRAP_SEED if args.bootstrap_seed is None else args.bootstrap_seed
            )
            result = run_analysis(
                rows,
                mode=args.mode,
                expected_seeds=expected_seeds,
                bootstrap_resamples=bootstrap_resamples,
                bootstrap_seed=bootstrap_seed,
            )

        markdown_text = _render_markdown(result)
        if args.output_json is None and args.output_markdown is None:
            sys.stdout.write(markdown_text)
            if not markdown_text.endswith("\n"):
                sys.stdout.write("\n")
            return 0

        outputs: dict[str, dict[str, str]] = {}
        if args.output_json is not None:
            report_dict = result.to_dict()
            if args.mode == "final":
                assert protocol_sha256 is not None and manifest_sha256 is not None
                report_dict.setdefault("protocol_sha256", protocol_sha256)
                report_dict.setdefault("seed_manifest_sha256", manifest_sha256)
            json_text = json.dumps(report_dict, allow_nan=False, indent=2, sort_keys=True) + "\n"
            outputs["json"] = {
                "path": str(args.output_json),
                "sha256": _write_text_atomic(args.output_json, json_text),
            }
        if args.output_markdown is not None:
            md_content = markdown_text if markdown_text.endswith("\n") else markdown_text + "\n"
            outputs["markdown"] = {
                "path": str(args.output_markdown),
                "sha256": _write_text_atomic(args.output_markdown, md_content),
            }

        summary: dict[str, Any] = {
            "analysis_mode": result.analysis_mode,
            "n_seeds": result.n_seeds,
            "hypotheses": {
                h.hypothesis_id: {
                    "p_raw": h.p_raw,
                    "p_adjusted": h.p_adjusted,
                    "rejected": h.rejected,
                }
                for h in result.hypotheses
            },
            "outputs": outputs,
        }
        if args.mode == "final":
            assert protocol_sha256 is not None and manifest_sha256 is not None
            summary["protocol_sha256"] = protocol_sha256
            summary["seed_manifest_sha256"] = manifest_sha256
        sys.stdout.write(json.dumps(summary, allow_nan=False, indent=2, sort_keys=True) + "\n")
        return 0
    except (ValueError, KeyError, TypeError, OSError, sqlite3.Error, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
