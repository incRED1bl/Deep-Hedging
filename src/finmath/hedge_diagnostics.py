"""Render executed hedge positions and trades from a market journal.

AI assistance: OpenAI Codex, 2026-11-28 (journal reconstruction and SVG rendering).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class HedgeDay:
    step: int
    closing_lots: int
    bought_lots: int
    sold_lots: int


@dataclass(frozen=True, slots=True)
class HedgeTrace:
    agent: int
    seed: int
    commission: float
    lot_size_micros: int
    days: tuple[HedgeDay, ...]


def _read_day(journal: Path, step: int) -> dict[str, Any]:
    path = journal / f"{step:010d}.json"
    with path.open(encoding="utf-8") as source:
        day = json.load(source)
    if day["schema_version"] != 1 or day["step"] != step:
        raise ValueError(f"{path}: expected journal schema 1 and step {step}")
    return day


def read_hedge_trace(journal: Path, *, agent: int, start: int, end: int) -> HedgeTrace:
    """Read the inclusive window, carrying in holdings from every preceding step."""
    trace, _ = _read_hedge_trace(journal, agent=agent, start=start, end=end)
    return trace


def _read_hedge_trace(
    journal: Path, *, agent: int, start: int, end: int
) -> tuple[HedgeTrace, dict]:
    if start < 0 or end < start:
        raise ValueError("expected 0 <= start <= end")

    opening = _read_day(journal, 0)
    metadata = opening["metadata"]
    population = metadata["population"]
    first_hedger = population["fundamentalists"] + population["trend_traders"]
    first_hedger += population["noise_traders"]
    if not first_hedger <= agent < first_hedger + population["hedgers"]:
        raise ValueError(f"agent {agent} is outside the hedger population")

    positions = [
        posting["net_lots"]
        for posting in opening["postings"]
        if posting["type"] == "opening" and posting["agent"] == agent
    ]
    if len(positions) != 1:
        raise ValueError(f"expected one opening portfolio for agent {agent}")
    position = positions[0]
    selected = [HedgeDay(0, position, 0, 0)] if start == 0 else []
    for step in range(1, end + 1):
        bought = sold = 0
        for posting in _read_day(journal, step)["postings"]:
            if posting["type"] != "fill":
                continue
            if posting["buyer"] == agent:
                bought += posting["lots"]
            if posting["seller"] == agent:
                sold += posting["lots"]
        position += bought - sold
        if step >= start:
            selected.append(HedgeDay(step, position, bought, sold))
    trace = HedgeTrace(
        agent,
        metadata["seed"],
        metadata["one_way_commission"],
        metadata["lot_size_micros"],
        tuple(selected),
    )
    return trace, metadata


def render_svg(
    trace: HedgeTrace,
    *,
    label: str,
    measurements: tuple[str, ...] = ("positions", "trades"),
    opening_anchor: bool = False,
) -> str:
    days = trace.days
    first, last = days[0].step, days[-1].step
    lot = trace.lot_size_micros / 1_000_000
    positions = "positions" in measurements
    trades = "trades" in measurements
    if not measurements or set(measurements) - {"positions", "trades"}:
        raise ValueError("expected positions and/or trades")
    trade_days = days[1:] if opening_anchor else days
    width, height = 900, 492 if positions and trades else 290
    left, right = 100, 865
    pos_top, pos_bottom = 99, 230
    trade_top, trade_bottom = (301, 432) if positions else (pos_top, pos_bottom)
    safe_label = escape(label)
    subtitle = f"seed {trace.seed} · hedger {trace.agent} · {trace.commission * 10000:g} bp"
    if opening_anchor:
        subtitle += f" · opening balance at close {first}, executions from {first + 1}"
    description = {
        (True, True): "End-of-step stock holdings and executed buy and sell quantities",
        (True, False): "End-of-step stock holdings",
        (False, True): "Executed buy and sell quantities",
    }[positions, trades]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{safe_label}</title>',
        f'<desc id="desc">{subtitle}. {description} in shares by market step.</desc>',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="system-ui,sans-serif" fill="#182338" font-size="13">',
        f'<text x="{left}" y="32" font-size="21">{safe_label}</text>',
        f'<text x="{left}" y="54" fill="#475569">{subtitle}</text>',
    ]
    if positions:
        parts.append(f'<text x="{left}" y="84">Closing position (shares)</text>')
    if trades:
        title_y = 279 if positions else 84
        parts.extend(
            [
                f'<text x="{left}" y="{title_y}">Executed trades (shares)</text>',
                f'<text x="675" y="{title_y}" fill="#086149">+ Buys</text>',
                f'<text x="765" y="{title_y}" fill="#a13a22">− Sells</text>',
            ]
        )

    def x_at(step: int) -> float:
        return (
            (left + right) / 2
            if first == last
            else (left + (step - first) * (right - left) / (last - first))
        )

    pos_min = min(0, min(day.closing_lots for day in days))
    pos_max = max(0, max(day.closing_lots for day in days))
    if pos_min == pos_max:
        pos_min, pos_max = -1, 1
    trade_max = max(1, max((max(day.bought_lots, day.sold_lots) for day in trade_days), default=0))

    def pos_y(lots: int) -> float:
        return pos_bottom - (lots - pos_min) * (pos_bottom - pos_top) / (pos_max - pos_min)

    def trade_y(lots: int) -> float:
        return (trade_top + trade_bottom) / 2 - lots * (trade_bottom - trade_top) / (2 * trade_max)

    grid = [(lots, pos_y(lots)) for lots in sorted({pos_min, 0, pos_max})] if positions else []
    if trades:
        grid.extend((lots, trade_y(lots)) for lots in (-trade_max, 0, trade_max))
    for lots, y in grid:
        color = "#9eacbc" if lots == 0 else "#e0e7ef"
        parts.append(
            f'<path d="M{left} {y:.2f} H{right}" stroke="{color}"/>'
            f'<text x="{left - 9}" y="{y + 4:.2f}" text-anchor="end">{lots * lot:g}</text>'
        )

    if positions:
        position_path = f"M{x_at(first):.2f} {pos_y(days[0].closing_lots):.2f}"
        for day in days[1:]:
            position_path += f" H{x_at(day.step):.2f} V{pos_y(day.closing_lots):.2f}"
        parts.append(f'<path d="{position_path}" stroke="#1b51a2" stroke-width="2" fill="none"/>')
    bar_width = min(10, (right - left) / len(days) * 0.66)
    for day in days:
        x = x_at(day.step)
        if positions:
            parts.append(
                f'<circle cx="{x:.2f}" cy="{pos_y(day.closing_lots):.2f}" r="2.4" fill="#1b51a2">'
                f"<title>Step {day.step}: {day.closing_lots * lot:g} shares</title></circle>"
            )
        if not trades or (opening_anchor and day.step == first):
            continue
        for side, lots, color in [
            ("Bought", day.bought_lots, "#086149"),
            ("Sold", -day.sold_lots, "#a13a22"),
        ]:
            if lots:
                y = trade_y(lots)
                zero = trade_y(0)
                parts.append(
                    f'<rect x="{x - bar_width / 2:.2f}" y="{min(y, zero):.2f}" '
                    f'width="{bar_width:.2f}" height="{abs(y - zero):.2f}" fill="{color}">'
                    f"<title>Step {day.step}: {side} {abs(lots) * lot:g} shares</title></rect>"
                )

    ticks = {first + (last - first) * i // 6 for i in range(7)}
    for step in sorted(ticks):
        parts.append(
            f'<text x="{x_at(step):.2f}" y="{height - 40}" text-anchor="middle">{step}</text>'
        )
    parts.append(
        f'<text x="483" y="{height - 14}" text-anchor="middle">Market step</text></g></svg>'
    )
    return "\n".join(parts) + "\n"


def render_figure(
    trace: HedgeTrace,
    *,
    label: str,
    measurements: tuple[str, ...],
    opening_anchor: bool,
    suffix: str,
) -> bytes:
    svg = render_svg(trace, label=label, measurements=measurements, opening_anchor=opening_anchor)
    if suffix == ".svg":
        return svg.encode("utf-8")
    if suffix != ".png":
        raise ValueError("expected an SVG or PNG output")
    try:
        import fontpkg
        from resvg_py import svg_to_bytes
    except ImportError as error:
        raise ValueError("PNG figures require the locked release dependency group") from error
    return svg_to_bytes(
        svg_string=svg,
        skip_system_fonts=True,
        font_files=[str(fontpkg.path("Roboto"))],
        sans_serif_family="Roboto",
        font_family="Roboto",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("journal", type=Path)
    parser.add_argument("--agent", type=int, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--label", required=True, help="Scenario and policy label")
    parser.add_argument(
        "--measurements",
        nargs="+",
        choices=("positions", "trades"),
        default=("positions", "trades"),
    )
    parser.add_argument(
        "--handoff", action="store_true", help="Treat the burn-in close as the opening balance"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        trace, metadata = _read_hedge_trace(
            args.journal, agent=args.agent, start=args.start, end=args.end
        )
        anchor = args.handoff and args.start == metadata["burn_in_days"]
        args.output.write_bytes(
            render_figure(
                trace,
                label=args.label,
                measurements=tuple(args.measurements),
                opening_anchor=anchor,
                suffix=args.output.suffix,
            )
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
