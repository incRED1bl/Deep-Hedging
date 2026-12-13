"""Vector plots of the stored paired effects and distribution diagnostics."""

from xml.etree import ElementTree as ET

from finmath.statistics import DEFAULT_COMPARATORS, DEFAULT_COST_BPS_GRID

V = "annualized_realized_volatility"
U = "executed_shares_per_day"
FEES = "total_commission_paid"
RMSE = "hedging_error_rmse"
PNL = "net_pnl_observed"
METRICS = {
    V: "Волатильность, доля",
    U: "Оборот, акций/день",
    FEES: "Комиссии, USD",
    RMSE: "RMSE, доля",
    PNL: "Чистый P&L, USD",
}
POLICIES = {"bs": "Black–Scholes", "leland": "Leland", "band": "Пороговая"}
COLORS = ("#00695d", "#39569f", "#a24a18")
INK = "#172941"
MUTED = "#495f73"


def _text(root, x, y, label, size=15, anchor="middle", color=INK, weight="normal"):
    ET.SubElement(
        root,
        "text",
        x=str(x),
        y=str(y),
        fill=color,
        **{
            "font-size": str(size),
            "font-weight": weight,
            "text-anchor": anchor,
        },
    ).text = str(label)


def _line(root, x1, y1, x2, y2, color="#bdcad3", width=1):
    ET.SubElement(
        root,
        "path",
        d=f"M{x1:.2f} {y1:.2f}L{x2:.2f} {y2:.2f}",
        stroke=color,
        **{"stroke-width": str(width)},
    )


def _canvas(title, note, data, digest, height):
    mode = "FIXTURE · демонстрация" if data["analysis_mode"] == "fixture" else "FINAL"
    root = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        role="img",
        viewBox=f"0 0 1200 {height}",
        width="1200",
        height=str(height),
        **{"font-family": "sans-serif"},
    )
    ET.SubElement(root, "title").text = f"{mode} — {title}"
    ET.SubElement(root, "desc").text = f"{note} · analysis.json SHA256 {digest}"
    ET.SubElement(root, "rect", width="100%", height="100%", fill="white")
    _text(root, 28, 40, title, 26, "start", weight="bold")
    _text(root, 1172, 39, f"{mode} · N = {data['n_seeds']}", 18, "end", "#913b12", "bold")
    _text(root, 28, 73, note, 16, "start", MUTED)
    return root


def _svg(root):
    return ET.tostring(root, encoding="unicode") + "\n"


def _effect(root, row, x, y, scale, color):
    point = row["estimate"]
    if point is None:
        _text(root, x, y + 5, f"NA ({row['n_complete_pairs']}/{row['n_seeds']})", color=MUTED)
        return
    ci = row["bootstrap_ci"]
    if not ci["degenerate"]:
        left, right = x + ci["lower"] * scale, x + ci["upper"] * scale
        _line(root, left, y, right, y, color, 3)
        for end in (left, right):
            _line(root, end, y - 5, end, y + 5, color, 2)
    marker = ET.SubElement(
        root,
        "circle",
        cx=f"{x + point * scale:.2f}",
        cy=str(y),
        r="5",
        stroke=color,
        fill="white" if ci["degenerate"] else color,
        **{"stroke-width": "2"},
    )
    ET.SubElement(marker, "title").text = (
        f"{point} [{ci['lower']}, {ci['upper']}]" if not ci["degenerate"] else f"{point} (точка)"
    )


def effects(data, digest, rows, metrics, title):
    level = data["ci_level"]
    root = _canvas(
        title,
        "DL минус указанная стратегия   ·   точка — средняя разность   ·   "
        f"отрезок — маргинальный ДИ уровня {level * 100:.5g}% бутстрэпа по рыночным seeds",
        data,
        digest,
        747,
    )
    _text(root, 32, 113, "Сравнение", anchor="start", weight="bold")
    _text(root, 178, 113, "б.п.", weight="bold")
    # Keep one symmetric scale per metric across all policies and commissions.
    width = 972 / len(metrics)
    for col, metric in enumerate(metrics):
        x = 211 + width * (col + 0.5)
        half = width / 2 - 30
        _text(root, x, 113, METRICS[metric], 17, weight="bold")
        limit = max(
            (
                abs(value)
                for (policy, cost, name), row in rows.items()
                if name == metric and row["estimate"] is not None
                for value in (
                    row["estimate"],
                    row["bootstrap_ci"]["lower"],
                    row["bootstrap_ci"]["upper"],
                )
            ),
            default=None,
        )
        if limit is not None:
            _text(root, x, 141, "0", color=MUTED)
            _line(root, x, 151, x, 688, "#8397a7")
            if limit:
                for edge, value in ((x - half, -limit), (x + half, limit)):
                    _text(root, edge, 141, f"{value:.3g}", 13, color=MUTED)
                    _line(root, edge, 151, edge, 688, "#e1e9ed")
        for group, policy in enumerate(DEFAULT_COMPARATORS):
            top, color = 170 + group * 184, COLORS[group]
            if not col:
                _text(root, 32, top + 67, POLICIES[policy], 16, "start", color, "bold")
                if group:
                    _line(root, 28, top - 28, 1172, top - 28)
            for i, cost in enumerate(DEFAULT_COST_BPS_GRID):
                y = top + i * 32
                if not col:
                    _text(root, 178, y + 5, cost)
                _effect(root, rows[policy, cost, metric], x, y, half / limit if limit else 0, color)
    _text(
        root,
        28,
        722,
        "Пустая точка — нулевая дисперсия без гарантии покрытия. "
        "NA — нет полной оценки, в скобках число полных пар из N.",
        15,
        "start",
        MUTED,
    )
    return _svg(root)


def diagnostics(data, digest):
    root = _canvas(
        "Распределения по рыночным seeds",
        "Гистограммы показывают число seeds. На Q–Q по горизонтали отложены "
        "квантили N(0, 1), по вертикали — наблюдения.",
        data,
        digest,
        635,
    )
    for i, label in enumerate(("H1 · ΔV при 10 б.п.", "H2 · ΔU при 10 б.п.", "H3 · наклон ΔV")):
        diag = data["diagnostics"][f"H{i + 1}"]
        counts = diag["histogram_counts"]
        edges = diag["histogram_edges"]
        points = diag["qq_points"]
        left, color = 96 + i * 390, COLORS[i]
        _text(root, left + 130, 115, label, 19, color=color, weight="bold")
        peak, low, high = max(counts), edges[0], edges[-1]
        _text(root, left - 12, 151, peak, anchor="end")
        _text(root, left - 12, 294, 0, anchor="end")
        _line(root, left, 146, left + 260, 146)
        _line(root, left, 289, left + 260, 289)
        step = 260 / len(counts)
        for j, count in enumerate(counts):
            height = 143 * count / peak
            ET.SubElement(
                root,
                "rect",
                x=f"{left + step * j + 1:.2f}",
                y=f"{289 - height:.2f}",
                width=f"{step - 2:.2f}",
                height=f"{height:.2f}",
                fill=color,
            )
        if low == high:
            _text(root, left + 130, 314, f"{low:.4g}")
            _text(root, left + 130, 476, "Q–Q · нулевая дисперсия", color=MUTED)
            continue
        _text(root, left, 314, f"{low:.4g}")
        _text(root, left + 260, 314, f"{high:.4g}")
        _text(root, left + 130, 364, "Q–Q", 17, color=color, weight="bold")
        _line(root, left, 398, left, 569)
        _line(root, left, 569, left + 260, 569)
        _text(root, left - 10, 403, f"{high:.4g}", 14, "end")
        _text(root, left - 10, 574, f"{low:.4g}", 14, "end")
        qmax = points[-1][0]
        for q in (-qmax, 0, qmax):
            _text(root, left + 130 * (1 + q / qmax), 596, f"{q:.3g}", color=MUTED)
        for q, value in points:
            x = left + 130 * (1 + q / qmax)
            y = 569 - 171 * (value - low) / (high - low)
            ET.SubElement(root, "circle", cx=f"{x:.2f}", cy=f"{y:.2f}", r="3.5", fill=color)
    return _svg(root)
