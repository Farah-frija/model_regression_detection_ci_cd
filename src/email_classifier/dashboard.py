"""Render a self-contained cost and request-audit dashboard."""

from __future__ import annotations

import argparse
import html
import math
import sys
import webbrowser
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from .audit import read_requests
from .runner import DEFAULT_RUNS_DIR

COLORS = ("#6c63ff", "#16a085", "#f39c12", "#e74c3c", "#3498db", "#9b59b6")


def summarize_requests(requests: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate spend, model use, verifier quality and escalation rates."""
    routed_costs = [row["cost_usd"] for row in requests if row["cost_usd"] is not None]
    comparable = [
        row for row in requests
        if row["cost_usd"] is not None and row["gpt4o_cost_usd"] is not None
    ]
    routed_total = sum(routed_costs)
    baseline_total = sum(row["gpt4o_cost_usd"] for row in comparable)
    comparable_routed_total = sum(row["cost_usd"] for row in comparable)
    savings = baseline_total - comparable_routed_total
    savings_percent = savings / baseline_total * 100 if baseline_total else None

    model_counts = Counter(row["routed_model"] for row in requests)
    quality_counts = Counter(
        "Correct" if row["quality_score"] == 1
        else "Incorrect" if row["quality_score"] == 0
        else "Unscored"
        for row in requests
    )
    daily: dict[str, dict[str, float | int]] = defaultdict(
        lambda: {"routed_cost": 0.0, "gpt4o_cost": 0.0, "requests": 0, "escalations": 0}
    )
    weekly: dict[str, dict[str, float | int]] = defaultdict(
        lambda: {"routed_cost": 0.0, "gpt4o_cost": 0.0, "requests": 0, "escalations": 0}
    )
    escalation_by_day: dict[str, dict[str, int]] = defaultdict(
        lambda: {"requests": 0, "escalations": 0}
    )

    for row in requests:
        stamp = datetime.fromisoformat(row["timestamp"])
        day = stamp.date().isoformat()
        year, week_number, _ = stamp.isocalendar()
        week = f"{year}-W{week_number:02d}"
        for bucket, key in ((daily, day), (weekly, week)):
            bucket[key]["requests"] += 1
            bucket[key]["escalations"] += row["escalated"]
            if row["cost_usd"] is not None:
                bucket[key]["routed_cost"] += row["cost_usd"]
            if row["cost_usd"] is not None and row["gpt4o_cost_usd"] is not None:
                bucket[key]["gpt4o_cost"] += row["gpt4o_cost_usd"]
        escalation_by_day[day]["requests"] += 1
        escalation_by_day[day]["escalations"] += row["escalated"]

    return {
        "request_count": len(requests),
        "cost_coverage": len(routed_costs) / len(requests) if requests else 0.0,
        "routed_cost": routed_total,
        "gpt4o_cost": baseline_total,
        "comparable_routed_cost": comparable_routed_total,
        "savings": savings,
        "savings_percent": savings_percent,
        "model_counts": dict(model_counts),
        "quality_counts": dict(quality_counts),
        "daily": dict(sorted(daily.items())),
        "weekly": dict(sorted(weekly.items())),
        "escalation_by_day": dict(sorted(escalation_by_day.items())),
    }


def _money(value: float | None) -> str:
    return "n/a" if value is None else f"${value:,.6f}"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{html.escape(value)}</th>" for value in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{value}</td>" for value in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _cost_rows(
    periods: dict[str, dict[str, float | int]],
) -> list[list[str]]:
    return [
        [
            html.escape(period),
            str(values["requests"]),
            _money(float(values["routed_cost"])),
            _money(float(values["gpt4o_cost"])),
            str(values["escalations"]),
        ]
        for period, values in periods.items()
    ]


def _pie_svg(counts: dict[str, int]) -> str:
    total = sum(counts.values())
    if not total:
        return '<p class="muted">No requests yet.</p>'
    parts = []
    angle = -math.pi / 2
    for index, (_, count) in enumerate(counts.items()):
        fraction = count / total
        next_angle = angle + fraction * math.tau
        x1, y1 = 100 + 75 * math.cos(angle), 100 + 75 * math.sin(angle)
        x2, y2 = 100 + 75 * math.cos(next_angle), 100 + 75 * math.sin(next_angle)
        if count == total:
            path = f'<circle cx="100" cy="100" r="75" fill="{COLORS[index % len(COLORS)]}"/>'
        else:
            large = 1 if fraction > 0.5 else 0
            path = (
                f'<path d="M 100 100 L {x1:.2f} {y1:.2f} '
                f'A 75 75 0 {large} 1 {x2:.2f} {y2:.2f} Z" '
                f'fill="{COLORS[index % len(COLORS)]}"/>'
            )
        parts.append(path)
        angle = next_angle
    legend = "".join(
        f'<li><span style="background:{COLORS[i % len(COLORS)]}"></span>'
        f'{html.escape(label)} — {count / total:.1%}</li>'
        for i, (label, count) in enumerate(counts.items())
    )
    return f'<div class="chart-row"><svg viewBox="0 0 200 200">{ "".join(parts) }</svg><ul>{legend}</ul></div>'


def _quality_svg(counts: dict[str, int]) -> str:
    scored = counts.get("Correct", 0) + counts.get("Incorrect", 0)
    if not scored:
        return '<p class="muted">No verifier scores yet.</p>'
    bars = []
    for index, label in enumerate(("Correct", "Incorrect")):
        value = counts.get(label, 0)
        width = value / scored * 100
        y = 28 + index * 50
        bars.append(
            f'<text x="0" y="{y + 17}">{label}</text>'
            f'<rect x="95" y="{y}" width="{width * 2.4:.1f}" height="26" '
            f'rx="4" fill="{COLORS[index]}"/>'
            f'<text x="345" y="{y + 18}">{value} ({width:.1f}%)</text>'
        )
    return f'<svg class="wide-chart" viewBox="0 0 470 125">{"".join(bars)}</svg>'


def _escalation_svg(by_day: dict[str, dict[str, int]]) -> str:
    if not by_day:
        return '<p class="muted">No requests yet.</p>'
    days = list(by_day.items())
    points = []
    labels = []
    for index, (day, value) in enumerate(days):
        x = 35 + (index * 430 / max(1, len(days) - 1))
        rate = value["escalations"] / value["requests"] if value["requests"] else 0.0
        y = 120 - rate * 90
        points.append(f"{x:.1f},{y:.1f}")
        if len(days) <= 8 or index in (0, len(days) - 1):
            labels.append(f'<text x="{x:.1f}" y="148" text-anchor="middle">{html.escape(day[5:])}</text>')
    return (
        '<svg class="wide-chart" viewBox="0 0 500 165">'
        '<line x1="30" y1="120" x2="475" y2="120" stroke="#ccd1dc"/>'
        f'<polyline points="{" ".join(points)}" fill="none" stroke="{COLORS[0]}" stroke-width="3"/>'
        f'{"".join(labels)}</svg>'
    )


def render_dashboard(requests: list[dict[str, Any]]) -> str:
    metrics = summarize_requests(requests)
    percentage = metrics["savings_percent"]
    headline = f'{percentage:.1f}%' if percentage is not None else "n/a"
    savings_text = (
        f'Estimated savings: {_money(metrics["savings"])} vs GPT-4o for comparable requests.'
        if percentage is not None
        else "Savings will appear once requests have known token usage and configured model prices."
    )
    cost_disclaimer = (
        f'Cost estimate coverage: {metrics["cost_coverage"]:.1%}. '
        "Requests without usage metadata or an exact configured model price are excluded from "
        "cost comparisons. Failed requests may have unreported provider charges."
    )
    daily_table = _table(
        ["UTC day", "Requests", "Routed cost", "GPT-4o comparison", "Escalations"],
        _cost_rows(metrics["daily"]),
    )
    weekly_table = _table(
        ["UTC week", "Requests", "Routed cost", "GPT-4o comparison", "Escalations"],
        _cost_rows(metrics["weekly"]),
    )
    quality_counts = metrics["quality_counts"]
    model_chart = _pie_svg(metrics["model_counts"])
    quality_chart = _quality_svg(quality_counts)
    escalation_chart = _escalation_svg(metrics["escalation_by_day"])
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LLM Cost &amp; Quality Dashboard</title>
<style>
:root{{color-scheme:light;--ink:#17202e;--muted:#687386;--line:#e4e8ef;--paper:#f5f7fb}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--paper);color:var(--ink);font:15px/1.5 system-ui,sans-serif}}
main{{max-width:1180px;margin:0 auto;padding:36px 22px}}h1{{margin:0 0 4px;font-size:30px}}
h2{{font-size:18px;margin:0 0 18px}}.muted{{color:var(--muted)}}.sub{{color:var(--muted);margin:0 0 26px}}
.hero{{background:#171c35;color:white;border-radius:18px;padding:27px 30px;margin-bottom:20px}}
.hero strong{{display:block;font-size:clamp(42px,8vw,72px);line-height:1.05;color:#a8e6cf}}
.hero small{{color:#d7d9e3}}.cards{{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-bottom:18px}}
.card,.panel{{background:white;border:1px solid var(--line);border-radius:14px;padding:20px}}
.value{{font-size:25px;font-weight:700}}.label{{color:var(--muted);font-size:13px}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:16px}}
table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{padding:10px 8px;text-align:left;border-bottom:1px solid var(--line)}}
th{{color:var(--muted);font-weight:600}}.chart-row{{display:flex;align-items:center;gap:24px}}
.chart-row svg{{width:190px;height:190px}}ul{{list-style:none;padding:0}}li{{margin:8px 0}}li span{{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:8px}}
.wide-chart{{width:100%;height:auto}}.note{{font-size:12px;color:var(--muted);margin-top:14px}}
@media(max-width:760px){{.grid,.cards{{grid-template-columns:1fr}}.chart-row{{flex-wrap:wrap}}}}
</style></head>
<body><main>
<h1>LLM Cost &amp; Quality Dashboard</h1>
<p class="sub">Request audit trail · {metrics["request_count"]} model attempts · costs are estimates from configured token rates</p>
<section class="hero"><small>COST REDUCTION VS GPT-4o</small><strong>{headline}</strong>
<div>{html.escape(savings_text)}</div></section>
<section class="cards">
<div class="card"><div class="label">Routed-model spend</div><div class="value">{_money(metrics["routed_cost"])}</div></div>
<div class="card"><div class="label">GPT-4o equivalent spend</div><div class="value">{_money(metrics["gpt4o_cost"])}</div></div>
<div class="card"><div class="label">Audited requests</div><div class="value">{metrics["request_count"]}</div></div>
</section>
<section class="grid">
<article class="panel"><h2>Model routing distribution</h2>{model_chart}</article>
<article class="panel"><h2>Verifier quality distribution</h2>{quality_chart}
<p class="muted">Correct = 1.0; incorrect = 0.0; excluded/outage outcomes are unscored.</p></article>
</section>
<section class="grid">
<article class="panel"><h2>Daily cost comparison</h2>{daily_table}</article>
<article class="panel"><h2>Weekly cost comparison</h2>{weekly_table}</article>
</section>
<section class="panel"><h2>Escalation rate over time</h2>{escalation_chart}
<p class="muted">Current evaluation flow has no model router, so its observed escalation rate is 0%.</p></section>
<p class="note">{html.escape(cost_disclaimer)} Pricing rates live in config/model_pricing.yaml. Prompt text is never stored, only its SHA-256 hash.</p>
</main></body></html>"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the request cost dashboard.")
    parser.add_argument("--db", type=Path, default=DEFAULT_RUNS_DIR / "requests.sqlite3")
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS_DIR / "dashboard.html")
    parser.add_argument("--open", action="store_true", help="Open the generated dashboard.")
    args = parser.parse_args(argv)

    try:
        requests = read_requests(args.db)
        content = render_dashboard(requests)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content, encoding="utf-8")
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if args.open:
        webbrowser.open(args.output.resolve().as_uri())
    print(f"Dashboard saved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
