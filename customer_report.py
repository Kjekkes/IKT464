import argparse
import datetime as dt
import html
import json
import os
from pathlib import Path

import llm_analysis

DATA_FILE = Path(__file__).parent / "testdata.txt"
OUTPUT_FILE = Path(__file__).parent / "customer_report.html"

FLAG_FIELDS = [
    ("llm_business_opp", "Business opportunity"),
    ("llm_pain_points", "Pain points"),
    ("llm_trials", "Trials"),
    ("llm_market_int", "Market intelligence"),
    ("llm_competitor_int", "Competitor intel"),
    ("llm_cust_techn_info", "Customer technical info"),
    ("llm_advice_sol_techn", "Technical advice given"),
    ("llm_complaints_elkem", "Complaints about Elkem"),
    ("llm_sales_loss", "Sales loss"),
]

CATEGORICAL_SLOTS = ["#2a78d6", "#eb6834", "#1baf7a"]
SEQUENTIAL_DARK_TO_LIGHT = ["#1c5cab", "#2a78d6", "#5598e7", "#86b6ef"]
STATUS_COLORS = {"good": "#0ca30c", "warning": "#fab219", "critical": "#d03b3b"}


def parse_dt(value):
    if not value:
        return None
    return dt.datetime.fromisoformat(value.replace("Z", "+00:00"))


def load_reports(data_file=None):
    data_file = data_file or DATA_FILE
    raw = json.loads(data_file.read_text(encoding="utf-8"))
    by_report = {}
    for rec in raw["value"]:
        key = rec.get("VisitReportNumber_c") or rec["key"]
        by_report.setdefault(key, []).append(rec)

    reports = []
    for key, chunks in by_report.items():
        chunks.sort(key=lambda r: r.get("chunk_index", 0))
        primary = chunks[0]
        customer = next(
            (c.get("CustomerName_c") for c in chunks if c.get("CustomerName_c")), None
        )
        if not customer:
            continue
        content = " ".join(
            c.get("content", "").strip() for c in chunks if c.get("content")
        )
        flags = {field: any(c.get(field) for c in chunks) for field, _ in FLAG_FIELDS}
        reports.append(
            {
                "key": key,
                "customer": customer,
                "report_id": primary.get("VisitReportNumber_c"),
                "record_type": primary.get("source_record_type"),
                "url": primary.get("salesforce_record_url"),
                "name": primary.get("Name") or key,
                "date": parse_dt(primary.get("VisitDate_c")),
                "status": primary.get("Status_c") or "Unknown",
                "goal": primary.get("VisitGoal_c") or "Unspecified",
                "sentiment": (primary.get("llm_sentiment") or "").strip("[] ") or "unknown",
                "text": " ".join(content.split()),
                "snippet": " ".join(content.split())[:220],
                "flags": flags,
                "account": primary,
            }
        )
    reports.sort(key=lambda r: r["date"] or dt.datetime.min.replace(tzinfo=dt.timezone.utc))
    return reports


def list_customers(reports):
    counts = {}
    for r in reports:
        counts[r["customer"]] = counts.get(r["customer"], 0) + 1
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))


def select_customer(reports, query):
    query_lower = query.lower()
    exact = [r for r in reports if r["customer"].lower() == query_lower]
    if exact:
        name = exact[0]["customer"]
        return [r for r in reports if r["customer"] == name]

    matches = sorted({r["customer"] for r in reports if query_lower in r["customer"].lower()})
    if len(matches) == 1:
        return [r for r in reports if r["customer"] == matches[0]]
    if not matches:
        raise ValueError(
            f"No customer matching {query!r}. Run with --list-customers to see available names."
        )
    raise ValueError(
        f"{len(matches)} customers match {query!r}, be more specific:\n"
        + "\n".join(f"  - {name}" for name in matches[:20])
    )


def pick_snapshot(reports):
    def mod_time(r):
        return parse_dt(r["account"].get("LastModifiedDate_a")) or dt.datetime.min.replace(
            tzinfo=dt.timezone.utc
        )

    return max(reports, key=mod_time)["account"]


def risk_status(level):
    return {"High": "critical", "Medium": "warning", "Low": "good"}.get(level, "warning")


def compliance_status(status):
    return "good" if status == "Approved" else "warning"


def build_kpis(reports, snapshot):
    total = len(reports)
    dated = [r for r in reports if r["date"]]
    year_range = (
        f"{dated[0]['date'].year}\u2013{dated[-1]['date'].year}" if dated else "n/a"
    )
    complaints = sum(1 for r in reports if r["flags"]["llm_complaints_elkem"])
    sales_loss = sum(1 for r in reports if r["flags"]["llm_sales_loss"])
    sentiments = [r["sentiment"] for r in reports]
    dominant = max(set(sentiments), key=sentiments.count) if sentiments else "unknown"
    dominant_count = sentiments.count(dominant)

    risk = snapshot.get("RiskLevel_c") or "Unknown"
    compliance = snapshot.get("Compliance_Status_c") or "Unknown"

    tiles = [
        {"label": "Visit reports", "value": str(total), "sub": year_range, "tone": None},
        {
            "label": "Current risk level",
            "value": risk,
            "sub": "per latest account sync",
            "tone": risk_status(risk),
        },
        {
            "label": "Compliance status",
            "value": compliance,
            "sub": "per latest account sync",
            "tone": compliance_status(compliance),
        },
        {
            "label": "Dominant sentiment",
            "value": dominant,
            "sub": f"{dominant_count}/{total} reports",
            "tone": None,
        },
        {
            "label": "Complaints logged",
            "value": str(complaints),
            "sub": "about Elkem",
            "tone": "good" if complaints == 0 else "critical",
        },
        {
            "label": "Sales losses logged",
            "value": str(sales_loss),
            "sub": "across all reports",
            "tone": "good" if sales_loss == 0 else "critical",
        },
    ]
    return tiles


def risk_quality_note(reports):
    levels = {r["account"].get("RiskLevel_c") for r in reports if r["account"].get("RiskLevel_c")}
    if len(levels) <= 1:
        return None
    return (
        "Data quality note: RiskLevel_c is inconsistent across records in this export "
        f"({', '.join(sorted(levels))}). The KPI above uses the most recently modified "
        "account snapshot; treat it as indicative, not authoritative, until the source "
        "data is reconciled."
    )


def assign_goal_colors(reports):
    colors = {}
    for r in reports:
        if r["goal"] not in colors and len(colors) < len(CATEGORICAL_SLOTS):
            colors[r["goal"]] = CATEGORICAL_SLOTS[len(colors)]
    return colors


def build_timeline_svg(reports):
    width, height = 880, 110
    pad_left, pad_right, pad_top, pad_bottom = 40, 40, 16, 28
    dot_y = pad_top + (height - pad_top - pad_bottom) / 2

    dated = [r for r in reports if r["date"]]
    goal_colors = assign_goal_colors(dated)

    if not dated:
        return "<p>No dated visit reports to plot.</p>", goal_colors

    min_date = min(r["date"] for r in dated)
    max_date = max(r["date"] for r in dated)
    span = (max_date - min_date).total_seconds() or 1.0
    plot_w = width - pad_left - pad_right

    def x_of(d):
        if max_date == min_date:
            return pad_left + plot_w / 2
        return pad_left + (d - min_date).total_seconds() / span * plot_w

    parts = [
        f'<svg class="viz-root tl-svg" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="Visit report timeline">'
    ]
    parts.append(
        f'<line x1="{pad_left}" y1="{dot_y + 22}" x2="{width - pad_right}" '
        f'y2="{dot_y + 22}" class="tl-axis" />'
    )

    years = list(range(min_date.year, max_date.year + 1))
    for year in years:
        tick_date = dt.datetime(year, 1, 1, tzinfo=dt.timezone.utc)
        if tick_date < min_date or tick_date > max_date:
            continue
        tx = x_of(tick_date)
        parts.append(
            f'<line x1="{tx:.1f}" y1="{dot_y + 18}" x2="{tx:.1f}" y2="{dot_y + 24}" class="tl-tick" />'
        )
        parts.append(
            f'<text x="{tx:.1f}" y="{dot_y + 36}" class="tl-tick-label" text-anchor="middle">{year}</text>'
        )

    for r in dated:
        cx = x_of(r["date"])
        color = goal_colors.get(r["goal"], "#898781")
        tooltip = " | ".join(
            [
                r["date"].strftime("%d %b %Y"),
                html.escape(r["name"]),
                html.escape(r["status"]),
                html.escape(r["goal"]),
            ]
        )
        parts.append(
            f'<g class="tl-point" tabindex="0" '
            f'data-date="{html.escape(r["date"].strftime("%d %b %Y"))}" '
            f'data-name="{html.escape(r["name"])}" '
            f'data-status="{html.escape(r["status"])}" '
            f'data-goal="{html.escape(r["goal"])}" '
            f'data-snippet="{html.escape(r["snippet"])}" '
            f'aria-label="{tooltip}">'
        )
        parts.append(f'<circle cx="{cx:.1f}" cy="{dot_y}" r="11" class="tl-hit" />')
        if r["status"] == "Plan":
            parts.append(
                f'<circle cx="{cx:.1f}" cy="{dot_y}" r="7" fill="none" '
                f'stroke="{color}" stroke-width="1.5" stroke-dasharray="3,2" />'
            )
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{dot_y}" r="5" fill="{color}" '
            f'class="tl-dot-ring" />'
        )
        parts.append("</g>")

    parts.append("</svg>")
    return "".join(parts), goal_colors


def build_legend(goal_colors):
    items = "".join(
        f'<span class="legend-item"><span class="legend-swatch" '
        f'style="background:{color}"></span>{html.escape(goal)}</span>'
        for goal, color in goal_colors.items()
    )
    return f'<div class="legend">{items}</div>'


def build_bar_svg(reports):
    total = len(reports) or 1
    counts = [
        (label, sum(1 for r in reports if r["flags"][field]))
        for field, label in FLAG_FIELDS
    ]
    counts.sort(key=lambda c: c[1], reverse=True)

    width = 880
    label_w, value_w = 200, 50
    bar_area = width - label_w - value_w
    row_h, bar_h = 22, 14
    height = row_h * len(counts) + 8
    max_count = max((c for _, c in counts), default=1) or 1

    parts = [
        f'<svg class="viz-root bar-svg" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="Visit report signal counts">'
    ]
    for i, (label, count) in enumerate(counts):
        y = 10 + i * row_h
        bar_w = (count / max_count) * bar_area if max_count else 0
        step_idx = min(len(SEQUENTIAL_DARK_TO_LIGHT) - 1, i * len(SEQUENTIAL_DARK_TO_LIGHT) // len(counts))
        color = SEQUENTIAL_DARK_TO_LIGHT[step_idx]
        parts.append(
            f'<text x="{label_w - 10}" y="{y + bar_h / 2 + 4}" text-anchor="end" '
            f'class="bar-label">{html.escape(label)}</text>'
        )
        parts.append(
            f'<rect x="{label_w}" y="{y}" width="{max(bar_w, 2):.1f}" height="{bar_h}" '
            f'rx="4" ry="4" fill="{color}" tabindex="0" '
            f'data-label="{html.escape(label)}" data-count="{count}" data-total="{total}" '
            f'aria-label="{html.escape(label)}: {count} of {total} reports" />'
        )
        parts.append(
            f'<text x="{label_w + bar_w + 8:.1f}" y="{y + bar_h / 2 + 4}" '
            f'class="bar-value">{count}/{total}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def build_table(reports):
    rows = []
    for r in reports:
        signals = ", ".join(
            label for field, label in FLAG_FIELDS if r["flags"][field]
        ) or "\u2014"
        date_label = r["date"].strftime("%d %b %Y") if r["date"] else "Unknown"
        report_id = r.get("report_id") or "\u2014"
        rows.append(
            f"<tr id=\"report-{html.escape(r['key'])}\">"
            f"<td>{html.escape(date_label)}</td>"
            f"<td>{html.escape(report_id)}</td>"
            f"<td>{html.escape(r['name'])}</td>"
            f"<td>{html.escape(r['status'])}</td>"
            f"<td>{html.escape(r['goal'])}</td>"
            f"<td>{html.escape(r['sentiment'])}</td>"
            f"<td>{html.escape(signals)}</td>"
            f"<td>{html.escape(r['snippet'])}</td>"
            "</tr>"
        )
    return (
        "<table class=\"report-table\"><thead><tr>"
        "<th>Date</th><th>Report ID</th><th>Report</th><th>Status</th><th>Goal</th>"
        "<th>Sentiment</th><th>Signals</th><th>Snippet</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
    )


def render_tile(tile):
    tone_class = f" tone-{tile['tone']}" if tile["tone"] else ""
    return (
        f'<div class="tile{tone_class}">'
        f'<div class="tile-label">{html.escape(tile["label"])}</div>'
        f'<div class="tile-value">{html.escape(tile["value"])}</div>'
        f'<div class="tile-sub">{html.escape(tile["sub"])}</div>'
        "</div>"
    )


STYLE = """
.viz-page {
  color-scheme: light;
  --surface-1: #fcfcfb;
  --page-plane: #f9f9f7;
  --text-primary: #0b0b0b;
  --text-secondary: #52514e;
  --text-muted: #898781;
  --gridline: #e1e0d9;
  --axis: #c3c2b7;
  --border: rgba(11,11,11,0.10);
  --status-good: #0ca30c;
  --status-warning: #fab219;
  --status-critical: #d03b3b;
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  background: var(--page-plane);
  color: var(--text-primary);
  padding: 32px;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) .viz-page {
    color-scheme: dark;
    --surface-1: #1a1a19;
    --page-plane: #0d0d0d;
    --text-primary: #ffffff;
    --text-secondary: #c3c2b7;
    --text-muted: #898781;
    --gridline: #2c2c2a;
    --axis: #383835;
    --border: rgba(255,255,255,0.10);
  }
}
:root[data-theme="dark"] .viz-page {
  color-scheme: dark;
  --surface-1: #1a1a19;
  --page-plane: #0d0d0d;
  --text-primary: #ffffff;
  --text-secondary: #c3c2b7;
  --text-muted: #898781;
  --gridline: #2c2c2a;
  --axis: #383835;
  --border: rgba(255,255,255,0.10);
}
h1 { font-size: 22px; margin: 0 0 4px; }
h2 { font-size: 16px; margin: 0 0 12px; color: var(--text-secondary); font-weight: 600; }
.subtitle { color: var(--text-secondary); margin: 0 0 24px; }
.toggle-btn {
  border: 1px solid var(--border); background: var(--surface-1); color: var(--text-primary);
  padding: 6px 12px; border-radius: 6px; cursor: pointer; font-size: 13px;
}
.card {
  background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px;
  padding: 20px; margin-bottom: 24px;
}
.card.card-compact { padding: 14px 20px; }
.card.card-compact h2 { font-size: 13px; margin-bottom: 8px; }
.kpi-row { display: grid; grid-template-columns: repeat(6, 1fr); gap: 12px; margin-bottom: 24px; }
.tile {
  background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px;
  padding: 14px 16px;
}
.tile-label { font-size: 12px; color: var(--text-secondary); }
.tile-value { font-size: 22px; font-weight: 600; margin: 4px 0; }
.tile-sub { font-size: 11px; color: var(--text-muted); }
.tile.tone-good .tile-value { color: var(--status-good); }
.tile.tone-warning .tile-value { color: var(--status-warning); }
.tile.tone-critical .tile-value { color: var(--status-critical); }
.tl-axis, .tl-tick { stroke: var(--gridline); stroke-width: 1; }
.tl-tick-label { fill: var(--text-muted); font-size: 11px; }
.tl-hit { fill: transparent; cursor: pointer; }
.tl-dot-ring { stroke: var(--surface-1); stroke-width: 2; }
.bar-label { fill: var(--text-secondary); font-size: 12px; }
.bar-value { fill: var(--text-secondary); font-size: 12px; font-variant-numeric: tabular-nums; }
.bar-svg rect { cursor: pointer; }
.legend { display: flex; gap: 16px; margin-top: 8px; }
.legend-item { font-size: 12px; color: var(--text-secondary); display: flex; align-items: center; gap: 6px; }
.legend-swatch { width: 10px; height: 10px; border-radius: 2px; display: inline-block; }
.note {
  background: var(--surface-1); border: 1px solid var(--status-warning); border-left-width: 4px;
  border-radius: 6px; padding: 12px 16px; font-size: 13px; color: var(--text-secondary); margin-bottom: 24px;
}
.report-table { width: 100%; border-collapse: collapse; font-size: 13px; }
.report-table th, .report-table td {
  text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--gridline); vertical-align: top;
}
.report-table th { color: var(--text-secondary); font-weight: 600; }
#tooltip {
  position: fixed; display: none; background: var(--surface-1); border: 1px solid var(--border);
  border-radius: 6px; padding: 8px 10px; font-size: 12px; max-width: 280px; pointer-events: none;
  box-shadow: 0 2px 8px rgba(0,0,0,0.15); color: var(--text-primary); z-index: 10;
}
#tooltip .tt-value { font-weight: 600; }
#tooltip .tt-label { color: var(--text-secondary); }
.finding { border-top: 1px solid var(--gridline); padding: 14px 0; }
.finding:first-of-type { border-top: none; padding-top: 4px; }
.finding-head { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.finding-kind { font-size: 12px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.04em; }
.finding-topic { font-weight: 600; }
.finding-dev { font-size: 12px; color: var(--text-secondary); }
.finding-explanation { margin: 6px 0; color: var(--text-secondary); font-size: 13px; }
.finding-refs { display: flex; gap: 8px; flex-wrap: wrap; }
.finding-ref {
  font-size: 11px; color: var(--text-secondary); text-decoration: none;
  border: 1px solid var(--border); border-radius: 4px; padding: 1px 6px;
}
.finding-ref:hover { color: var(--text-primary); border-color: var(--axis); }
.badge {
  font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.03em;
  border-radius: 4px; padding: 2px 8px;
}
.badge.tone-good { color: var(--status-good); background: color-mix(in srgb, var(--status-good) 14%, transparent); }
.badge.tone-warning { color: var(--status-warning); background: color-mix(in srgb, var(--status-warning) 18%, transparent); }
.badge.tone-critical { color: var(--status-critical); background: color-mix(in srgb, var(--status-critical) 14%, transparent); }
.badge.tone-neutral { color: var(--text-secondary); background: color-mix(in srgb, var(--text-muted) 18%, transparent); }
.stability-row { display: grid; grid-template-columns: repeat(2, 1fr); gap: 14px; margin-bottom: 8px; }
.stability-item { border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px; }
.stability-label { font-weight: 600; }
.metrics-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }
.compare-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 20px; }
.compare-col { border: 1px solid var(--border); border-radius: 8px; padding: 14px; }
.compare-col h3 { font-size: 14px; margin: 0 0 10px; }
.compare-deployment { font-size: 11px; font-weight: 400; color: var(--text-muted); }
.compare-col .metrics-grid { grid-template-columns: repeat(2, 1fr); margin-top: 10px; }
.metric { display: flex; flex-direction: column; gap: 2px; }
.metric-label { font-size: 11px; color: var(--text-muted); }
.metric-value { font-size: 14px; font-weight: 600; }
"""

SCRIPT = """
(function () {
  var tooltip = document.getElementById('tooltip');

  function showTooltip(x, y, lines) {
    tooltip.innerHTML = '';
    lines.forEach(function (line) {
      var row = document.createElement('div');
      var strong = document.createElement('span');
      strong.className = 'tt-value';
      strong.textContent = line.value;
      var label = document.createElement('span');
      label.className = 'tt-label';
      label.textContent = ' ' + line.label;
      row.appendChild(strong);
      row.appendChild(label);
      tooltip.appendChild(row);
    });
    tooltip.style.left = (x + 14) + 'px';
    tooltip.style.top = (y + 14) + 'px';
    tooltip.style.display = 'block';
  }

  function hideTooltip() {
    tooltip.style.display = 'none';
  }

  document.querySelectorAll('.tl-point').forEach(function (el) {
    function reveal(evt) {
      showTooltip(evt.clientX, evt.clientY, [
        { value: el.dataset.date, label: '' },
        { value: el.dataset.name, label: '' },
        { value: el.dataset.status, label: '\u00b7 ' + el.dataset.goal },
        { value: '', label: el.dataset.snippet },
      ]);
    }
    el.addEventListener('pointermove', reveal);
    el.addEventListener('pointerenter', reveal);
    el.addEventListener('pointerleave', hideTooltip);
    el.addEventListener('focus', function () {
      var rect = el.getBoundingClientRect();
      reveal({ clientX: rect.right, clientY: rect.top });
    });
    el.addEventListener('blur', hideTooltip);
  });

  document.querySelectorAll('.bar-svg rect').forEach(function (el) {
    function reveal(evt) {
      showTooltip(evt.clientX, evt.clientY, [
        { value: el.dataset.count + '/' + el.dataset.total, label: 'reports' },
        { value: '', label: el.dataset.label },
      ]);
    }
    el.addEventListener('pointermove', reveal);
    el.addEventListener('pointerenter', reveal);
    el.addEventListener('pointerleave', hideTooltip);
    el.addEventListener('focus', function () {
      var rect = el.getBoundingClientRect();
      reveal({ clientX: rect.right, clientY: rect.top });
    });
    el.addEventListener('blur', hideTooltip);
  });

  var toggle = document.getElementById('theme-toggle');
  toggle.addEventListener('click', function () {
    var root = document.documentElement;
    var current = root.getAttribute('data-theme');
    root.setAttribute('data-theme', current === 'dark' ? 'light' : 'dark');
  });
})();
"""


FINDING_TYPE_LABELS = {"risk": "Risk", "opportunity": "Opportunity", "trend": "Trend"}
DEVELOPMENT_LABELS = {
    "new": "New",
    "increasing": "Increasing",
    "decreasing": "Decreasing",
    "recurring": "Recurring",
    "stable": "Stable",
    "resolved": "Resolved",
    "unclear": "Unclear",
}


def severity_tone(severity):
    return {"high": "critical", "medium": "warning", "low": "good"}.get(
        (severity or "").lower(), "warning"
    )


def render_finding(finding):
    tone = severity_tone(finding.get("severity"))
    kind = FINDING_TYPE_LABELS.get(finding.get("finding_type"), finding.get("finding_type", "Finding"))
    development = DEVELOPMENT_LABELS.get(finding.get("development"), finding.get("development", ""))
    refs = "".join(
        f'<a class="finding-ref" href="#report-{html.escape(ref)}">{html.escape(ref)}</a>'
        for ref in finding.get("supporting_report_ids", [])
    )
    return (
        '<div class="finding">'
        '<div class="finding-head">'
        f'<span class="badge tone-{tone}">{html.escape((finding.get("severity") or "").title())}</span>'
        f'<span class="finding-kind">{html.escape(kind)}</span>'
        f'<span class="finding-topic">{html.escape(finding.get("topic", ""))}</span>'
        f'<span class="finding-dev">{html.escape(development)}</span>'
        "</div>"
        f'<p class="finding-explanation">{html.escape(finding.get("explanation", ""))}</p>'
        f'<div class="finding-refs">{refs}</div>'
        "</div>"
    )


def _metrics_body(result):
    if result is None:
        return ""
    evaluation = result.get("_evaluation")
    if not evaluation:
        return ""

    prompt_tokens = evaluation.get("prompt_tokens")
    completion_tokens = evaluation.get("completion_tokens")
    total_tokens = evaluation.get("total_tokens")
    cost = evaluation.get("estimated_cost_usd")
    invalid_ids = evaluation.get("invalid_report_ids") or []

    stats = [
        ("Latency", f"{evaluation['latency_seconds']:.2f} s"),
        ("Prompt tokens", str(prompt_tokens) if prompt_tokens is not None else "unknown"),
        ("Completion tokens", str(completion_tokens) if completion_tokens is not None else "unknown"),
        ("Total tokens", str(total_tokens) if total_tokens is not None else "unknown"),
        ("Estimated cost", f"${cost:.5f}" if cost is not None else "not configured"),
        (
            "Report reference validity",
            "all cited reports exist" if not invalid_ids else f"{len(invalid_ids)} invalid reference(s)",
        ),
    ]
    rows = "".join(
        f'<div class="metric"><span class="metric-label">{html.escape(label)}</span>'
        f'<span class="metric-value">{html.escape(value)}</span></div>'
        for label, value in stats
    )
    return f'<div class="metrics-grid">{rows}</div>'


def build_metrics_card(result):
    body = _metrics_body(result)
    if not body:
        return ""
    return f'<div class="card"><h2>LLM call metrics</h2>{body}</div>'


STABILITY_LABELS = {
    "product_value": "Product value",
}
STABILITY_TONES = {
    "strengthening": "good",
    "stable": "neutral",
    "weakening": "critical",
    "unclear": "warning",
}


def render_stability(assessments):
    if not assessments:
        return ""
    items = []
    for dimension, label in STABILITY_LABELS.items():
        item = assessments.get(dimension)
        if not item:
            continue
        status = item.get("status", "unclear")
        refs = "".join(
            f'<a class="finding-ref" href="#report-{html.escape(ref)}">{html.escape(ref)}</a>'
            for ref in item.get("supporting_report_ids", [])
        )
        items.append(
            '<div class="stability-item">'
            '<div class="finding-head">'
            f'<span class="stability-label">{html.escape(label)}</span>'
            f'<span class="badge tone-{STABILITY_TONES.get(status, "warning")}">{html.escape(status.title())}</span>'
            "</div>"
            f'<p class="finding-explanation">{html.escape(item.get("rationale", ""))}</p>'
            f'<div class="finding-refs">{refs}</div>'
            "</div>"
        )
    return f'<div class="stability-row">{"".join(items)}</div>' if items else ""


def _findings_body(result):
    if result is None:
        return (
            '<div class="note">LLM analysis unavailable. Set AZURE_OPENAI_ENDPOINT, '
            "AZURE_OPENAI_DEPLOYMENT, and AZURE_OPENAI_API_KEY to enable it.</div>"
        )
    stability = render_stability(result.get("stability_assessments"))
    if result.get("insufficient_evidence") or not result.get("findings"):
        return stability + (
            '<div class="note">The model found insufficient evidence of a meaningful '
            "customer development across the available reports.</div>"
        )
    return stability + "".join(render_finding(f) for f in result["findings"])


def build_findings_card(result):
    return f'<div class="card"><h2>Detected developments</h2>{_findings_body(result)}</div>'


def build_comparison_card(results):
    if not results:
        return ""
    columns = []
    for label, deployment_name, result in results:
        columns.append(
            '<div class="compare-col">'
            f'<h3>{html.escape(label)} '
            f'<span class="compare-deployment">{html.escape(deployment_name)}</span></h3>'
            f'{_findings_body(result)}'
            f'{_metrics_body(result)}'
            "</div>"
        )
    return (
        '<div class="card"><h2>Model comparison</h2>'
        f'<div class="compare-grid">{"".join(columns)}</div></div>'
    )


def _safe_analyze(customer_name, reports, deployment=None):
    try:
        return llm_analysis.analyze_customer(customer_name, reports, FLAG_FIELDS, deployment=deployment)
    except Exception as exc:
        print(f"LLM analysis failed: {exc}")
        return None


def render(reports, customer_name, output_file=None):
    output_file = output_file or OUTPUT_FILE
    snapshot = pick_snapshot(reports)
    tiles = "".join(render_tile(t) for t in build_kpis(reports, snapshot))
    timeline_svg, goal_colors = build_timeline_svg(reports)
    legend = build_legend(goal_colors)
    bar_svg = build_bar_svg(reports)
    table = build_table(reports)
    note = risk_quality_note(reports)
    note_html = f'<div class="note">{html.escape(note)}</div>' if note else ""

    deployment_a = os.environ.get("AZURE_OPENAI_DEPLOYMENT_A")
    deployment_b = os.environ.get("AZURE_OPENAI_DEPLOYMENT_B")

    if deployment_a and deployment_b:
        result_a = _safe_analyze(customer_name, reports, deployment=deployment_a)
        result_b = _safe_analyze(customer_name, reports, deployment=deployment_b)
        findings_section = build_comparison_card(
            [("Model A", deployment_a, result_a), ("Model B", deployment_b, result_b)]
        )
    else:
        findings_result = _safe_analyze(customer_name, reports)
        findings_section = build_findings_card(findings_result) + build_metrics_card(findings_result)

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{html.escape(customer_name)} \u2013 customer development report</title>
<style>{STYLE}</style>
</head>
<body>
<div class="viz-page">
  <div style="display:flex; justify-content:space-between; align-items:flex-start;">
    <div>
      <h1>{html.escape(customer_name)} \u2013 customer development report</h1>
      <p class="subtitle">Visit reports, risk and signal tracking (prototype, static export)</p>
    </div>
  </div>

  {note_html}

  <div class="kpi-row">{tiles}</div>

  {findings_section}

  <div class="card">
    <h2>Visit timeline</h2>
    {timeline_svg}
    {legend}
  </div>

  <div class="card card-compact">
    <h2>Signal frequency across visit reports</h2>
    {bar_svg}
  </div>

  <div class="card">
    <h2>All visit reports</h2>
    {table}
  </div>
</div>
<div id="tooltip"></div>
<script>{SCRIPT}</script>
</body>
</html>
"""
    output_file.write_text(doc, encoding="utf-8")


def _slugify(name):
    return "".join(c if c.isalnum() else "_" for c in name.lower()).strip("_") or "customer"


def main():
    parser = argparse.ArgumentParser(description="Build a customer development dashboard.")
    parser.add_argument(
        "--data-file", type=Path, default=DATA_FILE,
        help="Path to the exported search results JSON (default: testdata.txt).",
    )
    parser.add_argument("--customer", help="Customer name (or substring) to filter to.")
    parser.add_argument(
        "--list-customers", action="store_true",
        help="List customers found in --data-file, with report counts, and exit.",
    )
    args = parser.parse_args()

    reports = load_reports(args.data_file)
    customers = list_customers(reports)

    if args.list_customers:
        for name, count in customers:
            print(f"{count:>5}  {name}")
        return

    if args.customer:
        try:
            reports = select_customer(reports, args.customer)
        except ValueError as exc:
            raise SystemExit(str(exc))
        customer_name = reports[0]["customer"]
    elif len(customers) == 1:
        customer_name = customers[0][0]
    else:
        raise SystemExit(
            f"{len(customers)} customers found in {args.data_file}. "
            'Pass --customer "NAME" to pick one, or --list-customers to see all.'
        )

    if len(customers) == 1:
        output_file = OUTPUT_FILE
    else:
        output_file = Path(__file__).parent / f"customer_report_{_slugify(customer_name)}.html"

    render(reports, customer_name, output_file)
    print(f"Wrote {output_file} ({len(reports)} visit reports for {customer_name})")


if __name__ == "__main__":
    main()