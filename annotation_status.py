"""Progress and consistency check of annotation files.

    python annotation_status.py                          (evaluation/annotation)
    python annotation_status.py evaluation/pilot
    python annotation_status.py evaluation/annotation_second

For every <slug>.json next to its <slug>.md reading view, prints whether it is not started,
in progress or complete (as score_runs.py counts it), the number of findings, the
product_value status and the minutes spent, and lists problems: values outside the
allowed lists, cited report IDs that are not in the reading view, developments that need
two points in time but cite reports from a single half-year, 'new' findings that cite
reports before the most recent half-year, and product-value statuses other than unclear
that cite fewer than two half-years.
"""

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path

import llm_analysis
import sample_customers as sc
import score_runs as sr

BASE = Path(__file__).parent
HEADING = re.compile(r"^## \d+\. (\S+) \([^,]+, (\d{4}-\d{2}-\d{2})\)", re.M)
TWO_POINT_DEVELOPMENTS = {"increasing", "decreasing", "recurring", "stable", "resolved"}


def report_periods(md_file):
    if not md_file.exists():
        return {}
    return {
        key: llm_analysis._period_label(dt.datetime.fromisoformat(day))
        for key, day in HEADING.findall(md_file.read_text(encoding="utf-8"))
    }


def check(data, periods):
    problems = []

    def cited(ids, where):
        unknown = [i for i in ids if i not in periods]
        if unknown:
            problems.append(f"{where}: unknown report IDs {unknown}")

    def allowed(value, values, where):
        if value and value not in values:
            problems.append(f"{where}: '{value}' is not one of {values}")

    if data.get("reviewed_on"):
        try:
            dt.date.fromisoformat(data["reviewed_on"])
        except ValueError:
            problems.append("reviewed_on is not YYYY-MM-DD")
    if data.get("minutes_spent") is not None and not isinstance(data["minutes_spent"], (int, float)):
        problems.append("minutes_spent is not a number")
    findings = data.get("findings") or []
    if data.get("no_meaningful_development") and findings:
        problems.append("no_meaningful_development is true but findings are recorded")
    for n, f in enumerate(findings, 1):
        where = f"finding {n}"
        missing = [k for k in ("finding_type", "category", "development", "severity", "explanation") if not f.get(k)]
        if missing:
            problems.append(f"{where}: empty {missing}")
        allowed(f.get("finding_type"), ["risk", "opportunity", "trend"], where)
        allowed(f.get("category"), llm_analysis.FINDING_CATEGORIES, where)
        allowed(f.get("development"), llm_analysis.DEVELOPMENTS, where)
        allowed(f.get("severity"), ["low", "medium", "high"], where)
        ids = f.get("supporting_report_ids") or []
        if not ids:
            problems.append(f"{where}: no supporting_report_ids")
        cited(ids, where)
        if f.get("development") in TWO_POINT_DEVELOPMENTS and len({periods[i] for i in ids if i in periods}) < 2:
            problems.append(f"{where}: '{f['development']}' needs reports from two or more half-years")
        if f.get("development") == "new" and periods and any(
            periods[i] != max(periods.values()) for i in ids if i in periods
        ):
            problems.append(f"{where}: 'new' cites reports before the most recent half-year ({max(periods.values())})")
    for d in sr.DIMS:
        s = (data.get("stability_assessments") or {}).get(d) or {}
        allowed(s.get("status"), llm_analysis.STABILITY_STATUSES, d)
        if s.get("status") and s["status"] != "unclear" and not s.get("supporting_report_ids"):
            problems.append(f"{d}: no supporting_report_ids")
        if s.get("status") and not s.get("rationale"):
            problems.append(f"{d}: empty rationale")
        cited(s.get("supporting_report_ids") or [], d)
        ids = s.get("supporting_report_ids") or []
        if s.get("status") in ("strengthening", "stable", "weakening") and len({periods[i] for i in ids if i in periods}) < 2:
            problems.append(f"{d}: '{s['status']}' needs supporting reports from two or more half-years")
    return problems


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folder", type=Path, nargs="?", default=BASE / "evaluation" / "annotation")
    args = parser.parse_args()

    files = sorted(args.folder.glob("*.json"))
    if not files:
        raise SystemExit(f"No annotation files in {args.folder}.")
    refs, _ = sr.load_references(args.folder, {p.stem for p in files})
    counts = {"complete": 0, "in progress": 0, "not started": 0}
    minutes = 0
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        blank = sc.annotation_template(data.get("customer", ""), data.get("stratum", ""))
        state = "complete" if path.stem in refs else ("not started" if data == blank else "in progress")
        counts[state] += 1
        if isinstance(data.get("minutes_spent"), (int, float)):
            minutes += data["minutes_spent"]
        status = ((data.get("stability_assessments") or {}).get("product_value") or {}).get("status") or "-"
        n = "none" if data.get("no_meaningful_development") else len(data.get("findings") or [])
        print(f"{data.get('customer', path.stem)} [{data.get('stratum', '')}]: {state}; findings {n}; "
              f"product_value {status}; minutes {data.get('minutes_spent') or '-'}")
        for p in check(data, report_periods(path.with_suffix(".md"))):
            print(f"    - {p}")
    print(f"\n{counts['complete']} complete, {counts['in progress']} in progress, "
          f"{counts['not started']} not started; {minutes} minutes recorded.")


if __name__ == "__main__":
    main()
