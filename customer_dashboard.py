"""Business view of the AI findings: one tab per customer, with the product-value status,
the findings and the reports they cite.

    python customer_dashboard.py --runs-dir evaluation/runs_dev_v2
    python customer_dashboard.py --runs-dir evaluation/runs --deployment gpt-6.1-sol --mode combined

Reads the result files written by run_evaluation.py (one deployment, input mode and repeat)
and the report text from the data file the runs used. Writes a single static HTML file,
<runs-dir>/customer_dashboard.html by default, with no external resources. The file holds
confidential report text and must stay on Elkem systems.

The customers in the second annotation round (evaluation/second_reviewer.json) are left out
until that round is complete, so that it stays blind; --allow-unblinded includes them anyway.
"""

import argparse
import datetime as dt
import json
import sys
from collections import Counter
from pathlib import Path

import customer_report as cr
import llm_analysis as la
import score_runs as sr

BASE = Path(__file__).parent
EVAL_DIR = BASE / "evaluation"
LEGACY_STATUS = {"eroding": "weakening"}


def hidden_customers(allow):
    """Customers in the second annotation round, hidden until that round is complete."""
    selection = EVAL_DIR / "second_reviewer.json"
    if allow or not selection.exists():
        return set()
    chosen = json.loads(selection.read_text(encoding="utf-8"))["customers"]
    refs, _ = sr.load_references(EVAL_DIR / "annotation_second", {c["slug"] for c in chosen})
    if len(refs) == len(chosen):
        return set()
    return {c["customer"] for c in chosen}


def load_runs(runs_dir, deployment, mode, repeat, wanted):
    runs = {}
    for path in sorted(runs_dir.glob(f"*__{deployment}__{mode}__r{repeat:02d}.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("status") != "ok":
            continue
        name = record["job"]["customer"]
        if wanted and not any(w.lower() in name.lower() for w in wanted):
            continue
        runs[name] = record
    return runs


def default_data_file(runs_dir):
    manifest = runs_dir / "manifest.json"
    if manifest.exists():
        invocations = json.loads(manifest.read_text(encoding="utf-8")).get("invocations", [])
        if invocations and invocations[-1].get("data_file"):
            return BASE / invocations[-1]["data_file"]
    return BASE / "uk_foundry_dataset.json"


def customer_payload(record, reports_by_key):
    job, out = record["job"], record["findings"]
    reports = []
    for key in job["report_keys"]:
        r = reports_by_key.get(key)
        if not r or not r["date"]:
            continue
        reports.append({
            "id": key,
            "date": r["date"].date().isoformat(),
            "period": la._period_label(r["date"]),
            "type": la.RECORD_TYPE_LABELS.get(r["record_type"], r["record_type"]),
            "url": r.get("url") or job.get("report_links", {}).get(key, ""),
            "text": r["text"],
        })
    reports.sort(key=lambda r: (r["date"], r["id"]))
    pv = dict(out["stability_assessments"]["product_value"])
    pv["status"] = LEGACY_STATUS.get(pv["status"], pv["status"])
    return {
        "customer": job["customer"],
        "types": dict(Counter(r["type"] for r in reports)),
        "first": reports[0]["period"] if reports else "",
        "last": reports[-1]["period"] if reports else "",
        "insufficient": bool(out.get("insufficient_evidence")),
        "product_value": pv,
        "findings": out["findings"],
        "reports": reports,
    }


def demo_payload():
    """Fictional customers and reports for screenshots; no real customer data."""
    texts = {
        "VIS000101": "Quarterly visit. Customer runs two moulding lines at full capacity and is satisfied with delivery reliability. Asked for a trial of a new inoculant for thin-walled castings.",
        "VIS000102": "Trial planned for next month. Customer mentioned that a competitor has offered a similar product and asked for a review of the commercial terms.",
        "VIS000103": "Trial results good: fewer shrinkage defects. Customer will extend the trial to a second line. Repeated the request for a review of terms.",
        "CAS000104": "Case: late delivery of one order; customer had to adjust production. Resolved with a replacement delivery.",
        "VIS000105": "Customer qualified the competing product for one line and will split supply between two suppliers from next quarter.",
        "VIS000106": "Customer plans a new casting programme for a large OEM and asked for technical support on process settings.",
    }
    dates = ["2024-02-14", "2024-09-03", "2025-03-11", "2025-05-20", "2025-10-07", "2026-02-18"]
    reports = []
    for (key, text), date in zip(texts.items(), dates):
        d = dt.datetime.fromisoformat(date)
        reports.append({"id": key, "date": date, "period": la._period_label(d),
                        "type": "case" if key.startswith("CAS") else "visit report", "url": "", "text": text})
    findings = [
        {"finding_type": "risk", "category": "competitor_intelligence", "topic": "Competing product qualified and supply to be split",
         "development": "increasing", "severity": "high",
         "explanation": "In 2024-H2 the customer mentioned a competing offer and asked for a review of terms, repeated the request in 2025-H1, and in 2025-H2 qualified the competing product for one line and decided to split supply.",
         "supporting_report_ids": ["VIS000102", "VIS000103", "VIS000105"]},
        {"finding_type": "opportunity", "category": "business_opportunity", "topic": "Inoculant trial extended to a second line",
         "development": "increasing", "severity": "medium",
         "explanation": "A trial requested in 2024-H1 gave fewer shrinkage defects in 2025-H1, and the customer extended it to a second line.",
         "supporting_report_ids": ["VIS000101", "VIS000103"]},
        {"finding_type": "opportunity", "category": "business_opportunity", "topic": "New casting programme for a large OEM",
         "development": "new", "severity": "medium",
         "explanation": "In 2026-H1 the customer announced a new casting programme and asked for technical support on process settings.",
         "supporting_report_ids": ["VIS000106"]},
        {"finding_type": "risk", "category": "complaint", "topic": "Late delivery of one order",
         "development": "unclear", "severity": "low",
         "explanation": "One late delivery in 2025-H1 was resolved with a replacement; no later report mentions delivery problems.",
         "supporting_report_ids": ["CAS000104"]},
    ]
    pv = {"status": "weakening",
          "rationale": "From 2024-H2 the customer repeatedly asked for a review of terms with reference to a competing offer, and in 2025-H2 it qualified the competing product and decided to split supply. Positive trial results do not outweigh the move of part of the volume to a competitor.",
          "supporting_report_ids": ["VIS000102", "VIS000103", "VIS000105"]}
    main = {"customer": "Customer A", "types": {"visit report": 5, "case": 1},
            "first": reports[0]["period"], "last": reports[-1]["period"], "insufficient": False,
            "product_value": pv, "findings": findings, "reports": reports}
    others = []
    for name, status, n in [("Customer B", "stable", 3), ("Customer C", "strengthening", 5), ("Customer D", "unclear", 2), ("Customer E", "weakening", 4)]:
        others.append({**main, "customer": name, "product_value": {**pv, "status": status}, "findings": findings[:n]})
    return [main] + others


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs-dir", type=Path, default=EVAL_DIR / "runs")
    parser.add_argument("--data-file", type=Path, help="Default: the data file in the runs' manifest.json.")
    parser.add_argument("--deployment", default="gpt-6.1-sol")
    parser.add_argument("--mode", default="combined", choices=["combined", "metadata", "text"])
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--customer", action="append", default=[], metavar="NAME", help="Substring filter (repeatable).")
    parser.add_argument("--out", type=Path, help="Default: <runs-dir>/customer_dashboard.html")
    parser.add_argument("--allow-unblinded", action="store_true", help="Include the second-round customers.")
    parser.add_argument("--demo", action="store_true", help="Fictional example data for screenshots.")
    args = parser.parse_args()

    if args.demo:
        write_html(demo_payload(), {"model": "gpt-6.1-sol", "mode": "combined"}, args.out or BASE / "figures" / "customer_dashboard_demo.html")
        return

    runs = load_runs(args.runs_dir, args.deployment, args.mode, args.repeat, args.customer)
    if not runs:
        raise SystemExit(f"No ok runs for {args.deployment} / {args.mode} / repeat {args.repeat} in {args.runs_dir}.")
    hidden = hidden_customers(args.allow_unblinded) & set(runs)
    for name in hidden:
        del runs[name]
    if hidden:
        print(f"Left out until the second annotation round is complete: {len(hidden)} customers")
    if not runs:
        raise SystemExit("No customers left to show.")

    data_file = args.data_file or default_data_file(args.runs_dir)
    reports_by_key = {r["key"]: r for r in cr.load_reports(data_file)}
    customers = [customer_payload(runs[name], reports_by_key) for name in sorted(runs)]
    out = args.out or args.runs_dir / "customer_dashboard.html"
    write_html(customers, {"model": args.deployment, "mode": args.mode}, out)
    print(f"{len(customers)} customers ({args.deployment} / {args.mode} / repeat {args.repeat}) -> {out}")


def write_html(customers, meta, out):
    meta = {**meta, "generated": dt.date.today().isoformat(),
            "categories": {c: c.replace("_", " ").capitalize() for c in la.FINDING_CATEGORIES}}
    payload = json.dumps({"meta": meta, "customers": customers}, ensure_ascii=False).replace("</", "<\\/")
    html = (BASE / "customer_dashboard_template.html").read_text(encoding="utf-8").replace("__DATA__", payload)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
