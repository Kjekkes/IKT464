"""Technical-support usage per customer, from the AI tags only (no language model call).

    python support_usage.py --data-file dev_sample.json --customer "CUSTOMER NAME" --out-dir evaluation/runs_dev
    python support_usage.py --data-file uk_foundry_dataset.json --out-dir evaluation/runs   (frozen sample)

For each customer, over its dated visit reports:
  share        share of reports tagged "Technical advice given" (llm_advice_sol_techn)
  level        none (no tagged report), low (share < 0.10), medium (< 0.30), high (>= 0.30)
  trend        share in the later half of the reports minus the earlier half (by report count):
               increasing / decreasing if the change is >= 0.10 in either direction, else stable
  periods      the same share per half-year period
  related      shares for the supporting tags llm_cust_techn_info and llm_trials
Writes <out-dir>/support_usage.json and prints a table. The tags are LLM-generated and not
validated, and visit reports do not record support calls or e-mails, so the measure shows how
often technical advice appears in visits, not total support consumption.
"""

import argparse
import json
import sys

import customer_report as cr
import llm_analysis as la
import run_evaluation as ev
import sample_customers as sc

PRIMARY_TAG = "llm_advice_sol_techn"
RELATED_TAGS = ("llm_cust_techn_info", "llm_trials")
LOW_BELOW = 0.10
HIGH_FROM = 0.30
TREND_DELTA = 0.10


def share(reports, tag):
    return sum(1 for r in reports if r["flags"][tag]) / len(reports) if reports else None


def level_of(value):
    if value == 0:
        return "none"
    return "low" if value < LOW_BELOW else "medium" if value < HIGH_FROM else "high"


def support_usage(reports):
    reports = sorted(reports, key=lambda r: (r["date"], r["key"]))
    mid = len(reports) // 2
    earlier, later = reports[:mid], reports[mid:]
    overall = share(reports, PRIMARY_TAG)
    delta = share(later, PRIMARY_TAG) - share(earlier, PRIMARY_TAG)
    trend = "increasing" if delta >= TREND_DELTA else "decreasing" if delta <= -TREND_DELTA else "stable"
    periods = {}
    for r in reports:
        periods.setdefault(la._period_label(r["date"]), []).append(r)
    return {
        "reports": len(reports),
        "advice_reports": sum(1 for r in reports if r["flags"][PRIMARY_TAG]),
        "share": overall,
        "level": level_of(overall),
        "share_earlier_half": share(earlier, PRIMARY_TAG),
        "share_later_half": share(later, PRIMARY_TAG),
        "trend": trend,
        "periods": {p: {"reports": len(rs), "share": share(rs, PRIMARY_TAG)} for p, rs in sorted(periods.items())},
        "related": {tag: share(reports, tag) for tag in RELATED_TAGS},
    }


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-file", type=ev.Path, required=True)
    parser.add_argument("--eval-set", type=ev.Path, default=ev.DEFAULT_EVAL_SET)
    parser.add_argument("--customer", action="append", default=[], metavar="NAME")
    parser.add_argument("--allow-data-mismatch", action="store_true")
    parser.add_argument("--record-types", nargs="+", default=sc.DEFAULT_RECORD_TYPES, metavar="TYPE")
    parser.add_argument("--out-dir", type=ev.Path, default=ev.DEFAULT_OUT_DIR)
    args = parser.parse_args()

    customers = ev.select_customers(args, cr.load_reports(args.data_file))
    rows = []
    for c in customers:
        row = support_usage(c["reports"])
        row.update({"customer": c["customer"], "slug": c["slug"], "stratum": c["stratum"]})
        rows.append(row)
    levels = {lv: sum(1 for r in rows if r["level"] == lv) for lv in ("none", "low", "medium", "high")}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = {
        "tag": PRIMARY_TAG,
        "thresholds": {"low_below": LOW_BELOW, "high_from": HIGH_FROM, "trend_delta": TREND_DELTA},
        "level_counts": levels,
        "customers": rows,
    }
    (args.out_dir / "support_usage.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"{'customer':<42}{'reports':>8}{'advice':>8}{'share':>8}{'level':>8}{'trend':>12}")
    for r in sorted(rows, key=lambda r: -r["share"]):
        print(f"{r['customer'][:40]:<42}{r['reports']:>8}{r['advice_reports']:>8}{r['share']:>8.2f}{r['level']:>8}{r['trend']:>12}")
    print("\nLevels: " + ", ".join(f"{k} {v}" for k, v in levels.items()))
    print(f"Wrote {args.out_dir / 'support_usage.json'}")


if __name__ == "__main__":
    main()
