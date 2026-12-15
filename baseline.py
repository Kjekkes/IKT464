"""Rule-based baseline B0 (report Section 4.8): no language model, only tags and sentiment.

    python baseline.py --data-file dev_sample.json --out-dir evaluation/runs_dev --customer "CUSTOMER NAME"
    python baseline.py --data-file uk_foundry_dataset.json --out-dir evaluation/runs   (frozen sample)

Writes one result file per customer in the same format as run_evaluation.py, with
deployment "baseline-b0" and mode "rules", so score_runs.py treats it like any system.
The "always unclear" stability reference needs no files; score_runs.py computes it.

Rules, as written in the report:
  Detection    a finding per tag that is true in >= 2 reports (sentiment: >= 2 negative reports)
  Development  reports split into an earlier and a later half (by report count):
               new if all tagged reports are in the most recent half-year period,
               unclear if they are all in one earlier period (one point in time),
               increasing / decreasing if the later half has more / fewer tagged reports,
               recurring otherwise
  Stability    shares of reports with a negative signal (complaint, sales loss, competitor
               intelligence, pain point, negative sentiment) and with positive sentiment,
               compared between the halves; unclear if either half has < 2 reports.
               weakening      negative share rises >= 0.2, or positive share falls >= 0.2
                              with negative reports in the later half; and neither the
                              positive share rises nor the negative share falls >= 0.2
               strengthening  the mirror image
               stable         neither share changes by >= 0.2 and positive reports
                              outnumber negative reports in both halves
               unclear        otherwise (mixed or no positive evidence), or when the cited
                              reports cover fewer than two half-year periods (prompt rule 11)
               Stability needs positive evidence; an unchanged share alone gives unclear.
               This is the product_value status.
Choices the report leaves open: tags map to schema categories as in TAG_RULES, and severity
is high / medium / low for a tagged share of >= 0.5 / >= 0.2 / below.
"""

import argparse
import datetime as dt
import json
import sys

import customer_report as cr
import llm_analysis as la
import run_evaluation as ev
import sample_customers as sc

DEPLOYMENT = "baseline-b0"
MODE = "rules"
MIN_TAGGED = 2
MIN_HALF = 2
SHARE_DELTA = 0.2
MIN_PERIODS = 2

# (tag field, finding_type, category)
TAG_RULES = [
    ("llm_business_opp", "opportunity", "business_opportunity"),
    ("llm_pain_points", "risk", "complaint"),
    ("llm_trials", "trend", "customer_technical_information"),
    ("llm_market_int", "trend", "market_intelligence"),
    ("llm_competitor_int", "risk", "competitor_intelligence"),
    ("llm_cust_techn_info", "trend", "customer_technical_information"),
    ("llm_advice_sol_techn", "trend", "customer_technical_information"),
    ("llm_complaints_elkem", "risk", "complaint"),
    ("llm_sales_loss", "risk", "sales_loss"),
]
NEGATIVE_TAGS = ("llm_complaints_elkem", "llm_sales_loss", "llm_competitor_int", "llm_pain_points")
LABELS = dict(cr.FLAG_FIELDS)


def split_halves(reports):
    mid = len(reports) // 2
    return reports[:mid], reports[mid:]


def is_negative(report):
    return report["sentiment"] == "negative" or any(report["flags"][t] for t in NEGATIVE_TAGS)


def is_positive(report):
    return report["sentiment"] == "positive"


def share(reports, test):
    return sum(1 for r in reports if test(r)) / len(reports)


def development(tagged, earlier_keys, last_period):
    periods = {la._period_label(r["date"]) for r in tagged}
    if periods == {last_period}:
        return "new"
    if len(periods) < 2:
        return "unclear"
    in_earlier = sum(1 for r in tagged if r["key"] in earlier_keys)
    in_later = len(tagged) - in_earlier
    if in_later > in_earlier:
        return "increasing"
    if in_later < in_earlier:
        return "decreasing"
    return "recurring"


def severity(share):
    return "high" if share >= 0.5 else "medium" if share >= 0.2 else "low"


def make_finding(topic, finding_type, category, tagged, reports, earlier_keys, last_period):
    share = len(tagged) / len(reports)
    in_earlier = sum(1 for r in tagged if r["key"] in earlier_keys)
    return {
        "finding_type": finding_type,
        "category": category,
        "topic": topic,
        "development": development(tagged, earlier_keys, last_period),
        "severity": severity(share),
        "explanation": (
            f"{topic} is flagged in {len(tagged)} of {len(reports)} reports "
            f"({in_earlier} in the earlier half, {len(tagged) - in_earlier} in the later half)."
        ),
        "supporting_report_ids": [r["key"] for r in tagged],
    }


def moved(d_main, d_other, other_in_later):
    """d_main rises (or d_other falls with such reports still in the later half),
    and there is no clear movement the other way."""
    if d_main <= -SHARE_DELTA or d_other >= SHARE_DELTA:
        return False
    return d_main >= SHARE_DELTA or (d_other <= -SHARE_DELTA and other_in_later)


def stability(reports):
    earlier, later = split_halves(reports)
    if len(earlier) < MIN_HALF or len(later) < MIN_HALF:
        return {
            "status": "unclear",
            "rationale": "Fewer than two reports in one half of the sequence.",
            "supporting_report_ids": [],
        }
    neg_e, neg_l = share(earlier, is_negative), share(later, is_negative)
    pos_e, pos_l = share(earlier, is_positive), share(later, is_positive)
    d_neg, d_pos = neg_l - neg_e, pos_l - pos_e
    rationale = (
        f"Share of reports with a negative signal: {neg_e:.2f} earlier half, {neg_l:.2f} later half; "
        f"with positive sentiment: {pos_e:.2f} earlier, {pos_l:.2f} later."
    )
    if moved(d_neg, d_pos, any(is_negative(r) for r in later)):
        status, cited = "weakening", [r for r in later if is_negative(r)]
    elif moved(d_pos, d_neg, any(is_positive(r) for r in later)):
        status, cited = "strengthening", [r for r in later if is_positive(r)]
    elif (
        abs(d_neg) < SHARE_DELTA
        and abs(d_pos) < SHARE_DELTA
        and all(sum(map(is_positive, half)) > sum(map(is_negative, half)) for half in (earlier, later))
    ):
        status, cited = "stable", [r for r in reports if is_positive(r)]
    else:
        return {
            "status": "unclear",
            "rationale": rationale + " Mixed signals, or no positive evidence of stability.",
            "supporting_report_ids": [],
        }
    if len({la._period_label(r["date"]) for r in cited}) < MIN_PERIODS:
        return {
            "status": "unclear",
            "rationale": rationale + f" The evidence for {status} covers fewer than two half-year periods.",
            "supporting_report_ids": [],
        }
    return {"status": status, "rationale": rationale, "supporting_report_ids": [r["key"] for r in cited]}


def baseline_analysis(reports):
    reports = sorted(reports, key=lambda r: (r["date"], r["key"]))
    earlier, _ = split_halves(reports)
    earlier_keys = {r["key"] for r in earlier}
    last_period = la._period_label(reports[-1]["date"])

    findings = []
    for field, finding_type, category in TAG_RULES:
        tagged = [r for r in reports if r["flags"][field]]
        if len(tagged) >= MIN_TAGGED:
            findings.append(
                make_finding(LABELS[field], finding_type, category, tagged, reports, earlier_keys, last_period)
            )
    negative = [r for r in reports if r["sentiment"] == "negative"]
    if len(negative) >= MIN_TAGGED:
        findings.append(
            make_finding("Negative sentiment", "risk", "sentiment", negative, reports, earlier_keys, last_period)
        )

    one = stability(reports)
    return {
        "insufficient_evidence": not findings,
        "stability_assessments": {dim: dict(one) for dim in la.STABILITY_DIMENSIONS},
        "findings": findings,
    }


def write_result(out_dir, customer):
    reports = customer["reports"]
    findings = baseline_analysis(reports)
    cited = [
        rid
        for f in findings["findings"]
        for rid in f["supporting_report_ids"]
    ] + [
        rid
        for a in findings["stability_assessments"].values()
        for rid in a["supporting_report_ids"]
    ]
    job_id = f"{customer['slug']}__{DEPLOYMENT}__{MODE}__r01"
    record = {
        "job": {
            "id": job_id,
            "customer": customer["customer"],
            "slug": customer["slug"],
            "stratum": customer["stratum"],
            "deployment": DEPLOYMENT,
            "mode": MODE,
            "repeat": 1,
            "report_keys": [r["key"] for r in reports],
            "report_links": {r["key"]: r["url"] for r in reports},
            "report_periods": {r["key"]: la._period_label(r["date"]) for r in reports},
        },
        "status": "ok",
        "started": dt.datetime.now().isoformat(timespec="seconds"),
        "attempts": 0,
        "meta": {
            "deployment": DEPLOYMENT,
            "mode": MODE,
            "model": None,
            "rules": {"min_tagged": MIN_TAGGED, "min_half": MIN_HALF, "share_delta": SHARE_DELTA,
                      "min_periods": MIN_PERIODS},
            "n_reports": len(reports),
        },
        "evaluation": {
            "latency_seconds": 0.0,
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "estimated_cost_usd": None,
            "cited_report_ids": len(cited),
            "invalid_report_ids": [],
        },
        "findings": findings,
    }
    (out_dir / f"{job_id}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return record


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
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for c in customers:
        record = write_result(args.out_dir, c)
        s = record["findings"]["stability_assessments"]["product_value"]["status"]
        print(f"{record['job']['id']}: {len(record['findings']['findings'])} findings, stability {s}")


if __name__ == "__main__":
    main()