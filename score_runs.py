"""Score evaluation runs: operational metrics, system agreement, quality against the
manual reference, LaTeX tables and a blind grounding-review sheet.

    python score_runs.py --runs-dir evaluation/runs_dev --data-file dev_sample.json

Reads every <customer>__<deployment>__<mode>__rNN.json in --runs-dir (LLM runs and the
baseline from baseline.py). Quality metrics need completed annotation files
(evaluation/annotation/<slug>.json); without them only operational metrics, agreement
between systems and the review sheet are produced.

Quality, per system (micro-averaged over customers, then mean and sd over repeats):
  precision / recall / F1   a model finding matches a reference finding when finding_type
                            and category are equal and they cite at least one shared report;
                            matching is one-to-one, largest overlap first
  F1 (type+category)        sensitivity analysis: the same without the shared-report condition
  development accuracy      among matched findings, share with the same development value
  stability accuracy        share of customers with the same product_value status
  stability macro-F1        mean F1 over the status classes in the reference or the output
  stable when unclear       share of "stable" outputs whose reference status is unclear
  single-period evidence    share of non-unclear outputs whose cited reports cover fewer than
                            two half-year periods (prompt rule 11); needs report periods from
                            the run files or --data-file
  abstention rate           on customers whose reference has no meaningful development, share
                            of runs with insufficient_evidence; false abstention is the same on
                            the other customers (both also as 2x2 counts over all repeats)
"always unclear" is a stability reference that predicts unclear for everything.
Annotation time: total and mean minutes per stratum, from the optional minutes_spent field.
Paired comparisons: for systems that share a deployment or an input mode, and for every
system against the baseline, the difference in F1 and stability accuracy with a 95%
bootstrap interval over customers (repeats pooled per customer).
Grounding: once grounding_review.csv has judgements, it is not overwritten (unless
--overwrite-review); the share supported (strict) and supported or partly supported
(lenient) is reported per system with Wilson 95% intervals.

Outputs in --out-dir (default <runs-dir>/scores):
  summary.json, tables.tex
  grounding_review.csv       shuffled findings and stability assessments with Salesforce links,
                             no model names, for the manual grounding check; --per-condition N
                             draws N random items per system (deployment and mode)
  grounding_review_key.csv   item_id -> run and system (keep away from the reviewer)
"""

import argparse
import csv
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).parent
DIMS = ["product_value"]
BASELINE = "baseline-b0"
STATUSES = ["strengthening", "stable", "weakening", "unclear"]
JUDGEMENT_COLUMN = "supported (yes/partly/no)"


def system_of(rec):
    j = rec["job"]
    return f"{j['deployment']} / {j['mode']}"


def load_runs(runs_dir):
    runs = []
    for path in sorted(runs_dir.glob("*__r[0-9][0-9].json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        if rec.get("status") == "ok":
            runs.append(rec)
    return runs


def load_references(annotation_dir, slugs):
    refs, incomplete = {}, []
    if not annotation_dir.exists():
        return refs, incomplete
    for path in sorted(annotation_dir.glob("*.json")):
        if path.stem not in slugs:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        stab = data.get("stability_assessments") or {}
        done = (
            data.get("reviewer")
            and all((stab.get(d) or {}).get("status") for d in DIMS)
            and (data.get("findings") or data.get("no_meaningful_development"))
        )
        if done:
            refs[path.stem] = data
        else:
            incomplete.append(path.stem)
    return refs, incomplete


def annotation_time(refs):
    """Minutes spent on the reference annotation, overall and per stratum."""
    by_stratum = defaultdict(list)
    for ref in refs.values():
        m = ref.get("minutes_spent")
        if isinstance(m, (int, float)) and m > 0:
            by_stratum[ref.get("stratum") or "unknown"].append(m)
    every = [m for v in by_stratum.values() for m in v]
    if not every:
        return {}
    return {
        "customers": len(every),
        "total_minutes": sum(every),
        "mean_minutes": statistics.mean(every),
        "by_stratum": {s: {"customers": len(v), "mean_minutes": statistics.mean(v)} for s, v in sorted(by_stratum.items())},
    }


def mean_or_none(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def operational(recs):
    ev = [r["evaluation"] for r in recs]
    cited = sum(e.get("cited_report_ids") or 0 for e in ev)
    invalid = sum(len(e.get("invalid_report_ids") or []) for e in ev)
    costs = [e["estimated_cost_usd"] for e in ev if e.get("estimated_cost_usd") is not None]
    return {
        "runs": len(recs),
        "prompt_tokens": mean_or_none(e.get("prompt_tokens") for e in ev),
        "completion_tokens": mean_or_none(e.get("completion_tokens") for e in ev),
        "latency_seconds": mean_or_none(e.get("latency_seconds") for e in ev),
        "cost_usd_per_run": mean_or_none(costs),
        "findings": statistics.mean(len(r["findings"]["findings"]) for r in recs),
        "cited_ids": cited,
        "invalid_ids": invalid,
        "invalid_id_rate": invalid / cited if cited else None,
        "runs_with_invalid": sum(1 for e in ev if e.get("invalid_report_ids")),
    }


def match_findings(pred, ref, require_overlap=True):
    """One-to-one matching, largest evidence overlap first. Returns (tp, fp, fn, dev_ok)."""
    pairs = []
    for i, p in enumerate(pred):
        for j, r in enumerate(ref):
            if (p["finding_type"], p["category"]) != (r["finding_type"], r["category"]):
                continue
            overlap = len(set(p.get("supporting_report_ids") or []) & set(r.get("supporting_report_ids") or []))
            if overlap or not require_overlap:
                pairs.append((-overlap, i, j))
    pairs.sort()
    used_p, used_r = set(), set()
    tp = dev_ok = 0
    for _, i, j in pairs:
        if i in used_p or j in used_r:
            continue
        used_p.add(i)
        used_r.add(j)
        tp += 1
        dev_ok += pred[i].get("development") == ref[j].get("development")
    return tp, len(pred) - tp, len(ref) - tp, dev_ok


def ratio(a, b):
    return a / b if b else None


def macro_f1(pairs):
    """Mean per-class F1 over the classes in either column of (reference, output) pairs."""
    labels = {x for pair in pairs for x in pair}
    if not labels:
        return None
    scores = []
    for label in labels:
        tp = sum(1 for r, p in pairs if r == label and p == label)
        fp = sum(1 for r, p in pairs if r != label and p == label)
        fn = sum(1 for r, p in pairs if r == label and p != label)
        scores.append(2 * tp / (2 * tp + fp + fn))
    return statistics.mean(scores)


def report_periods(recs, data_file):
    """Report ID -> half-year period, from the run files or else the data file."""
    periods = {}
    for r in recs:
        periods.update(r["job"].get("report_periods") or {})
    if data_file and any(k not in periods for r in recs for k in r["job"]["report_keys"]):
        import customer_report as cr
        import llm_analysis as la

        periods.update({r["key"]: la._period_label(r["date"]) for r in cr.load_reports(data_file) if r["date"]})
    return periods


def single_period(assessment, periods, input_keys):
    """True if an assessment cites reports from fewer than two half-years (identifiers not in
    the input are ignored); None if the periods of the input reports are unknown."""
    if any(k not in periods for k in input_keys):
        return None
    ids = set(assessment.get("supporting_report_ids") or []) & set(input_keys)
    return len({periods[i] for i in ids}) < 2


def quality(recs, refs, periods=None):
    periods = periods or {}
    by_repeat = defaultdict(list)
    for r in recs:
        if r["job"]["slug"] in refs:
            by_repeat[r["job"]["repeat"]].append(r)
    rows = []
    for _, group in sorted(by_repeat.items()):
        tp = fp = fn = dev_ok = 0
        ltp = lfp = lfn = 0
        stab = {d: [0, 0] for d in DIMS}
        pairs = []
        rule11 = [0, 0]
        abst = {True: [0, 0], False: [0, 0]}
        for r in group:
            ref = refs[r["job"]["slug"]]
            f = r["findings"]
            ref_findings = [x for x in ref.get("findings", []) if x.get("finding_type") and x.get("category")]
            t, p, n, d = match_findings(f["findings"], ref_findings)
            tp, fp, fn, dev_ok = tp + t, fp + p, fn + n, dev_ok + d
            lt, lp, ln, _ = match_findings(f["findings"], ref_findings, require_overlap=False)
            ltp, lfp, lfn = ltp + lt, lfp + lp, lfn + ln
            for dim in DIMS:
                out = f["stability_assessments"][dim]
                stab[dim][1] += 1
                stab[dim][0] += out["status"] == ref["stability_assessments"][dim]["status"]
                pairs.append((ref["stability_assessments"][dim]["status"], out["status"]))
                if out["status"] != "unclear":
                    one = single_period(out, periods, r["job"]["report_keys"])
                    if one is not None:
                        rule11[0] += one
                        rule11[1] += 1
            no_dev = bool(ref.get("no_meaningful_development"))
            abst[no_dev][0] += bool(f["insufficient_evidence"])
            abst[no_dev][1] += 1
        rows.append(
            {
                "precision": ratio(tp, tp + fp),
                "recall": ratio(tp, tp + fn),
                "f1": ratio(2 * tp, 2 * tp + fp + fn),
                "f1_type_category": ratio(2 * ltp, 2 * ltp + lfp + lfn),
                "development_accuracy": ratio(dev_ok, tp),
                "stability_product": ratio(*stab["product_value"]),
                "stability_macro_f1": macro_f1(pairs),
                "stable_when_unclear": ratio(
                    sum(1 for r, p in pairs if p == "stable" and r == "unclear"), sum(1 for _, p in pairs if p == "stable")
                ),
                "single_period_evidence": ratio(*rule11),
                "abstention_rate": ratio(*abst[True]),
                "false_abstention_rate": ratio(*abst[False]),
                "customers": len(group),
            }
        )
    return rows


def summarize(rows):
    out = {}
    for key in rows[0]:
        values = [r[key] for r in rows if r[key] is not None]
        if key == "customers":
            out[key] = rows[0][key]
        elif values:
            out[key] = {"mean": statistics.mean(values), "sd": statistics.stdev(values) if len(values) > 1 else None}
        else:
            out[key] = None
    return out


def always_unclear(refs, slugs):
    used = [refs[s] for s in slugs if s in refs]
    out = {
        dim: ratio(sum(1 for ref in used if ref["stability_assessments"][dim]["status"] == "unclear"), len(used))
        for dim in DIMS
    }
    out["macro_f1"] = macro_f1([(ref["stability_assessments"]["product_value"]["status"], "unclear") for ref in used])
    return out


def counts(recs, refs):
    """Stability confusion matrix and abstention 2x2 table, pooled over all repeats."""
    confusion, abstention = Counter(), Counter()
    for r in recs:
        ref = refs.get(r["job"]["slug"])
        if not ref:
            continue
        f = r["findings"]
        confusion[(ref["stability_assessments"]["product_value"]["status"], f["stability_assessments"]["product_value"]["status"])] += 1
        ref_side = "reference: no development" if ref.get("no_meaningful_development") else "reference: development"
        out_side = "output: insufficient evidence" if f["insufficient_evidence"] else "output: findings"
        abstention[f"{ref_side} | {out_side}"] += 1
    return {
        "stability_confusion": {f"{x} -> {y}": n for (x, y), n in sorted(confusion.items())},
        "abstention": dict(sorted(abstention.items())),
    }


def per_customer(recs, refs):
    """slug -> [tp, fp, fn, stability correct, stability n], summed over repeats."""
    out = {}
    for r in recs:
        slug = r["job"]["slug"]
        if slug not in refs:
            continue
        ref = refs[slug]
        ref_findings = [x for x in ref.get("findings", []) if x.get("finding_type") and x.get("category")]
        tp, fp, fn, _ = match_findings(r["findings"]["findings"], ref_findings)
        same = r["findings"]["stability_assessments"]["product_value"]["status"] == ref["stability_assessments"]["product_value"]["status"]
        row = out.setdefault(slug, [0, 0, 0, 0, 0])
        for i, v in enumerate((tp, fp, fn, same, 1)):
            row[i] += v
    return out


def pooled_scores(rows):
    tp, fp, fn, ok, n = (sum(r[i] for r in rows) for i in range(5))
    return ratio(2 * tp, 2 * tp + fp + fn), ratio(ok, n)


def planned_pairs(systems):
    """(a, b) pairs that differ in one factor, plus every system against the baseline."""
    split = {s: s.split(" / ") for s in systems}
    pairs = []
    for i, a in enumerate(systems):
        for b in systems[i + 1:]:
            (da, ma), (db, mb) = split[a], split[b]
            if BASELINE in (da, db):
                pairs.append((a, b) if da == BASELINE else (b, a))
            elif da == db or ma == mb:
                pairs.append((a, b))
    return pairs


def paired_bootstrap(by_system, refs, resamples, seed):
    """Difference b - a in F1 and stability accuracy, resampling customers both systems share."""
    rng = random.Random(seed)
    table = {s: per_customer(recs, refs) for s, recs in by_system.items()}
    out = {}
    for a, b in planned_pairs(sorted(by_system)):
        slugs = sorted(table[a].keys() & table[b].keys())
        if len(slugs) < 5:
            continue
        observed = [y - x if None not in (x, y) else None for x, y in zip(
            pooled_scores([table[a][s] for s in slugs]), pooled_scores([table[b][s] for s in slugs]))]
        draws = [[], []]
        for _ in range(resamples):
            drawn = rng.choices(slugs, k=len(slugs))
            for k, (x, y) in enumerate(zip(pooled_scores([table[a][s] for s in drawn]), pooled_scores([table[b][s] for s in drawn]))):
                if None not in (x, y):
                    draws[k].append(y - x)
        result = {"customers": len(slugs)}
        for k, name in enumerate(("f1", "stability")):
            values = sorted(draws[k])
            ci = (values[int(0.025 * len(values))], values[min(len(values) - 1, int(0.975 * len(values)))]) if values else None
            result[name] = {"difference": observed[k], "ci95": ci}
        out[(a, b)] = result
    return out


def wilson(k, n, z=1.96):
    if not n:
        return None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


def read_judgements(out_dir):
    review = out_dir / "grounding_review.csv"
    if not review.exists():
        return {}
    with open(review, encoding="utf-8-sig", newline="") as fh:
        return {
            row["item_id"]: (row.get(JUDGEMENT_COLUMN) or "").strip().lower()
            for row in csv.DictReader(fh)
            if (row.get(JUDGEMENT_COLUMN) or "").strip()
        }


def score_grounding(out_dir, judgements):
    with open(out_dir / "grounding_review_key.csv", encoding="utf-8-sig", newline="") as fh:
        system = {row["item_id"]: row["system"] for row in csv.DictReader(fh)}
    tally = defaultdict(Counter)
    for item_id, value in judgements.items():
        if value in ("yes", "partly", "no") and item_id in system:
            tally[system[item_id]][value] += 1
    out = {}
    for s, c in sorted(tally.items()):
        n = sum(c.values())
        out[s] = {
            "judged": n, "supported": c["yes"], "partly": c["partly"], "not_supported": c["no"],
            "strict": ratio(c["yes"], n), "strict_ci95": wilson(c["yes"], n),
            "lenient": ratio(c["yes"] + c["partly"], n), "lenient_ci95": wilson(c["yes"] + c["partly"], n),
        }
    return out


def agreement(recs):
    first = {}
    for r in recs:
        if r["job"]["repeat"] == 1:
            first[(system_of(r), r["job"]["slug"])] = r
    systems = sorted({k[0] for k in first})
    slugs = sorted({k[1] for k in first})
    out = {}
    for i, a in enumerate(systems):
        for b in systems[i + 1:]:
            same = total = 0
            jac = []
            for s in slugs:
                ra, rb = first.get((a, s)), first.get((b, s))
                if not ra or not rb:
                    continue
                for dim in DIMS:
                    total += 1
                    same += ra["findings"]["stability_assessments"][dim]["status"] == rb["findings"]["stability_assessments"][dim]["status"]
                ka = {(f["finding_type"], f["category"]) for f in ra["findings"]["findings"]}
                kb = {(f["finding_type"], f["category"]) for f in rb["findings"]["findings"]}
                jac.append(len(ka & kb) / len(ka | kb) if ka | kb else 1.0)
            if total:
                out[(a, b)] = {"stability_agreement": same / total, "finding_jaccard": statistics.mean(jac), "customers": len(jac)}
    return out


def build_links(recs, data_file):
    links = {}
    if data_file:
        import customer_report as cr

        links.update({r["key"]: r["url"] for r in cr.load_reports(data_file) if r.get("url")})
    for r in recs:
        links.update({k: v for k, v in (r["job"].get("report_links") or {}).items() if v})
    return links


def export_review(recs, links, out_dir, seed, repeat, per_condition=None):
    items = []
    for r in recs:
        j = r["job"]
        if j["deployment"] == BASELINE or j["repeat"] != repeat:
            continue
        f = r["findings"]
        for x in f["findings"]:
            items.append((r, "finding", x["finding_type"], x["category"], x["topic"], x["development"],
                          x["severity"], x["explanation"], x["supporting_report_ids"]))
        for dim in DIMS:
            a = f["stability_assessments"][dim]
            if a["status"] != "unclear" or a["supporting_report_ids"]:
                items.append((r, f"stability:{dim}", "", "", "", a["status"], "", a["rationale"],
                              a["supporting_report_ids"]))
    rng = random.Random(seed)
    if per_condition:
        by_condition = defaultdict(list)
        for item in items:
            by_condition[system_of(item[0])].append(item)
        items = []
        for condition in sorted(by_condition):
            pool = by_condition[condition]
            items += rng.sample(pool, min(per_condition, len(pool)))
    rng.shuffle(items)
    review = out_dir / "grounding_review.csv"
    key = out_dir / "grounding_review_key.csv"
    with open(review, "w", encoding="utf-8-sig", newline="") as fh_r, open(key, "w", encoding="utf-8-sig", newline="") as fh_k:
        wr, wk = csv.writer(fh_r), csv.writer(fh_k)
        wr.writerow(["item_id", "customer", "item_type", "finding_type", "category", "topic",
                     "development_or_status", "severity", "explanation", "report_ids", "report_links",
                     "supported (yes/partly/no)", "comment"])
        wk.writerow(["item_id", "run_id", "system"])
        for n, (r, kind, ft, cat, topic, dev, sev, expl, ids) in enumerate(items, 1):
            item_id = f"G{n:04d}"
            wr.writerow([item_id, r["job"]["customer"], kind, ft, cat, topic, dev, sev, expl,
                         " ".join(ids), " | ".join(links.get(i, "") for i in ids), "", ""])
            wk.writerow([item_id, r["job"]["id"], system_of(r)])
    return len(items)


def num(value, digits=2):
    return "-" if value is None else f"{value:.{digits}f}"


def pm(entry):
    if not entry:
        return "-"
    mean = entry["mean"]
    return f"{mean:.2f}" if entry["sd"] is None else f"{mean:.2f} +- {entry['sd']:.2f}"


def tex(text):
    return text.replace("_", r"\_").replace("%", r"\%")


def interval(ci):
    return "-" if not ci else f"[{ci[0]:+.2f}, {ci[1]:+.2f}]"


def latex_tables(ops, quals, unclear, contrasts=None, grounding=None):
    lines = [
        r"\begin{table}[htbp]", r"\centering",
        r"\caption{Operational results per system (mean per run)}",
        r"\begin{tabular}{lrrrrrr}", r"\toprule",
        r"System & Runs & Prompt tok. & Compl. tok. & Latency (s) & Findings & Invalid IDs \\", r"\midrule",
    ]
    for s, o in ops.items():
        rate = "-" if o["invalid_id_rate"] is None else f"{o['invalid_id_rate'] * 100:.1f}\\%"
        lines.append(
            f"{tex(s)} & {o['runs']} & {num(o['prompt_tokens'], 0)} & {num(o['completion_tokens'], 0)} & "
            f"{num(o['latency_seconds'], 1)} & {num(o['findings'], 1)} & {rate} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    if quals:
        lines += [
            "", r"\begin{table}[htbp]", r"\centering",
            r"\caption{Agreement with the manual reference}",
            r"\begin{tabular}{lrrrrrr}", r"\toprule",
            r"System & Precision & Recall & F1 & F1 (type+cat.) & Dev. acc. & Stab. acc. \\", r"\midrule",
        ]
        for s, q in quals.items():
            lines.append(
                f"{tex(s)} & {pm(q['precision'])} & {pm(q['recall'])} & {pm(q['f1'])} & {pm(q['f1_type_category'])} & "
                f"{pm(q['development_accuracy'])} & {pm(q['stability_product'])} \\\\"
            )
        lines.append(
            f"always unclear & - & - & - & - & - & {num(unclear['product_value'])} \\\\"
        )
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        lines += [
            "", r"\begin{table}[htbp]", r"\centering",
            r"\caption{Stability assessment and abstention}",
            r"\begin{tabular}{lrrrrrr}", r"\toprule",
            r"System & Accuracy & Macro-F1 & Stable/unclear & Single period & Abstention & False abst. \\", r"\midrule",
        ]
        for s, q in quals.items():
            lines.append(
                f"{tex(s)} & {pm(q['stability_product'])} & {pm(q['stability_macro_f1'])} & {pm(q['stable_when_unclear'])} & "
                f"{pm(q['single_period_evidence'])} & {pm(q['abstention_rate'])} & {pm(q['false_abstention_rate'])} \\\\"
            )
        lines.append(f"always unclear & {num(unclear['product_value'])} & {num(unclear['macro_f1'])} & - & - & - & - \\\\")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    if contrasts:
        lines += [
            "", r"\begin{table}[htbp]", r"\centering",
            r"\caption{Paired differences (second minus first system) with 95\% bootstrap intervals over customers}",
            r"\begin{tabular}{llrlrl}", r"\toprule",
            r"First & Second & $\Delta$F1 & 95\% interval & $\Delta$Stab. acc. & 95\% interval \\", r"\midrule",
        ]
        for (a, b), v in contrasts.items():
            lines.append(
                f"{tex(a)} & {tex(b)} & {num(v['f1']['difference'])} & {interval(v['f1']['ci95'])} & "
                f"{num(v['stability']['difference'])} & {interval(v['stability']['ci95'])} \\\\"
            )
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    if grounding:
        lines += [
            "", r"\begin{table}[htbp]", r"\centering",
            r"\caption{Evidence grounding on the review sample (Wilson 95\% intervals)}",
            r"\begin{tabular}{lrrrrll}", r"\toprule",
            r"System & Judged & Yes & Partly & No & Strict & Lenient \\", r"\midrule",
        ]
        for s, g in grounding.items():
            strict = f"{num(g['strict'])} {interval(g['strict_ci95']).replace('+', '')}"
            lenient = f"{num(g['lenient'])} {interval(g['lenient_ci95']).replace('+', '')}"
            lines.append(f"{tex(s)} & {g['judged']} & {g['supported']} & {g['partly']} & {g['not_supported']} & {strict} & {lenient} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs-dir", type=Path, default=BASE / "evaluation" / "runs")
    parser.add_argument("--annotations", type=Path, default=BASE / "evaluation" / "annotation")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--data-file", type=Path, help="Fills in report links missing from older run files.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--review-repeat", type=int, default=1)
    parser.add_argument("--per-condition", type=int, metavar="N",
                        help="Grounding review: draw N random items per system instead of exporting all.")
    parser.add_argument("--no-review-export", action="store_true")
    parser.add_argument("--overwrite-review", action="store_true",
                        help="Re-export grounding_review.csv even if it already contains judgements.")
    parser.add_argument("--resamples", type=int, default=2000, help="Bootstrap resamples for paired comparisons.")
    args = parser.parse_args()

    recs = load_runs(args.runs_dir)
    if not recs:
        raise SystemExit(f"No result files in {args.runs_dir}.")
    out_dir = args.out_dir or args.runs_dir / "scores"
    out_dir.mkdir(parents=True, exist_ok=True)

    by_system = defaultdict(list)
    for r in recs:
        by_system[system_of(r)].append(r)
    systems = sorted(by_system)
    slugs = {r["job"]["slug"] for r in recs}

    ops = {s: operational(by_system[s]) for s in systems}
    print(f"{len(recs)} runs, {len(systems)} systems, {len(slugs)} customers\n")
    print(f"{'system':<28}{'runs':>5}{'prompt':>9}{'compl':>8}{'lat s':>7}{'finds':>7}{'inval/cited':>13}{'runs w/ inval':>15}")
    for s, o in ops.items():
        print(f"{s:<28}{o['runs']:>5}{num(o['prompt_tokens'], 0):>9}{num(o['completion_tokens'], 0):>8}"
              f"{num(o['latency_seconds'], 1):>7}{o['findings']:>7.1f}{str(o['invalid_ids']) + '/' + str(o['cited_ids']):>13}"
              f"{o['runs_with_invalid']:>15}")

    agree = agreement(recs)
    if agree:
        print("\nAgreement between systems (repeat 1; no reference needed)")
        print(f"{'system A':<28}{'system B':<28}{'stability':>10}{'finding jaccard':>17}")
        for (a, b), v in agree.items():
            print(f"{a:<28}{b:<28}{v['stability_agreement']:>10.2f}{v['finding_jaccard']:>17.2f}")

    refs, incomplete = load_references(args.annotations, slugs)
    import freeze_reference
    changed = freeze_reference.changed_files(args.annotations)
    if changed:
        print(f"WARNING: reference files changed since they were frozen: {changed}")
    quals, unclear, tables, contrasts = {}, None, {}, {}
    minutes = annotation_time(refs)
    if refs:
        periods = report_periods(recs, args.data_file)
        for s in systems:
            rows = quality(by_system[s], refs, periods)
            if rows:
                quals[s] = summarize(rows)
                tables[s] = counts(by_system[s], refs)
        unclear = always_unclear(refs, slugs)
        print(f"\nQuality against {len(refs)} annotated customer(s)")
        print(f"{'system':<28}{'precision':>14}{'recall':>14}{'f1':>14}{'f1 t+c':>14}{'dev acc':>14}")
        for s, q in quals.items():
            print(f"{s:<28}{pm(q['precision']):>14}{pm(q['recall']):>14}{pm(q['f1']):>14}{pm(q['f1_type_category']):>14}"
                  f"{pm(q['development_accuracy']):>14}")
        print(f"\n{'system':<28}{'stab acc':>14}{'macro-F1':>14}{'stable/uncl':>14}{'single per':>14}{'abstain':>14}{'false abst':>14}")
        for s, q in quals.items():
            print(f"{s:<28}{pm(q['stability_product']):>14}{pm(q['stability_macro_f1']):>14}{pm(q['stable_when_unclear']):>14}"
                  f"{pm(q['single_period_evidence']):>14}{pm(q['abstention_rate']):>14}{pm(q['false_abstention_rate']):>14}")
        print(f"{'always unclear':<28}{num(unclear['product_value']):>14}{num(unclear['macro_f1']):>14}")
        if any(k not in periods for r in recs for k in r["job"]["report_keys"]):
            print("Note: report periods missing for some runs; pass --data-file for the single-period measure.")
        contrasts = paired_bootstrap(by_system, refs, args.resamples, args.seed)
        if contrasts:
            print("\nPaired differences (second - first), 95% bootstrap interval over customers")
            for (a, b), v in contrasts.items():
                print(f"  {a:<26} -> {b:<26} F1 {num(v['f1']['difference']):>6} {interval(v['f1']['ci95']):<16}"
                      f" stability {num(v['stability']['difference']):>6} {interval(v['stability']['ci95'])}")
        if minutes:
            per = ", ".join(f"{s} {v['mean_minutes']:.0f}" for s, v in minutes["by_stratum"].items())
            print(f"\nAnnotation time: {minutes['total_minutes'] / 60:.1f} h for {minutes['customers']} customer(s), "
                  f"mean {minutes['mean_minutes']:.0f} min ({per})")
    else:
        print("\nNo completed annotations found for these customers; quality metrics skipped.")
    if incomplete:
        print(f"Incomplete annotation files skipped: {', '.join(incomplete)}")

    judgements = read_judgements(out_dir)
    grounding = {}
    if judgements and not args.overwrite_review:
        grounding = score_grounding(out_dir, judgements)
        print(f"\nGrounding review has {len(judgements)} judged item(s); not re-exported (use --overwrite-review).")
        for s, g in grounding.items():
            print(f"  {s:<28} judged {g['judged']:>3}  strict {num(g['strict'])} {interval(g['strict_ci95']).replace('+', '')}"
                  f"  lenient {num(g['lenient'])} {interval(g['lenient_ci95']).replace('+', '')}")
    elif not args.no_review_export:
        links = build_links(recs, args.data_file)
        n = export_review(recs, links, out_dir, args.seed, args.review_repeat, args.per_condition)
        print(f"\nWrote {n} items to {out_dir / 'grounding_review.csv'} (key in grounding_review_key.csv)")

    (out_dir / "tables.tex").write_text(latex_tables(ops, quals, unclear, contrasts, grounding), encoding="utf-8")
    summary = {
        "operational": ops,
        "quality": quals,
        "always_unclear": unclear,
        "annotated_customers": sorted(refs),
        "annotation_time": minutes,
        "agreement": {f"{a} | {b}": v for (a, b), v in agree.items()},
        "counts": tables,
        "paired_differences": {f"{a} -> {b}": v for (a, b), v in contrasts.items()},
        "grounding": grounding,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote summary.json and tables.tex to {out_dir}")


if __name__ == "__main__":
    main()