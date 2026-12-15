"""Agreement between two annotation rounds of the reference.

    python annotator_agreement.py --first evaluation/annotation --second evaluation/annotation_second

In this project both rounds are done by the same reviewer (intra-rater agreement): the second
round covers a subset, starts at least two weeks after the first, and is done without the
first-round files, which are frozen with freeze_reference.py. The script also works for two
different reviewers. Both folders hold <slug>.json files in the template format from
sample_customers.py. Only customers that are completely annotated in both folders are
compared. Reports:
  - Cohen's kappa (unweighted) for the product_value stability status, with raw agreement
    and a bootstrap 95% interval over customers,
  - kappa for the "no meaningful development" flag,
  - F1 between the findings of the two rounds (type, category and a shared report, as in score_runs.py),
  - the list of disagreements; the first round stays the reference and is not changed,
  - the minutes spent on the shared customers in each round (minutes_spent).
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import freeze_reference
import score_runs as sr

BASE = Path(__file__).parent


def cohen_kappa(pairs):
    """Unweighted Cohen's kappa for a list of (label_a, label_b). None if undefined."""
    n = len(pairs)
    if not n:
        return None
    po = sum(1 for a, b in pairs if a == b) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[label] / n * cb[label] / n for label in ca.keys() | cb.keys())
    return None if pe >= 1 else (po - pe) / (1 - pe)


def agreement_rate(pairs):
    return sum(1 for a, b in pairs if a == b) / len(pairs) if pairs else None


def bootstrap_interval(groups, resamples, seed):
    """95% percentile interval of the pooled kappa, resampling customers."""
    if len(groups) < 5:
        return None
    rng = random.Random(seed)
    values = []
    for _ in range(resamples):
        drawn = [pair for g in rng.choices(groups, k=len(groups)) for pair in g]
        k = cohen_kappa(drawn)
        if k is not None:
            values.append(k)
    if len(values) < resamples // 2:
        return None
    values.sort()
    return values[int(0.025 * len(values))], values[min(len(values) - 1, int(0.975 * len(values)))]


def clean_findings(ref):
    return [x for x in ref.get("findings", []) if x.get("finding_type") and x.get("category")]


def compare(refs_a, refs_b, resamples, seed):
    slugs = sorted(refs_a.keys() & refs_b.keys())
    per_dim = {d: [] for d in sr.DIMS}
    per_customer = []
    tp = fp = fn = dev_ok = 0
    flags = []
    disagreements = []
    for slug in slugs:
        a, b = refs_a[slug], refs_b[slug]
        customer_pairs = []
        for d in sr.DIMS:
            sa = a["stability_assessments"][d]["status"]
            sb = b["stability_assessments"][d]["status"]
            per_dim[d].append((sa, sb))
            customer_pairs.append((sa, sb))
            if sa != sb:
                disagreements.append({"customer": a.get("customer", slug), "slug": slug, "item": d, "first": sa, "second": sb})
        per_customer.append(customer_pairs)
        fa, fb = clean_findings(a), clean_findings(b)
        t, p, n, dv = sr.match_findings(fa, fb)
        tp, fp, fn, dev_ok = tp + t, fp + p, fn + n, dev_ok + dv
        flags.append((bool(a.get("no_meaningful_development")), bool(b.get("no_meaningful_development"))))
        if flags[-1][0] != flags[-1][1]:
            disagreements.append({"customer": a.get("customer", slug), "slug": slug, "item": "no_meaningful_development",
                                  "first": flags[-1][0], "second": flags[-1][1]})
        for key in sorted({(x["finding_type"], x["category"]) for x in fa} & {(x["finding_type"], x["category"]) for x in fb}):
            da = sorted(x.get("development") or "" for x in fa if (x["finding_type"], x["category"]) == key)
            db = sorted(x.get("development") or "" for x in fb if (x["finding_type"], x["category"]) == key)
            if da != db:
                disagreements.append({"customer": a.get("customer", slug), "slug": slug, "item": f"development of {key[0]}/{key[1]}",
                                      "first": ", ".join(da), "second": ", ".join(db)})
        if (len(fa) - t) or (len(fb) - t):
            disagreements.append({"customer": a.get("customer", slug), "slug": slug, "item": "findings",
                                  "first": f"{len(fa)} findings", "second": f"{len(fb)} findings, {t} matched"})
    pooled = [pair for d in sr.DIMS for pair in per_dim[d]]
    return {
        "customers": len(slugs),
        "stability": {
            **{d: {"kappa": cohen_kappa(per_dim[d]), "agreement": agreement_rate(per_dim[d]), "n": len(per_dim[d])} for d in sr.DIMS},
            "pooled": {
                "kappa": cohen_kappa(pooled),
                "agreement": agreement_rate(pooled),
                "n": len(pooled),
                "kappa_ci95": bootstrap_interval(per_customer, resamples, seed),
            },
            "labels": sorted({label for pair in pooled for label in pair}),
            "confusion": {f"{x} | {y}": c for (x, y), c in sorted(Counter(pooled).items())},
        },
        "no_meaningful_development": {"kappa": cohen_kappa(flags), "agreement": agreement_rate(flags), "n": len(flags)},
        "findings": {
            "f1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None,
            "matched": tp,
            "only_first": fp,
            "only_second": fn,
            "development_agreement_on_matched": dev_ok / tp if tp else None,
        },
        "disagreements": disagreements,
    }


def total_minutes(refs, slugs):
    return sum(m for s in slugs if isinstance(m := refs[s].get("minutes_spent"), (int, float)))


def show(value, digits=2):
    return "undefined" if value is None else f"{value:.{digits}f}"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--first", type=Path, default=BASE / "evaluation" / "annotation")
    parser.add_argument("--second", type=Path, default=BASE / "evaluation" / "annotation_second")
    parser.add_argument("--out", type=Path, default=BASE / "evaluation" / "annotator_agreement.json")
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    for folder in (args.first, args.second):
        if not folder.exists():
            raise SystemExit(f"{folder} not found.")
    slugs = {p.stem for p in args.first.glob("*.json")} | {p.stem for p in args.second.glob("*.json")}
    refs_a, incomplete_a = sr.load_references(args.first, slugs)
    refs_b, incomplete_b = sr.load_references(args.second, slugs)
    both = refs_a.keys() & refs_b.keys()
    if not both:
        raise SystemExit("No customer is completely annotated in both folders yet.")
    names_a = {r.get("reviewer") for r in refs_a.values()}
    names_b = {r.get("reviewer") for r in refs_b.values()}
    changed = freeze_reference.changed_files(args.first)
    if changed is None:
        print("WARNING: the first round is not frozen (run freeze_reference.py before the second round).")
    elif changed:
        print(f"WARNING: first-round files changed since they were frozen: {changed}")

    result = compare(refs_a, refs_b, args.resamples, args.seed)
    result["minutes_spent"] = {"first": total_minutes(refs_a, both), "second": total_minutes(refs_b, both)}
    result["reviewers"] = {"first": sorted(n for n in names_a if n), "second": sorted(n for n in names_b if n)}
    result["skipped"] = {
        "only_first_complete": sorted(refs_a.keys() - refs_b.keys()),
        "only_second_complete": sorted(refs_b.keys() - refs_a.keys()),
        "incomplete_first": incomplete_a,
        "incomplete_second": incomplete_b,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    st = result["stability"]
    print(f"Customers annotated in both rounds: {result['customers']}")
    print("\nStability status (Cohen's kappa, unweighted)")
    for d in sr.DIMS + ["pooled"]:
        extra = ""
        if d == "pooled" and st["pooled"]["kappa_ci95"]:
            lo, hi = st["pooled"]["kappa_ci95"]
            extra = f"  95% CI {lo:.2f} to {hi:.2f}"
        print(f"  {d:16} kappa {show(st[d]['kappa'])}  raw agreement {show(st[d]['agreement'])}  n={st[d]['n']}{extra}")
    nm = result["no_meaningful_development"]
    print(f"\nNo meaningful development flag: kappa {show(nm['kappa'])}  agreement {show(nm['agreement'])}  n={nm['n']}")
    f = result["findings"]
    print(f"\nFindings (type + category): F1 {show(f['f1'])}  matched {f['matched']}, "
          f"only first {f['only_first']}, only second {f['only_second']}; "
          f"development agreement on matched {show(f['development_agreement_on_matched'])}")
    t = result["minutes_spent"]
    print(f"\nTime spent on these customers: first round {t['first']} min, second round {t['second']} min")
    print(f"\nDisagreements between the rounds: {len(result['disagreements'])}")
    for x in result["disagreements"]:
        print(f"  {x['customer']} | {x['item']}: {x['first']}  vs  {x['second']}")
    if any(result["skipped"].values()):
        print(f"\nSkipped: {result['skipped']}")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
