"""Select evaluation customers and export blind annotation sheets.

    python sample_customers.py --stats
    python sample_customers.py                             (all eligible customers)
    python sample_customers.py --per-stratum 8 --seed 42   (random sample per stratum)
    python sample_customers.py --pilot                     (guideline pilot)

Writes, under evaluation/:
    evaluation_set.json        frozen selection (parameters, customers, report keys)
    annotation/GUIDELINE.md    copy of annotation_guideline.md, the business-confirmed guideline
    annotation/<slug>.md       reading view: record ID, type, date, Salesforce link and text
    annotation/<slug>.json     template the reviewer fills in
With --pilot, the same material is written to evaluation/pilot/ for customers in the same
data that have too few records to be eligible, so the evaluation customers are not touched.
"""

import argparse
import datetime as dt
import hashlib
import json
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

import customer_report as cr
import llm_analysis

BASE = Path(__file__).parent
# United Kingdom, Foundry segment of the record, visit reports and cases (explorer_query_uk_foundry.json).
DEFAULT_DATA_FILE = BASE / "uk_foundry_dataset.json"
DEV_DATA_FILE = BASE / "testdata.txt"
DEFAULT_OUT_DIR = BASE / "evaluation"
GUIDELINE_FILE = BASE / "annotation_guideline.md"
# Customers that were run through the models during development are never evaluated.
DEV_RUN_MANIFESTS = "runs_dev*/manifest.json"
# Name patterns of further development customers, one per line. They are customer
# names, so they are kept in a local file that is not under version control.
DEV_CUSTOMER_FILE = BASE / "excluded_customers.local.txt"
DEV_CUSTOMER_PATTERNS = (
    [line.strip() for line in DEV_CUSTOMER_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    if DEV_CUSTOMER_FILE.exists() else []
)
INTERNAL_PATTERNS = ["elkem"]
DEFAULT_RECORD_TYPES = ["visit_report", "salesforce_case"]
# Reports in Chinese, Korean and Japanese cannot be verified by the reviewers. The UK
# Foundry data has no Asian accounts, so no region is excluded by default.
DEFAULT_EXCLUDED_REGIONS = []
PILOT_MIN_REPORTS = 5
REGION_FIELDS = ("Region_c_account", "Region_c_a")
STRATA = ["short", "medium", "long"]


def eval_reports(reports):
    """Reports shared by annotation and model input: dated and with text."""
    return [r for r in reports if r["date"] and r["text"]]


def group_by_customer(reports):
    groups = {}
    for r in reports:
        groups.setdefault(r["customer"], []).append(r)
    return groups


def dev_run_customers(out_dir=DEFAULT_OUT_DIR):
    names = set()
    for manifest in out_dir.glob(DEV_RUN_MANIFESTS):
        for invocation in json.loads(manifest.read_text(encoding="utf-8")).get("invocations", []):
            names |= {c.lower() for c in invocation.get("customers", [])}
    return names


def excluded_matcher(extra_patterns, exclude_files=()):
    exact = dev_run_customers()
    for path in [DEV_DATA_FILE, *exclude_files]:
        if path.exists():
            exact |= {r["customer"].lower() for r in cr.load_reports(path)}
    patterns = [p.lower() for p in DEV_CUSTOMER_PATTERNS + INTERNAL_PATTERNS + list(extra_patterns)]

    def is_excluded(name):
        lower = name.lower()
        return lower in exact or any(p in lower for p in patterns)

    return is_excluded


def account_region(reports):
    """Most common Salesforce account region over the customer's reports, or None."""
    regions = Counter(
        next((r["account"].get(f) for f in REGION_FIELDS if r["account"].get(f)), None) for r in reports
    )
    regions.pop(None, None)
    return regions.most_common(1)[0][0] if regions else None


def eligible_customers(groups, min_reports, min_periods, is_excluded, excluded_regions=()):
    excluded_regions = {x.lower() for x in excluded_regions}
    eligible = {}
    for name, reports in groups.items():
        if is_excluded(name):
            continue
        if (account_region(reports) or "").lower() in excluded_regions:
            continue
        usable = eval_reports(reports)
        periods = {llm_analysis._period_label(r["date"]) for r in usable}
        if len(usable) >= min_reports and len(periods) >= min_periods:
            eligible[name] = usable
    return eligible


def stratum_bounds(counts, explicit):
    if explicit:
        return explicit[0], explicit[1]
    if len(counts) < 3:
        return max(counts, default=0), max(counts, default=0)
    cuts = statistics.quantiles(counts, n=3)
    return int(cuts[0]), int(cuts[1])


def stratum_of(n, low, high):
    if n <= low:
        return "short"
    if n <= high:
        return "medium"
    return "long"


def print_stats(all_reports, groups, eligible, min_reports, low, high, strata):
    regions = Counter(account_region(r) for r in groups.values())
    print(f"Customers by account region: {dict(regions)}")
    type_counts = {}
    for r in all_reports:
        type_counts[r["record_type"]] = type_counts.get(r["record_type"], 0) + 1
    print(f"Records with a customer, by source_record_type: {type_counts}")
    counts = sorted((len(eval_reports(r)) for r in groups.values()), reverse=True)
    print(f"Customers in data: {len(groups)}")
    print(f"Usable (dated, with text) reports: {sum(counts)}")
    print("Customers with at least N usable reports:")
    for n in (1, 2, 3, 5, 8, 10, 15, 20, 30, 50):
        print(f"  >= {n:>2}: {sum(1 for c in counts if c >= n)}")
    print(f"Eligible (min {min_reports} reports, 2+ half-years, not excluded by name or region): {len(eligible)}")
    if eligible:
        print(f"Stratum bounds: short <= {low}, medium <= {high}, long > {high}")
        for s in STRATA:
            print(f"  {s}: {len(strata[s])} customers")


def sample(strata, per_stratum, seed):
    rng = random.Random(seed)
    chosen = []
    for s in STRATA:
        pool = sorted(strata[s])
        if per_stratum is None:
            chosen.extend((name, s) for name in pool)
            continue
        chosen.extend((name, s) for name in rng.sample(pool, min(per_stratum, len(pool))))
    return chosen


def slug_for(name, used):
    base = cr._slugify(name)
    slug, i = base, 2
    while slug in used:
        slug = f"{base}_{i}"
        i += 1
    used.add(slug)
    return slug


def reading_view(name, reports):
    lines = [
        f"# {name}",
        "",
        f"{len(reports)} records (visit reports and cases), oldest first. Cite them by the ID "
        "in each heading, exactly as written.",
        "",
    ]
    for i, r in enumerate(reports, 1):
        label = llm_analysis.RECORD_TYPE_LABELS.get(r["record_type"], r["record_type"])
        lines += [f"## {i}. {r['key']} ({label}, {r['date'].date().isoformat()})", ""]
        if r.get("url"):
            lines += [f"[Open in Salesforce]({r['url']})", ""]
        lines += [r["text"], ""]
    return "\n".join(lines)


def annotation_template(name, stratum):
    blank_finding = {
        "finding_type": "",
        "category": "",
        "topic": "",
        "development": "",
        "severity": "",
        "explanation": "",
        "supporting_report_ids": [],
    }
    blank_stability = {"status": "", "rationale": "", "supporting_report_ids": []}
    return {
        "customer": name,
        "stratum": stratum,
        "reviewer": "",
        "reviewed_on": "",
        "minutes_spent": None,
        "no_meaningful_development": None,
        "findings": [],
        "stability_assessments": {
            "product_value": dict(blank_stability),
        },
        "notes": "",
        "_finding_template": blank_finding,
        "_allowed_values": {
            "finding_type": ["risk", "opportunity", "trend"],
            "category": llm_analysis.FINDING_CATEGORIES,
            "development": llm_analysis.DEVELOPMENTS,
            "severity": ["low", "medium", "high"],
            "stability_status": llm_analysis.STABILITY_STATUSES,
        },
    }


def guideline_text():
    """The business-confirmed guideline; its allowed values must match the output schema."""
    text = GUIDELINE_FILE.read_text(encoding="utf-8")
    listed = set(re.findall(r"^- `([a-z_]+)`\s*$", text, re.M))
    schema = set(
        llm_analysis.FINDING_CATEGORIES + llm_analysis.DEVELOPMENTS + llm_analysis.STABILITY_STATUSES
        + ["risk", "opportunity", "trend", "low", "medium", "high"]
    )
    if listed != schema:
        raise SystemExit(
            f"{GUIDELINE_FILE.name} and the output schema disagree: "
            f"only in the guideline {sorted(listed - schema)}, only in the schema {sorted(schema - listed)}"
        )
    return text


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_material(annotation_dir, name, stratum, reports, used_slugs, force):
    """Reading view and annotation template; a filled-in template is kept unless force."""
    slug = slug_for(name, used_slugs)
    write_text(annotation_dir / f"{slug}.md", reading_view(name, reports))
    template_file = annotation_dir / f"{slug}.json"
    if force or not template_file.exists():
        write_text(template_file, json.dumps(annotation_template(name, stratum), indent=2, ensure_ascii=False))
    return slug


def pilot(groups, args, is_excluded):
    """Annotation material for customers too small to be evaluated, to try out the guideline."""
    evaluated = eligible_customers(groups, args.min_reports, args.min_periods, is_excluded, args.exclude_regions)
    candidates = {
        n: r
        for n, r in eligible_customers(groups, PILOT_MIN_REPORTS, 2, is_excluded, args.exclude_regions).items()
        if n not in evaluated
    }
    if args.customer:
        refused = [c for c in args.customer if c.lower() in {n.lower() for n in evaluated}]
        if refused:
            raise SystemExit(f"Evaluation customers cannot be used for the pilot: {', '.join(refused)}")
        by_lower = {n.lower(): n for n in candidates}
        missing = [c for c in args.customer if c.lower() not in by_lower]
        if missing:
            raise SystemExit(
                f"Not found, or fewer than {PILOT_MIN_REPORTS} records over two half-years: {', '.join(missing)}"
            )
        chosen = [by_lower[c.lower()] for c in args.customer]
    else:
        chosen = sorted(candidates, key=lambda n: (-len(candidates[n]), n))[:2]
    if not chosen:
        raise SystemExit("No pilot candidates in the data file.")
    pilot_dir = args.out_dir / "pilot"
    used_slugs = set()
    for name in chosen:
        slug = write_material(pilot_dir, name, "pilot", candidates[name], used_slugs, args.force)
        print(f"{name}: {len(candidates[name])} reports -> {pilot_dir / slug}.md and .json")
    write_text(pilot_dir / "GUIDELINE.md", guideline_text())


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-file", type=Path, default=DEFAULT_DATA_FILE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--record-types", nargs="+", default=DEFAULT_RECORD_TYPES, metavar="TYPE",
        help="source_record_type values to include (default: visit_report salesforce_case).",
    )
    parser.add_argument("--min-reports", type=int, default=8)
    parser.add_argument("--min-periods", type=int, default=2)
    parser.add_argument(
        "--per-stratum", type=int,
        help="Random sample size per stratum (default: all eligible customers).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bounds", type=int, nargs=2, metavar=("SHORT_MAX", "MEDIUM_MAX"))
    parser.add_argument("--exclude", action="append", default=[], metavar="SUBSTRING")
    parser.add_argument(
        "--exclude-regions", nargs="*", default=DEFAULT_EXCLUDED_REGIONS, metavar="REGION",
        help="Account regions to leave out (default: none).",
    )
    parser.add_argument("--exclude-data-file", type=Path, action="append", default=[], metavar="PATH", help="Customers in these files (e.g. the dev set) are excluded from the sample.")
    parser.add_argument("--stats", action="store_true", help="Print the distribution and exit.")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing sample.")
    parser.add_argument(
        "--pilot", action="store_true",
        help="Write annotation material for customers too small to be evaluated to <out-dir>/pilot/.",
    )
    parser.add_argument(
        "--customer", action="append", default=[], metavar="NAME",
        help="With --pilot: exact customer name (repeatable). Default: the two largest pilot candidates.",
    )
    args = parser.parse_args()

    all_reports = cr.load_reports(args.data_file)
    groups = group_by_customer([r for r in all_reports if r["record_type"] in args.record_types])
    is_excluded = excluded_matcher(args.exclude, args.exclude_data_file)
    if args.pilot:
        pilot(groups, args, is_excluded)
        return
    eligible = eligible_customers(groups, args.min_reports, args.min_periods, is_excluded, args.exclude_regions)
    low, high = stratum_bounds([len(v) for v in eligible.values()], args.bounds)
    strata = {s: [] for s in STRATA}
    for name, reports in eligible.items():
        strata[stratum_of(len(reports), low, high)].append(name)

    print_stats(all_reports, groups, eligible, args.min_reports, low, high, strata)
    if args.stats:
        return
    if not eligible:
        raise SystemExit("No eligible customers. Lower --min-reports or add more data.")

    set_file = args.out_dir / "evaluation_set.json"
    if set_file.exists() and not args.force:
        raise SystemExit(f"{set_file} already exists. The sample is frozen; use --force to replace it.")

    chosen = sample(strata, args.per_stratum, args.seed)
    used_slugs = set()
    customers = []
    for name, stratum in chosen:
        reports = eligible[name]
        slug = write_material(args.out_dir / "annotation", name, stratum, reports, used_slugs, args.force)
        customers.append(
            {
                "customer": name,
                "slug": slug,
                "stratum": stratum,
                "region": account_region(reports),
                "n_reports": len(reports),
                "first_date": reports[0]["date"].date().isoformat(),
                "last_date": reports[-1]["date"].date().isoformat(),
                "report_keys": [r["key"] for r in reports],
            }
        )

    write_text(args.out_dir / "annotation" / "GUIDELINE.md", guideline_text())
    write_text(
        set_file,
        json.dumps(
            {
                "created": dt.datetime.now().isoformat(timespec="seconds"),
                "data_file": args.data_file.name,
                "data_file_sha256": hashlib.sha256(args.data_file.read_bytes()).hexdigest(),
                "seed": args.seed,
                "min_reports": args.min_reports,
                "min_periods": args.min_periods,
                "selection": "all eligible customers" if args.per_stratum is None else "random sample per stratum",
                "per_stratum": args.per_stratum,
                "excluded_regions": args.exclude_regions,
                "stratum_bounds": {"short_max": low, "medium_max": high},
                "customers": customers,
            },
            indent=2,
            ensure_ascii=False,
        ),
    )
    print(f"Selected {len(customers)} customers; wrote {set_file} and annotation sheets.")


if __name__ == "__main__":
    main()