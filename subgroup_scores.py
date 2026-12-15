"""Quality per length stratum and per finding type, for the results chapter.

    python subgroup_scores.py --runs-dir evaluation/runs

Uses the matching and metrics of score_runs.py on subsets of the customers (stratum) or of
the findings (finding_type; model and reference findings are both restricted to one type).
Only aggregates are printed, so the script can be run before the second annotation round.
Writes <runs-dir>/scores/subgroups.json.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import score_runs as sr

STRATA = ["short", "medium", "long"]
TYPES = ["risk", "opportunity", "trend"]


def only_type(recs, refs, ftype):
    keep = lambda fs: [f for f in fs if f.get("finding_type") == ftype]
    recs = [dict(r, findings=dict(r["findings"], findings=keep(r["findings"]["findings"]))) for r in recs]
    refs = {s: dict(ref, findings=keep(ref.get("findings", []))) for s, ref in refs.items()}
    return recs, refs


def pick(summary, keys):
    return {k: summary[k] for k in keys if summary.get(k)} if summary else None


def cell(entry):
    return "--" if not entry else f"{entry['mean']:.2f}"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs-dir", type=Path, default=sr.BASE / "evaluation" / "runs")
    parser.add_argument("--annotations", type=Path, default=sr.BASE / "evaluation" / "annotation")
    args = parser.parse_args()

    recs = sr.load_runs(args.runs_dir)
    by_system = defaultdict(list)
    for r in recs:
        by_system[sr.system_of(r)].append(r)
    systems = sorted(by_system)
    refs, _ = sr.load_references(args.annotations, {r["job"]["slug"] for r in recs})
    if not refs:
        raise SystemExit("No completed annotations found.")

    out = {"strata": {}, "types": {}}
    for stratum in STRATA:
        sub = {s: ref for s, ref in refs.items() if ref.get("stratum") == stratum}
        entry = {"customers": len(sub),
                 "reference_findings": sum(len(ref.get("findings") or []) for ref in sub.values()), "systems": {}}
        for s in systems:
            rows = sr.quality(by_system[s], sub)
            entry["systems"][s] = pick(sr.summarize(rows) if rows else None,
                                       ["precision", "recall", "f1", "stability_product"])
        out["strata"][stratum] = entry

    ref_types = Counter(f.get("finding_type") for ref in refs.values() for f in ref.get("findings") or [])
    for ftype in TYPES:
        entry = {"reference_findings": ref_types[ftype], "systems": {}}
        for s in systems:
            sub_recs, sub_refs = only_type(by_system[s], refs, ftype)
            rows = sr.quality(sub_recs, sub_refs)
            produced = sum(len(r["findings"]["findings"]) for r in sub_recs) / len(sub_recs)
            entry["systems"][s] = dict(pick(sr.summarize(rows), ["precision", "recall", "f1"]) or {},
                                       findings_per_run=produced)
        out["types"][ftype] = entry

    print(f"{'F1 / stability accuracy by stratum':<28}" + "".join(f"{st:>22}" for st in STRATA))
    print(f"{'(customers, ref. findings)':<28}" + "".join(
        f"{'(' + str(out['strata'][st]['customers']) + ', ' + str(out['strata'][st]['reference_findings']) + ')':>22}" for st in STRATA))
    for s in systems:
        cells = []
        for st in STRATA:
            q = out["strata"][st]["systems"][s] or {}
            cells.append(f"{cell(q.get('f1'))} / {cell(q.get('stability_product'))}")
        print(f"{s:<28}" + "".join(f"{c:>22}" for c in cells))

    print(f"\n{'P / R / F1 by finding type':<28}" + "".join(f"{t + ' (' + str(out['types'][t]['reference_findings']) + ')':>26}" for t in TYPES))
    for s in systems:
        cells = []
        for t in TYPES:
            q = out["types"][t]["systems"][s]
            cells.append(f"{cell(q.get('precision'))} / {cell(q.get('recall'))} / {cell(q.get('f1'))} [{q['findings_per_run']:.1f}]")
        print(f"{s:<28}" + "".join(f"{c:>26}" for c in cells))
    print("[n] = findings of that type per run")

    out_dir = args.runs_dir / "scores"
    (out_dir / "subgroups.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_dir / 'subgroups.json'}")


if __name__ == "__main__":
    main()
