"""Build a self-contained HTML dashboard from evaluation run files.

    python eval_dashboard.py --runs-dir evaluation/runs_dev --data-file dev_sample.json

Reads the same result files as score_runs.py (LLM runs and baseline-b0) and, if present,
completed annotation files and, if present, support_usage.json. Writes <runs-dir>/scores/dashboard.html: one file, no server,
charts rendered in the browser. It contains text derived from customer visit reports, so
treat it as confidential.
"""

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import score_runs as sr

BASE = Path(__file__).parent
TEMPLATE = BASE / "eval_dashboard_template.html"


def compact_run(rec):
    j = rec["job"]
    return {
        "customer": j["customer"],
        "slug": j["slug"],
        "deployment": j["deployment"],
        "mode": j["mode"],
        "repeat": j["repeat"],
        "ev": rec["evaluation"],
        "f": rec["findings"],
    }


def compact_reference(data):
    stab = data.get("stability_assessments") or {}
    return {
        "reviewer": data.get("reviewer"),
        "no_meaningful_development": bool(data.get("no_meaningful_development")),
        "findings": [x for x in data.get("findings", []) if x.get("finding_type") and x.get("category")],
        "stability": {
            d: {
                "status": (stab.get(d) or {}).get("status", ""),
                "rationale": (stab.get(d) or {}).get("rationale", ""),
                "supporting_report_ids": (stab.get(d) or {}).get("supporting_report_ids", []),
            }
            for d in sr.DIMS
        },
    }


def cited_ids(runs, references):
    ids = set()
    for r in runs:
        f = r["f"]
        for x in f["findings"]:
            ids.update(x["supporting_report_ids"])
        for a in f["stability_assessments"].values():
            ids.update(a["supporting_report_ids"])
    for ref in references.values():
        for x in ref["findings"]:
            ids.update(x.get("supporting_report_ids", []))
        for a in ref["stability"].values():
            ids.update(a["supporting_report_ids"])
    return ids


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs-dir", type=Path, default=BASE / "evaluation" / "runs")
    parser.add_argument("--annotations", type=Path, default=BASE / "evaluation" / "annotation")
    parser.add_argument("--data-file", type=Path, help="Fills in report links missing from older run files.")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--title", default="Evaluation results")
    args = parser.parse_args()

    raw = sr.load_runs(args.runs_dir)
    if not raw:
        raise SystemExit(f"No result files in {args.runs_dir}.")
    runs = [compact_run(r) for r in raw]
    refs_raw, _ = sr.load_references(args.annotations, {r["slug"] for r in runs})
    references = {slug: compact_reference(d) for slug, d in refs_raw.items()}
    wanted = cited_ids(runs, references)
    support_file = args.runs_dir / "support_usage.json"
    payload = {
        "support": json.loads(support_file.read_text(encoding="utf-8")) if support_file.exists() else None,
        "meta": {"runs_dir": args.runs_dir.as_posix(), "generated": dt.datetime.now().strftime("%Y-%m-%d %H:%M")},
        "runs": runs,
        "references": references,
        "links": {k: v for k, v in sr.build_links(raw, args.data_file).items() if k in wanted},
    }
    data_json = json.dumps(payload, ensure_ascii=True).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("__TITLE__", args.title).replace("__DATA__", data_json)
    out = args.out or args.runs_dir / "scores" / "dashboard.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"Wrote {out} ({len(runs)} runs, {len(references)} annotated customer(s), {len(payload['links'])} links)")


if __name__ == "__main__":
    main()
