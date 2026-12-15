"""Draw the customers for the second annotation round and write blank material for them.

    python second_reviewer.py --total 6
    python second_reviewer.py --total 9       (extends the existing selection)

Reads evaluation/evaluation_set.json and draws --total customers at random within the
strata, as evenly as possible (the strata that get one more are drawn at random). Writes
to evaluation/annotation_second/:
    GUIDELINE.md        copy of the guideline in evaluation/annotation/
    <slug>.md           copy of the reading view
    <slug>.json         a fresh blank template, never a copy of the first-round file
and records the selection in evaluation/second_reviewer.json. Running again with a larger
--total keeps the customers already drawn and adds new ones; existing templates are never
overwritten, so second-round work is safe. The second round is done by the same reviewer
(intra-rater agreement), at least two weeks after the first round is frozen with
freeze_reference.py, without opening the first-round files.
"""

import argparse
import datetime as dt
import json
import random
import shutil
import sys
from pathlib import Path

import sample_customers as sc

BASE = Path(__file__).parent


def targets(strata, total, rng):
    base, extra = divmod(total, len(strata))
    bonus = set(rng.sample(strata, extra))
    return {s: base + (s in bonus) for s in strata}


def draw(customers, total, previous, seed):
    rng = random.Random(seed)
    by_stratum = {s: sorted((c for c in customers if c["stratum"] == s), key=lambda c: c["slug"]) for s in sc.STRATA}
    strata = [s for s in sc.STRATA if by_stratum[s]]
    chosen = [c for c in customers if c["slug"] in previous]
    for s, k in targets(strata, total, rng).items():
        have = sum(1 for c in chosen if c["stratum"] == s)
        pool = [c for c in by_stratum[s] if c["slug"] not in previous]
        chosen += rng.sample(pool, max(0, min(k - have, len(pool))))
    return chosen


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--eval-dir", type=Path, default=BASE / "evaluation")
    parser.add_argument("--out-dir", type=Path, help="Default: <eval-dir>/annotation_second")
    parser.add_argument("--total", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_file = args.eval_dir / "evaluation_set.json"
    first_dir = args.eval_dir / "annotation"
    out_dir = args.out_dir or args.eval_dir / "annotation_second"
    selection_file = args.eval_dir / "second_reviewer.json"
    if not set_file.exists():
        raise SystemExit(f"{set_file} not found. Draw the sample with sample_customers.py first.")
    customers = json.loads(set_file.read_text(encoding="utf-8"))["customers"]

    previous = []
    if selection_file.exists():
        previous = [c["slug"] for c in json.loads(selection_file.read_text(encoding="utf-8"))["customers"]]
    if args.total < len(previous):
        raise SystemExit(f"{len(previous)} customers are already drawn; --total cannot be smaller.")

    chosen = draw(customers, args.total, set(previous), args.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(first_dir / "GUIDELINE.md", out_dir / "GUIDELINE.md")
    for c in chosen:
        shutil.copyfile(first_dir / f"{c['slug']}.md", out_dir / f"{c['slug']}.md")
        template = out_dir / f"{c['slug']}.json"
        if not template.exists():
            template.write_text(
                json.dumps(sc.annotation_template(c["customer"], c["stratum"]), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        print(f"{'kept' if c['slug'] in previous else 'new '}  {c['stratum']:<7} {c['customer']}")

    selection_file.write_text(
        json.dumps(
            {
                "updated": dt.datetime.now().isoformat(timespec="seconds"),
                "seed": args.seed,
                "total": args.total,
                "customers": [{k: c[k] for k in ("customer", "slug", "stratum")} for c in chosen],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"{len(chosen)} customers in {out_dir}; selection recorded in {selection_file}")


if __name__ == "__main__":
    main()
