"""Merge manually exported Search Explorer pages into one dataset file.

Save each page's JSON result as its own file (e.g. pages/p001.json, p002.json ...)
and run:

    python merge_pages.py pages --out visit_reports.json

Accepts {"value": [...]} pages or bare lists. Duplicates (same "key") are dropped.
Prints the last key so you can build the next Search Explorer query:

    {"search":"*","filter":"source_record_type eq 'visit_report' and key gt '<LAST KEY>'",
     "orderby":"key asc","top":1000}
"""

import argparse
import json
import sys
from pathlib import Path


def load_page(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(data, dict):
        data = data.get("value", [])
    return data


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("source", type=Path, help="Folder of page files, or a single file.")
    parser.add_argument("--out", type=Path, default=Path("visit_reports.json"))
    args = parser.parse_args()

    files = sorted(args.source.glob("*.json")) if args.source.is_dir() else [args.source]
    if not files:
        raise SystemExit("No .json files found.")

    docs = {}
    for path in files:
        page = load_page(path)
        before = len(docs)
        for doc in page:
            doc = {k: v for k, v in doc.items() if not k.startswith("@search")}
            docs[doc["key"]] = doc
        print(f"{path.name}: {len(page)} documents, {len(docs) - before} new")

    ordered = [docs[k] for k in sorted(docs)]
    args.out.write_text(json.dumps({"value": ordered}, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(ordered)} documents to {args.out}")
    print(f"Last key: {ordered[-1]['key']}")


if __name__ == "__main__":
    main()