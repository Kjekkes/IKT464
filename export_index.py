"""Dump documents from an Azure AI Search index to a JSON file.

The output has the same shape as the Search Explorer dumps ({"value": [...]}),
so customer_report.py and sample_customers.py can read it with --data-file.

Environment (or .env):
    AZURE_SEARCH_ENDPOINT   e.g. https://<service>.search.windows.net
    AZURE_SEARCH_API_KEY    a query key is enough (read-only)
    AZURE_SEARCH_INDEX      name of the index to export

    python export_index.py --filter "source_record_type eq 'visit_report'" --out visit_reports.json

Paging uses "key gt <last key>" with orderby, so it is not limited by the
100,000-result $skip cap. The key field must be sortable and filterable.
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

API_VERSION = "2024-07-01"
MAX_PAGE = 1000


def post(url, api_key, body, retries=5):
    data = json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json", "api-key": api_key}
    for attempt in range(retries):
        request = urllib.request.Request(url, data=data, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 503) and attempt < retries - 1:
                time.sleep(2**attempt)
                continue
            detail = exc.read().decode("utf-8", "replace")
            raise SystemExit(f"Search request failed ({exc.code}): {detail}")
        except urllib.error.URLError as exc:
            if attempt < retries - 1:
                time.sleep(2**attempt)
                continue
            raise SystemExit(f"Could not reach the search service: {exc}")


def is_vector(value):
    return (
        isinstance(value, list)
        and len(value) >= 100
        and all(isinstance(x, (int, float)) for x in value[:5])
    )


def clean(doc, keep_vectors):
    return {
        k: v
        for k, v in doc.items()
        if not k.startswith("@search") and (keep_vectors or not is_vector(v))
    }


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=Path("visit_reports.json"))
    parser.add_argument("--filter", help="OData filter, e.g. \"source_record_type eq 'visit_report'\"")
    parser.add_argument("--select", help="Comma-separated fields to return (default: all).")
    parser.add_argument("--page-size", type=int, default=MAX_PAGE)
    parser.add_argument("--keep-vectors", action="store_true", help="Keep embedding fields.")
    args = parser.parse_args()

    endpoint = os.environ.get("AZURE_SEARCH_ENDPOINT", "").rstrip("/")
    api_key = os.environ.get("AZURE_SEARCH_API_KEY")
    index = os.environ.get("AZURE_SEARCH_INDEX")
    if not endpoint or not api_key or not index:
        raise SystemExit("Set AZURE_SEARCH_ENDPOINT, AZURE_SEARCH_API_KEY and AZURE_SEARCH_INDEX.")

    url = f"{endpoint}/indexes/{index}/docs/search?api-version={API_VERSION}"
    page_size = min(args.page_size, MAX_PAGE)

    count_body = {"search": "*", "count": True, "top": 0}
    if args.filter:
        count_body["filter"] = args.filter
    total = post(url, api_key, count_body).get("@odata.count")
    print(f"Documents matching: {total}")

    last_key = None
    written = 0
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write('{"value": [\n')
        while True:
            clauses = []
            if args.filter:
                clauses.append(f"({args.filter})")
            if last_key is not None:
                clauses.append("key gt '" + last_key.replace("'", "''") + "'")
            body = {"search": "*", "orderby": "key asc", "top": page_size}
            if clauses:
                body["filter"] = " and ".join(clauses)
            if args.select:
                body["select"] = args.select
            docs = post(url, api_key, body).get("value", [])
            if not docs:
                break
            for doc in docs:
                fh.write(("," if written else "") + json.dumps(clean(doc, args.keep_vectors), ensure_ascii=False) + "\n")
                written += 1
            last_key = docs[-1]["key"]
            print(f"  {written} / {total}", flush=True)
            if len(docs) < page_size:
                break
        fh.write("]}\n")

    print(f"Wrote {written} documents to {args.out}")
    if total is not None and written != total:
        print(f"Warning: expected {total} documents but wrote {written}.")


if __name__ == "__main__":
    main()