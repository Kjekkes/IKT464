"""Run the evaluation grid: customers x deployments x modes x repeats.

Frozen sample (the real evaluation):
    python run_evaluation.py --eval-set evaluation/evaluation_set.json --data-file uk_foundry_dataset.json

Development, on named customers:
    python run_evaluation.py --data-file dev_sample.json --customer "CUSTOMER A" --customer "CUSTOMER B" \
        --out-dir evaluation/runs_dev --repeats 1

Check the job list and prompt sizes without calling the model:
    python run_evaluation.py ... --dry-run

One JSON file is written per job under --out-dir (customer, deployment, mode, repeat),
holding the model's findings, operational metrics and call metadata. Existing result
files are skipped, so an interrupted run resumes where it stopped. Failures go to
errors.jsonl and are retried on the next invocation. manifest.json records the
prompt/schema hashes and settings of every invocation.
"""

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

import customer_report as cr
import llm_analysis as la
import sample_customers as sc

BASE = Path(__file__).parent
DEFAULT_EVAL_SET = BASE / "evaluation" / "evaluation_set.json"
DEFAULT_OUT_DIR = BASE / "evaluation" / "runs"
MODES = ["combined", "metadata", "text"]
DEFAULT_MAX_INPUT_TOKENS = 700_000  # conservative estimate; the deployments have about 1M context
LOCK = threading.Lock()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def safe_name(text):
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-")


def default_deployments():
    a = os.environ.get("AZURE_OPENAI_DEPLOYMENT_A")
    b = os.environ.get("AZURE_OPENAI_DEPLOYMENT_B")
    if a and b:
        return [a, b]
    single = os.environ.get("AZURE_OPENAI_DEPLOYMENT")
    return [single] if single else []


def estimate_tokens(text):
    try:
        import tiktoken

        return len(tiktoken.get_encoding("o200k_base").encode(text, disallowed_special=()))
    except Exception:
        return len(text) // 3


def select_customers(args, reports):
    """Return [{customer, slug, stratum, reports}] in a stable order."""
    by_name = sc.group_by_customer([r for r in reports if r["record_type"] in args.record_types])
    chosen = []
    used = set()
    if args.customer:
        for query in args.customer:
            names = sorted(n for n in by_name if query.lower() in n.lower())
            if not names:
                raise SystemExit(f"No customer matches {query!r}.")
            if len(names) > 1 and query.lower() not in {n.lower() for n in names}:
                raise SystemExit(f"{query!r} is ambiguous: {names[:8]}")
            name = next((n for n in names if n.lower() == query.lower()), names[0])
            if name not in {c["customer"] for c in chosen}:
                chosen.append(
                    {
                        "customer": name,
                        "slug": sc.slug_for(name, used),
                        "stratum": None,
                        "reports": sc.eval_reports(by_name[name]),
                    }
                )
        return chosen

    if not args.eval_set.exists():
        raise SystemExit(f"{args.eval_set} not found. Run sample_customers.py first, or pass --customer.")
    spec = json.loads(args.eval_set.read_text(encoding="utf-8"))
    if args.data_file.name != spec["data_file"] or sha256_file(args.data_file) != spec["data_file_sha256"]:
        if not args.allow_data_mismatch:
            raise SystemExit(
                f"{args.data_file} is not the file the sample was drawn from ({spec['data_file']}). "
                "Pass --allow-data-mismatch to run anyway."
            )
    for entry in spec["customers"]:
        keys = set(entry["report_keys"])
        found = [r for r in sc.eval_reports(by_name.get(entry["customer"], [])) if r["key"] in keys]
        if len(found) != len(keys):
            raise SystemExit(
                f"{entry['customer']}: {len(found)} of {len(keys)} frozen reports found in the data file."
            )
        chosen.append(
            {"customer": entry["customer"], "slug": entry["slug"], "stratum": entry["stratum"], "reports": found}
        )
    return chosen


def build_jobs(customers, deployments, modes, repeats):
    jobs = []
    for repeat in range(1, repeats + 1):
        for c in customers:
            for deployment in deployments:
                for mode in modes:
                    job_id = f"{c['slug']}__{safe_name(deployment)}__{mode}__r{repeat:02d}"
                    jobs.append({"id": job_id, "customer": c, "deployment": deployment, "mode": mode, "repeat": repeat})
    return jobs


def log(message):
    with LOCK:
        print(message, flush=True)


def append_error(out_dir, job, error, attempts):
    entry = {
        "time": dt.datetime.now().isoformat(timespec="seconds"),
        "job": job["id"],
        "error": error,
        "attempts": attempts,
    }
    with LOCK, open(out_dir / "errors.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def run_job(job, client, args, out_dir):
    c = job["customer"]
    target = out_dir / f"{job['id']}.json"
    started = dt.datetime.now().isoformat(timespec="seconds")
    attempts = 0
    last_error = None
    while attempts <= args.retries:
        attempts += 1
        try:
            parsed, meta = la.request_analysis(
                c["customer"], c["reports"], cr.FLAG_FIELDS,
                deployment=job["deployment"], mode=job["mode"], client=client,
            )
        except la.AnalysisError as exc:
            last_error = str(exc)
            if "context_length" in last_error or "maximum context" in last_error:
                break
            if attempts <= args.retries:
                time.sleep(min(60, 2 ** attempts * 2))
            continue
        evaluation = parsed.pop("_evaluation")
        record = {
            "job": {
                "id": job["id"],
                "customer": c["customer"],
                "slug": c["slug"],
                "stratum": c["stratum"],
                "deployment": job["deployment"],
                "mode": job["mode"],
                "repeat": job["repeat"],
                "report_keys": [r["key"] for r in c["reports"]],
                "report_links": {r["key"]: r["url"] for r in c["reports"]},
                "report_periods": {r["key"]: la._period_label(r["date"]) for r in c["reports"]},
            },
            "status": "ok",
            "started": started,
            "attempts": attempts,
            "meta": meta,
            "evaluation": evaluation,
            "findings": parsed,
        }
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(target)
        return True, f"ok {evaluation['latency_seconds']}s, {evaluation['prompt_tokens']} prompt tokens"
    append_error(out_dir, job, last_error, attempts)
    return False, f"FAILED after {attempts} attempt(s): {last_error[:200]}"


def write_manifest(out_dir, args, customers, deployments, modes):
    path = out_dir / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"invocations": []}
    try:
        import openai

        openai_version = openai.__version__
    except ImportError:
        openai_version = None
    manifest["invocations"].append(
        {
            "time": dt.datetime.now().isoformat(timespec="seconds"),
            "data_file": args.data_file.name,
            "data_file_sha256": sha256_file(args.data_file),
            "eval_set": None if args.customer else args.eval_set.name,
            "customers": [c["customer"] for c in customers],
            "deployments": deployments,
            "modes": modes,
            "repeats": args.repeats,
            "system_prompt_sha256": sha256_text(la.SYSTEM_PROMPT),
            "schema_sha256": sha256_text(json.dumps(la.FINDINGS_SCHEMA, sort_keys=True)),
            "api_version": os.environ.get("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"),
            "reasoning_effort": {d: la.reasoning_effort_for(d) for d in deployments},
            "temperature": "provider default (not set)",
            "max_tokens": "provider default (not set)",
            "openai_sdk": openai_version,
        }
    )
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def print_plan(customers, jobs, todo, max_input_tokens):
    price = la._price_per_1k("AZURE_OPENAI_PRICE_PER_1K_PROMPT")
    print(f"{'customer':<42}{'reports':>8}{'combined':>10}{'metadata':>10}{'text':>10}   (estimated input tokens)")
    for c in customers:
        est = {
            m: estimate_tokens(la.SYSTEM_PROMPT + la.build_customer_sequence_text(c["customer"], c["reports"], cr.FLAG_FIELDS, mode=m))
            for m in MODES
        }
        c["est"] = est
        flag = "  TOO LONG" if max_input_tokens and max(est.values()) > max_input_tokens else ""
        print(f"{c['customer'][:40]:<42}{len(c['reports']):>8}{est['combined']:>10}{est['metadata']:>10}{est['text']:>10}{flag}")
    total_tokens = sum(j["customer"]["est"][j["mode"]] for j in todo)
    print(f"\nJobs: {len(jobs)} total, {len(jobs) - len(todo)} already done, {len(todo)} to run")
    print(f"Estimated input tokens for the jobs to run: {total_tokens:,}")
    if price is not None:
        print(f"Estimated input cost: ${total_tokens / 1000 * price:,.2f} (completion tokens not included)")


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-file", type=Path, required=True)
    parser.add_argument("--eval-set", type=Path, default=DEFAULT_EVAL_SET)
    parser.add_argument("--customer", action="append", default=[], metavar="NAME",
                        help="Run these customers (substring match) instead of the frozen sample. Repeatable.")
    parser.add_argument("--allow-data-mismatch", action="store_true")
    parser.add_argument("--record-types", nargs="+", default=sc.DEFAULT_RECORD_TYPES, metavar="TYPE")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--deployments", nargs="+", metavar="NAME",
                        help="Default: AZURE_OPENAI_DEPLOYMENT_A and _B, else AZURE_OPENAI_DEPLOYMENT.")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--retries", type=int, default=2, help="Extra attempts per job after a failure.")
    parser.add_argument("--max-input-tokens", type=int, default=DEFAULT_MAX_INPUT_TOKENS,
                        help="Skip jobs whose estimated input exceeds this (logged as errors). "
                        "The estimate is conservative (about 1.3x the real count). 0 disables the guard.")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan and input sizes; no model calls.")
    args = parser.parse_args(argv)

    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    deployments = args.deployments or default_deployments()
    if not deployments:
        raise SystemExit("No deployment configured. Set AZURE_OPENAI_DEPLOYMENT (or _A and _B), or pass --deployments.")

    reports = cr.load_reports(args.data_file)
    customers = select_customers(args, reports)
    jobs = build_jobs(customers, deployments, args.modes, args.repeats)
    out_dir = args.out_dir
    todo = [j for j in jobs if not (out_dir / f"{j['id']}.json").exists()]

    if args.dry_run:
        print_plan(customers, jobs, todo, args.max_input_tokens)
        return

    if args.max_input_tokens:
        kept = []
        for j in todo:
            c = j["customer"]
            text = la.SYSTEM_PROMPT + la.build_customer_sequence_text(c["customer"], c["reports"], cr.FLAG_FIELDS, mode=j["mode"])
            if estimate_tokens(text) > args.max_input_tokens:
                out_dir.mkdir(parents=True, exist_ok=True)
                append_error(out_dir, j, f"skipped: estimated input exceeds {args.max_input_tokens} tokens", 0)
                log(f"skip {j['id']}: too long")
            else:
                kept.append(j)
        todo = kept

    out_dir.mkdir(parents=True, exist_ok=True)
    write_manifest(out_dir, args, customers, deployments, args.modes)
    log(f"{len(jobs)} jobs, {len(jobs) - len(todo)} done or skipped, {len(todo)} to run -> {out_dir}")
    if not todo:
        return

    client, error = la._build_client(max_retries=5)
    if client is None:
        raise SystemExit(f"Cannot call the model: {error}")

    done = failed = 0
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers))
    futures = {executor.submit(run_job, j, client, args, out_dir): j for j in todo}
    try:
        for n, future in enumerate(concurrent.futures.as_completed(futures), 1):
            ok, message = future.result()
            done += ok
            failed += not ok
            log(f"[{n}/{len(todo)}] {futures[future]['id']}: {message}")
    except KeyboardInterrupt:
        executor.shutdown(wait=False, cancel_futures=True)
        log("Interrupted. Re-run the same command to resume.")
        raise SystemExit(130)
    executor.shutdown()
    log(f"Finished: {done} ok, {failed} failed. See {out_dir / 'errors.jsonl'} for failures.")


if __name__ == "__main__":
    main()