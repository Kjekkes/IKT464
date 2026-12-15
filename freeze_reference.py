"""Freeze the first-round reference annotations before the second annotation round.

    python freeze_reference.py            record checksums of evaluation/annotation/*.json
    python freeze_reference.py --check    list files that changed since they were frozen

The checksums go to evaluation/reference_freeze.json, and the files are made read-only so
they are not edited by accident. The second round (evaluation/annotation_second/) is done
without opening the first-round files. annotator_agreement.py and score_runs.py warn if the
first round no longer matches. A deliberate correction is still possible: clear the
read-only flag, edit, freeze again, and state the reason in the report.
"""

import argparse
import datetime as dt
import hashlib
import json
import stat
import sys
from pathlib import Path

import score_runs as sr

BASE = Path(__file__).parent
DEFAULT_FOLDER = BASE / "evaluation" / "annotation"
FREEZE_FILE = BASE / "evaluation" / "reference_freeze.json"


def checksums(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.glob("*.json"))}


def changed_files(folder=DEFAULT_FOLDER, freeze_file=FREEZE_FILE):
    """Files that differ from the frozen checksums, or None if nothing is frozen."""
    if not freeze_file.exists():
        return None
    frozen = json.loads(freeze_file.read_text(encoding="utf-8"))["files"]
    now = checksums(folder)
    return sorted(name for name in frozen.keys() | now.keys() if frozen.get(name) != now.get(name))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--folder", type=Path, default=DEFAULT_FOLDER)
    parser.add_argument("--freeze-file", type=Path, default=FREEZE_FILE)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    if args.check:
        changed = changed_files(args.folder, args.freeze_file)
        if changed is None:
            raise SystemExit(f"{args.freeze_file} not found; nothing is frozen yet.")
        print("Unchanged since frozen." if not changed else f"Changed since frozen: {changed}")
        return

    files = checksums(args.folder)
    _, incomplete = sr.load_references(args.folder, {Path(name).stem for name in files})
    if incomplete:
        raise SystemExit(f"Not complete, finish these first: {incomplete}")
    args.freeze_file.write_text(
        json.dumps(
            {"frozen": dt.datetime.now().isoformat(timespec="seconds"), "folder": args.folder.name, "files": files},
            indent=2,
        ),
        encoding="utf-8",
    )
    for name in files:
        path = args.folder / name
        path.chmod(path.stat().st_mode & ~stat.S_IWRITE)
    print(f"Froze {len(files)} files in {args.folder}; checksums in {args.freeze_file}")


if __name__ == "__main__":
    main()
