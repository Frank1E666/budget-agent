"""Rebuild the self-contained report from the frozen ledgers with Python 3.11+."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import finish_budget
import replay_patch_audit
import training_evidence

ROOT = Path(__file__).resolve().parents[1]
REPORT = "docs/coding-agent.html"
BUDGET = "docs/data/finish_budget.json"
TEMPLATE = "scripts/evidence.html"
REVISION = "cc4bcc0d28768f14fcb907eafb5ced3525115ce0"


def inputs(pools: dict, audit: dict) -> list[str]:
    files = {p["source"] for p in pools.values()}
    files.update(audit["sources"].values())
    files.update({audit["example"]["check_path"], "docs/data/comparisons.json",
                  "docs/data/selection/results.json", "docs/data/round10/original_check.json",
                  "docs/data/round7/behaviour.json"})
    for n in training_evidence.PAIRS:
        files.add(f"docs/data/round{n}/compare_eval.json")
    for n in (*training_evidence.PAIRS, 4):
        files.add(f"docs/data/round{n}/results.json")
    for n in (5, 7, 8):
        files.add(f"docs/data/round{n}/grpo_metrics.jsonl")
    for n in (5, 8):
        files.add(f"docs/data/round{n}/steps.jsonl")
    return sorted(files)


def render() -> tuple[dict[str, str], list[str]]:
    pools, audit, training = finish_budget.build(), replay_patch_audit.build(), training_evidence.build()
    sources = inputs(pools, audit)
    data = {"pools": pools, "audit": audit, "training": training, "revision": REVISION,
            "sha256": {p: sha256((ROOT / p).read_bytes()).hexdigest() for p in sources}}
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    template = (ROOT / TEMPLATE).read_text(encoding="utf-8")
    html = template.replace("%%ARCHIVE%%", payload.replace("<", r"\u003c"))
    return {REPORT: html, BUDGET: json.dumps(pools, indent=2, allow_nan=False) + "\n"}, sources


def bundle(path: Path, files: list[str]) -> None:
    scripts = ["finish_budget", "replay_patch_audit", "training_evidence", "build_evidence"]
    with ZipFile(path, "x", compression=ZIP_DEFLATED) as out:
        for name in [*files, TEMPLATE, "docs/FINISH_BUDGET.md", "docs/ANALYSIS_FINISH_SELECTOR.md",
                     *(f"scripts/{s}.py" for s in scripts)]:
            out.write(ROOT / name, name)
        out.writestr("README.txt", "Open docs/coding-agent.html offline. To verify, extract this archive "
                     "and run python -B scripts/build_evidence.py --check from its root (Python 3.11+, "
                     "standard library only). The ledgers are frozen. No inference or training is run.\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate derived outputs only")
    parser.add_argument("--check", action="store_true", help="check for stale outputs (default)")
    parser.add_argument("--bundle", type=Path, help="save a portable, reproducible zip to a new path")
    args = parser.parse_args()
    if args.write and args.check:
        parser.error("choose --write or --check")
    outputs, sources = render()
    for name, expected in outputs.items():
        path = ROOT / name
        if args.write:
            path.write_text(expected, encoding="utf-8", newline="\n")
        if not path.is_file() or path.read_bytes() != expected.encode():
            print(f"Out of date: {name}. Run python scripts/build_evidence.py --write")
            return 1
    if args.bundle:
        bundle(args.bundle, [*outputs, *sources])
    print(f"Verified {len(sources)} archived inputs and {len(outputs)} outputs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
