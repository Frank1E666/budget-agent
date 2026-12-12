"""Join the archived round 8 SWE-smith evidence. No patches or checks are executed.

Run python scripts/replay_patch_audit.py from any directory. The output links
each classified deviation back to the attempt, review and regrade (1-based
line numbers). Exact and equivalent counts are only archived in aggregate.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "attempts": "docs/data/selection/round8_eval.jsonl",
    "audit": "docs/data/round8/original_check.json",
    "checks": "docs/data/round8/hidden_regrade.json",
    "results": "docs/data/round8/results.json",
    "strict": "docs/data/round8/compare_eval_weak_strong_mild.json",
}
EXAMPLE = ("msiemens__tinydb.10644a0e.func_basic__xewv2osl", 0)
Key = tuple[str, int]


def _index(rows: Iterable[tuple[int, dict]]) -> dict[Key, dict]:
    indexed: dict[Key, dict] = {}
    for line, row in rows:
        key = (row["task_id"], row["sample"])
        if key in indexed:
            raise ValueError(f"duplicate attempt {key} at line {line}")
        indexed[key] = {**row, "line": line}
    return indexed


def _report(text: str, field: str) -> tuple[dict, dict[Key, dict]]:
    report = json.loads(text)
    # Each archived report contains a single list of records with task_id.
    lines = (text.count("\n", 0, m.start()) + 1 for m in re.finditer(r'"task_id"\s*:', text))
    return report, _index(zip(lines, report[field], strict=True))


def build() -> dict:
    """Reconcile the frozen, equally sampled pool and its post-hoc sensitivity analysis."""
    raw = {name: (ROOT / path).read_text(encoding="utf-8") for name, path in SOURCES.items()}
    attempts = _index((i, json.loads(s)) for i, s in enumerate(raw["attempts"].splitlines(), 1))
    audit, weak = _report(raw["audit"], "weak_patches")
    hidden, checks = _report(raw["checks"], "attempts")
    pool = json.loads(raw["results"])["pools"]["eval-grpo"]
    split = pool["splits"]["eval"]
    tasks = {task for task, _ in attempts}
    samples = {sample for _, sample in attempts}
    if (len(tasks) != split["tasks"] or len(attempts) != split["attempts"]
            or len(tasks) * len(samples) != len(attempts) or split["ungraded_attempts"]):
        raise ValueError("expected complete, balanced round 8 evaluation")

    resolved = {key for key, row in attempts.items() if row["resolved"]}
    for key, row in attempts.items():
        status = "resolved" if key in resolved else "unresolved"
        if row["split"] != "eval" or row["evaluation_status"] != status:
            raise ValueError(f"inconsistent evaluation status for {key}")
    if (pool["evaluation_statuses"] != {"resolved": len(resolved), "unresolved": len(attempts) - len(resolved)}
            or len(resolved) / len(attempts) != split["pass@1"]):
        raise ValueError("attempt outcomes disagree with published results")

    controls = hidden["checks"]
    if any(c != {"original": "pass", "buggy": "fail"} for c in controls.values()):
        raise ValueError("invalid hidden check controls")
    if checks.keys() != {key for key in resolved if key[0] in controls}:
        raise ValueError("hidden checks must cover exactly the resolved attempts with controls")
    hidden_pool, = hidden["summary"]
    counts = Counter(row["result"] for row in checks.values())
    totals = {status: counts[status] for status in ("pass", "fail", "timeout")}
    if (any(row["pool"] != hidden_pool for row in checks.values())
            or sum(totals.values()) != len(checks)
            or hidden["summary"][hidden_pool] != {"checked": len(checks), **totals, "patch_failed": 0}):
        raise ValueError("hidden check outcomes disagree with regrade summary")

    # Only in this archive do the non-passing checks and reviewed deviations
    # cover the same keys. Severity comes from the review, never from a timeout.
    if weak.keys() != {key for key, row in checks.items() if row["result"] != "pass"}:
        raise ValueError("review and hidden check attempt IDs differ")
    review = audit["pools"]["round8_eval-grpo"]
    levels = Counter(row["kind"] for row in weak.values())
    exact, equivalent = review["restores_original_exactly"], review["equivalent_residual"]
    if (review["resolved"] != len(resolved) or exact + equivalent + len(weak) != len(resolved)
            or levels != {"mild": review["weak_mild"], "strong": review["weak_strong"]}):
        raise ValueError("review classifications disagree with resolved counts")
    patches = []
    for key, row in weak.items():
        check = checks[key]
        if row["pool"] != "round8_eval-grpo" or row["evidence"] != f"hidden check {check['result']}":
            raise ValueError(f"review evidence mismatch for {key}")
        patches.append({
            "task_id": key[0], "sample": key[1], "reason": row["reason"], "level": row["kind"],
            "check": check["result"], "attempt_line": attempts[key]["line"],
            "audit_line": row["line"], "check_line": check["line"],
        })

    strict = len(resolved - weak.keys()) / len(attempts)
    if strict != json.loads(raw["strict"])["candidate_pass@1"]:
        raise ValueError("strict pass@1 disagrees with archived sensitivity analysis")
    summary = {
        "tasks": len(tasks), "attempts": len(attempts), "resolved": len(resolved),
        "exact": exact, "equivalent": equivalent, "mild": levels["mild"], "strong": levels["strong"],
        "weak": len(weak), "weak_tasks": len({task for task, _ in weak}),
        "hidden": totals, "hidden_total": len(checks),
        "pass_at_1": len(resolved) / len(attempts), "strict_pass_at_1": strict,
    }
    check_path = f"tasks/hidden_checks/{EXAMPLE[0]}.py"
    fields = ("status", "resolved", "steps", "input_tokens", "output_tokens", "elapsed_seconds")
    example = {
        **next(p for p in patches if (p["task_id"], p["sample"]) == EXAMPLE),
        **{field: attempts[EXAMPLE][field] for field in fields},
        **controls[EXAMPLE[0]], "check_path": check_path,
        "check_source": (ROOT / check_path).read_text(encoding="utf-8"),
    }
    return {"summary": summary, "weak_patches": patches, "example": example, "sources": SOURCES}


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
