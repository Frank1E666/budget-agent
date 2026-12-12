"""Export frozen training evidence as JSON. Rates are percentages, differences are points.

Run python scripts/training_evidence.py from a checkout. No model, network or extra packages.
"""
import json
from math import isclose
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "docs/data"
# Each candidate has its own comparator. Round numbers are not a cumulative learning curve.
PAIRS = {
    1: ((1, "student-base-eval"), "student-sft-eval"),
    3: ((3, "eval-sft"), "eval-grpo"),
    5: ((4, "relabel"), "eval-grpo"),
    7: ((5, "eval-grpo"), "eval-grpo"),
    8: ((5, "eval-grpo"), "eval-grpo"),
    10: ((8, "eval-grpo"), "eval-grpo"),
}


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _comparisons(results: dict[int, dict]) -> dict[str, dict]:
    registry = json.loads((DATA / "comparisons.json").read_text(encoding="utf-8"))
    protocols = {row["data"]: row for row in registry}
    rows = {}
    for n, ((base_round, base_name), candidate_name) in PAIRS.items():
        path = f"round{n}/compare_eval.json"
        protocol = protocols[path]
        report = json.loads((DATA / path).read_text(encoding="utf-8"))
        base = results[base_round]["pools"][base_name]["splits"]["eval"]
        candidate = results[n]["pools"][candidate_name]["splits"]["eval"]
        count = report["paired_tasks"]
        attempts, remainder = divmod(base["attempts"], count)
        if remainder or report["unpaired_tasks"] or not isclose(
            candidate["pass@1"] - base["pass@1"], report["delta"]
        ):
            raise ValueError(f"{path}: inconsistent paired comparison")
        for key, pool in (("baseline", base), ("candidate", candidate)):
            if (pool["tasks"] != count or pool["attempts"] != attempts * count
                    or pool["ungraded_attempts"] != report["ungraded_attempts"][key]
                    or pool["pass@1"] != report[f"{key}_pass@1"]):
                raise ValueError(f"{path}: {key} differs from the held-out pool")
        low, high = report["ci95"]
        rows[str(n)] = {
            "baseline": 100 * base["pass@1"], "candidate": 100 * candidate["pass@1"],
            "delta": 100 * report["delta"], "low": 100 * low, "high": 100 * high,
            "paired_tasks": count, "attempts_per_task": attempts,
            "baseline_solved_tasks": base["solved_tasks"], "candidate_solved_tasks": candidate["solved_tasks"],
            "tasks_improved": report["tasks_improved"], "tasks_worse": report["tasks_worse"],
            "ungraded_attempts": report["ungraded_attempts"], "source": f"docs/data/{path}",
            # The generic pool verdict tests superiority. R8 has its own non-inferiority rule.
            "rule": protocol["rule"], "verdict": protocol["expect"],
        }
    return rows


def _metrics(n: int, result: dict) -> list[dict]:
    rows = _lines(DATA / f"round{n}/grpo_metrics.jsonl")
    if [row["step"] for row in rows] != list(range(result["grpo"]["steps"])):
        raise ValueError(f"R{n}: incomplete or out-of-order GRPO steps")
    return rows


def _timing(results: dict[int, dict]) -> dict:
    runs: dict = {}
    # R5 blocks for the whole rollout. R8 overlaps sampling and training.
    for n, wait_key in ((5, "rollout_seconds"), (8, "rollout_wait_seconds")):
        metrics = _metrics(n, results[n])
        stages = _lines(DATA / f"round{n}/steps.jsonl")
        seconds, = [s["seconds"] for s in stages if s["step"] == "grpo"]
        runs[str(n)] = {
            "seconds": seconds, "steps": len(metrics),
            "attempts": sum(row["attempts"] for row in metrics),
            "updates": sum(row["updates"] for row in metrics),
            "wait_seconds": round(sum(row[wait_key] for row in metrics), 1),
        }
    for key in ("steps", "attempts", "updates"):
        if runs["5"][key] != runs["8"][key]:
            raise ValueError(f"Unmatched GRPO workload: {key}")
    runs["saved_seconds"] = runs["5"]["seconds"] - runs["8"]["seconds"]
    runs["saved_pct"] = 100 * runs["saved_seconds"] / runs["5"]["seconds"]
    return runs


def _curve(result: dict) -> list[dict]:
    pools = json.loads((DATA / "round7/behaviour.json").read_text(encoding="utf-8"))
    batches = sorted((p for p in pools if "/grpo/step-" in p["pool"]), key=lambda p: p["pool"])
    points = []
    for row, batch in zip(_metrics(7, result), batches, strict=True):
        step = row["step"]
        if (not batch["pool"].endswith(f"/grpo/step-{step:04d}")
                or batch["attempts"] - batch["ungraded"] != row["graded"]
                or batch["resolved"] / row["graded"] != row["pass_rate"]):
            raise ValueError(f"R7: mismatched behaviour and metrics at step {step}")
        actions = sum(batch["tool_calls"].values())
        invalid = batch["tool_calls"].get("invalid_action", 0)
        points.append({
            "step": step, "invalid_actions": invalid, "actions": actions,
            "invalid_pct": 100 * invalid / actions, "pass_pct": 100 * row["pass_rate"],
            "entropy": row["entropy"] if row["kept_groups"] else None,
            "rollout_seconds": row["rollout_seconds"],
        })
    return points


def build() -> dict:
    results = {n: json.loads((DATA / f"round{n}/results.json").read_text(encoding="utf-8"))
               for n in (*PAIRS, 4)}
    return {"comparisons": _comparisons(results), "timing": _timing(results), "curve": _curve(results[7])}


if __name__ == "__main__":
    print(json.dumps(build(), allow_nan=False, indent=2))
