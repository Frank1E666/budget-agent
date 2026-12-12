"""Finite-pool replay of sequential first-finish selection. See docs/FINISH_BUDGET.md."""
from collections.abc import Iterable
from itertools import islice
import json
from math import comb, fsum, isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SELECTION = ROOT / "docs/data/selection"
AUDIT = ROOT / "docs/data/round10/original_check.json"
POOLS = {"round10": "round10_eval", "sft_round4": "round4_relabel_sft",
         **{f"round{i}": f"round{i}_eval" for i in (5, 7, 8, 9)}}


def first_finish(attempts: Iterable[dict], cap: int) -> tuple[dict, int]:
    """Pick online using status alone. Do not request a successor once finished."""
    first = None
    for count, row in enumerate(islice(attempts, cap), 1):
        if first is None:
            first = row
        if row["status"] == "finished":
            return row, count
    if first is None:
        raise ValueError("need at least one attempt")
    return first, count


def read_tasks(path: Path) -> dict[str, list[dict]]:
    tasks: dict[str, list[dict]] = {}
    outcomes = {"resolved": True, "unresolved": False, "infrastructure_error": None}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if (row["split"] != "eval" or row["status"] not in {"finished", "stuck", "max_steps"}
                or row["resolved"] is not outcomes[row["evaluation_status"]]
                or min(row["input_tokens"], row["output_tokens"]) < 0):
            raise ValueError(f"{path.name}: unexpected evaluation record")
        tasks.setdefault(row["task_id"], []).append(row)
    for task, rows in tasks.items():
        rows.sort(key=lambda r: r["sample"])
        if [r["sample"] for r in rows] != list(range(8)):
            raise ValueError(f"{task}: expected exactly samples 0..7")
    return dict(sorted(tasks.items()))


def expected(rows: list[dict], cap: int) -> dict:
    """Exact expectation for a single task under a uniform permutation without replacement."""
    n = len(rows)
    if not 1 <= cap <= n:
        raise ValueError("cap must be between one and pool size")
    done = [r for r in rows if r["status"] == "finished"]
    other = [r for r in rows if r["status"] != "finished"]
    # P(no finish in the first j); visiting j+1 requires surviving j.
    survival = [comb(len(other), j) / comb(n, j) for j in range(cap + 1)]
    hit, visits = 1 - survival[-1], fsum(survival[:-1])
    result = {"visits": visits, "finish": hit}
    for field in ("input_tokens", "output_tokens"):
        # A high-cost attempt may correlate with status. Weight each stratum separately.
        result["full_" + field] = cap * sum(r[field] for r in rows) / n
        result["early_" + field] = fsum(
            weight * sum(r[field] for r in group) / len(group)
            for weight, group in ((hit, done), (visits - hit, other)) if group
        )
    selected = [(row, probability / len(group))
                for probability, group in ((hit, done), (survival[-1], other)) for row in group]
    result["low"] = fsum(w for r, w in selected if r["resolved"] is True)
    result["high"] = fsum(w for r, w in selected if r["resolved"] is not False)
    result["strict"] = fsum(w for r, w in selected if r["resolved"] and not r.get("weak"))
    return result


def replay(tasks: dict[str, list[dict]], cap: int, *, audited: bool) -> dict:
    stats = [expected(rows, cap) for rows in tasks.values()]
    n = len(stats)
    totals = {key: fsum(row[key] for row in stats) for key in stats[0]}
    out: dict = {"cap": cap, "attempts": totals["visits"], "full_attempts": n * cap,
           "finish_probability": totals["finish"] / n,
           "low": totals["low"] / n, "high": totals["high"] / n,
           "strict": totals["strict"] / n if audited else None}
    for field in ("input_tokens", "output_tokens"):
        for prefix in ("early_", "full_"):
            out[prefix + field] = totals[prefix + field]
        out["saved_" + field] = 1 - totals["early_" + field] / totals["full_" + field]
    fixed = [first_finish(rows, cap) for rows in tasks.values()]
    visited = [r for rows, (_, count) in zip(tasks.values(), fixed, strict=True) for r in rows[:count]]
    out["fixed"] = {"attempts": len(visited),
                    "input_tokens": sum(r["input_tokens"] for r in visited),
                    "output_tokens": sum(r["output_tokens"] for r in visited),
                    "passes": sum(row["resolved"] is True for row, _ in fixed),
                    "strict_passes": sum(bool(r["resolved"]) and not r.get("weak") for r, _ in fixed)
                    if audited else None,
                    "unknown": sum(row["resolved"] is None for row, _ in fixed)}
    return out


def build() -> dict:
    published = {r["pool"]: r for r in json.loads((SELECTION / "results.json").read_text(encoding="utf-8"))}
    weak = json.loads(AUDIT.read_text(encoding="utf-8"))["weak_patches"]
    pools: dict = {}
    reference: set[str] | None = None
    for name, stem in POOLS.items():
        path = SELECTION / (stem + ".jsonl")
        tasks = read_tasks(path)
        if reference is None:
            reference = set(tasks)
        if len(tasks) != 96 or set(tasks) != reference:
            raise ValueError(f"{name}: different evaluation tasks")
        audited = name == "round10"
        if audited:
            for review in weak:
                row = tasks[review["task_id"]][review["sample"]]
                if not row["resolved"] or row.get("weak"):
                    raise ValueError("review must match a unique passing attempt")
                row["weak"] = True
        # Verify the *previous* graded-only analysis separately. No rows dropped in replay().
        graded = [[r for r in rows if r["resolved"] is not None] for rows in tasks.values()]
        for key, k in (("pass@1", 1), ("selector", 8)):
            old = fsum(expected(rows, min(k, len(rows)))["low"] for rows in graded) / len(tasks)
            if not isclose(old, published[name][key], abs_tol=1e-12):
                raise ValueError(f"{name}: historical {key} mismatch")
        pools[name] = {
            "source": path.relative_to(ROOT).as_posix(), "tasks": len(tasks),
            "ungraded": sum(8 - len(rows) for rows in graded),
            "no_finish": sum(all(r["status"] != "finished" for r in rows) for rows in tasks.values()),
            "weak": len(weak) if audited else None, "graded_only": published[name]["selector"],
            "curve": [replay(tasks, k, audited=audited) for k in range(1, 9)],
        }
        if audited:
            picks = []
            for task, rows in tasks.items():
                choice, visits = first_finish(rows, 8)
                picks.append({"task_id": task, "visits": visits, "sample": choice["sample"],
                              "status": choice["status"], "resolved": choice["resolved"],
                              "weak": choice.get("weak", False)})
            pools[name]["fixed_picks"] = picks
    return pools


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, allow_nan=False, indent=2))
