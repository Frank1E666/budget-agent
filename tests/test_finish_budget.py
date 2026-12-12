"""Independent exhaustive checks of both policies on small finite populations."""
import importlib.util
from itertools import permutations
import json
from pathlib import Path
from statistics import mean

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("finish_budget", ROOT / "scripts/finish_budget.py")
assert SPEC and SPEC.loader
fb = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fb)


def test_selector_is_lazy_and_never_needs_a_grade():
    def source():
        yield {"status": "stuck"}
        yield {"status": "finished"}
        pytest.fail("requested another sample")

    assert fb.first_finish(source(), 8) == ({"status": "finished"}, 2)
    assert fb.first_finish(source(), 1) == ({"status": "stuck"}, 1)
    assert fb.first_finish([{"status": "stuck"}, {"status": "max_steps"}], 2) == ({"status": "stuck"}, 2)


@pytest.mark.parametrize("flags", ["0000", "1111", "0100", "0110", "1011"])
def test_all_permutations_agree_with_both_rules_for_every_cap(flags):
    pool = [{"status": "finished" if flag == "1" else "stuck", "input_tokens": x, "output_tokens": y,
             "resolved": grade, "weak": i == 3}
            for i, (flag, x, y, grade) in enumerate(zip(flags, [1, 2, 5, 40], [15, 20, 1, 7],
                                                       [True, None, False, True], strict=True))]
    for cap in range(1, len(pool) + 1):
        measurements = []
        for perm in permutations(pool):
            full = perm[:cap]
            eligible = [r for r in full if r["status"] == "finished"] or full
            chosen, count = fb.first_finish(perm, cap)
            record = {"visits": count, "finish": int(chosen["status"] == "finished"),
                      "low": int(chosen["resolved"] is True), "high": int(chosen["resolved"] is not False),
                      "strict": int(chosen["resolved"] is True and not chosen["weak"]),
                      "batch_pass": mean(r["resolved"] is True for r in eligible)}
            for field in ("input_tokens", "output_tokens"):
                record["early_" + field] = sum(r[field] for r in full[:count])
                record["full_" + field] = sum(r[field] for r in full)
            measurements.append(record)
        observed = {key: mean(r[key] for r in measurements) for key in measurements[0]}
        assert observed.pop("batch_pass") == pytest.approx(observed["low"])
        assert fb.expected(pool, cap) == pytest.approx(observed)


def test_ledger_requires_distinct_complete_samples_and_sorts_by_sample(tmp_path):
    lines = (fb.SELECTION / "round10_eval.jsonl").read_text(encoding="utf-8").splitlines()
    task = json.loads(lines[0])["task_id"]
    same = [s for s in lines if json.loads(s)["task_id"] == task]
    path = tmp_path / "pool.jsonl"
    path.write_text("\n".join(reversed(same)), encoding="utf-8")
    assert [r["sample"] for r in fb.read_tasks(path)[task]] == list(range(8))
    for invalid in (same[1:], same[1:] + [same[1]]):
        path.write_text("\n".join(invalid), encoding="utf-8")
        with pytest.raises(ValueError, match="samples"):
            fb.read_tasks(path)


def test_all_archives_keep_the_ungraded_and_reconcile_fixed_order():
    data = fb.build()
    assert len(data) == 6
    for pool in data.values():
        assert pool["tasks"] == 96
        curve = pool["curve"]
        assert [r["full_attempts"] for r in curve] == list(range(96, 769, 96))
        assert curve[0]["attempts"] == 96
        assert curve[0]["saved_input_tokens"] == 0
        assert all(a["attempts"] <= b["attempts"] for a, b in zip(curve[:-1], curve[1:], strict=True))
        if pool["ungraded"] == 0:
            assert curve[-1]["low"] == curve[-1]["high"] == pytest.approx(pool["graded_only"])
    five = data["round5"]["curve"][-1]
    assert five["full_input_tokens"] == 161035949
    assert five["fixed"]["unknown"] == 2
    assert (five["low"], five["high"]) == pytest.approx((0.20009, 0.21181), abs=0.00001)
    ten = data["round10"]["curve"][-1]
    assert ten["attempts"] == pytest.approx(402.15)
    assert ten["strict"] == pytest.approx(0.15373263888888888)
    assert ten["fixed"] == {"attempts": 420, "passes": 18, "strict_passes": 15, "unknown": 0,
                            "input_tokens": 114362791, "output_tokens": 446609}
    picks = data["round10"]["fixed_picks"]
    assert sum(r["visits"] for r in picks) == ten["fixed"]["attempts"]
    assert sum(r["resolved"] for r in picks) == ten["fixed"]["passes"]
