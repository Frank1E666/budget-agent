"""Cross-check the public training summary against archived attempts and action counts."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


evidence = script("training_evidence")


def test_cli_matches_the_frozen_protocols(tmp_path):
    output = subprocess.check_output([sys.executable, ROOT / "scripts/training_evidence.py"], cwd=tmp_path)
    data = json.loads(output)
    assert data == evidence.build()
    table = script("results_table")
    reports = {f"docs/data/{r['data']}": r for r in table.load()}
    assert set(data["comparisons"]) == {"1", "3", "5", "7", "8", "10"}
    for n, row in data["comparisons"].items():
        report = reports[row["source"]]
        for key in ("baseline", "candidate", "delta", "low", "high", "rule"):
            assert row[key] == report[key]
        assert row["verdict"] == table.verdict(report)
        assert row["paired_tasks"] == 96
        assert row["attempts_per_task"] == (4 if n in {"1", "3"} else 8)


@pytest.mark.parametrize(("n", "base"), [(5, 4), (7, 5), (8, 5), (10, 8)])
def test_replay_paired_means_and_bootstrap_intervals_where_attempts_survive(n, base):
    selection = ROOT / "docs/data/selection"
    baseline = "round4_relabel_sft.jsonl" if base == 4 else f"round{base}_eval.jsonl"
    replay = subprocess.check_output([
        sys.executable, ROOT / "scripts/compare_pools.py",
        "--baseline", selection / baseline, "--candidate", selection / f"round{n}_eval.jsonl",
    ])
    source = ROOT / evidence.build()["comparisons"][str(n)]["source"]
    assert json.loads(replay) == json.loads(source.read_text(encoding="utf-8"))


def test_elapsed_time_excludes_serving_and_evaluation_and_does_not_sum_overlapping_work():
    times = evidence.build()["timing"]
    assert times["5"] == dict(seconds=11157, steps=29, updates=116, attempts=1856, wait_seconds=6377.7)
    assert times["8"] == dict(seconds=9755, steps=29, updates=116, attempts=1856, wait_seconds=1108)
    assert times["saved_seconds"] == 1402
    assert times["saved_pct"] == pytest.approx(1402 / 11157 * 100)


def test_curve_uses_actions_as_denominator_and_preserves_the_no_update_gap():
    curve = evidence.build()["curve"]
    assert [p["step"] for p in curve] == list(range(46))
    assert [p["step"] for p in curve if p["entropy"] is None] == [33]
    assert curve[0]["invalid_pct"] == pytest.approx(100 * 13 / 1118)
    assert curve[-1]["invalid_pct"] == pytest.approx(100 * 1030 / 1296)
    assert curve[-1]["pass_pct"] == 100 * 25 / 64


@pytest.mark.parametrize("n", [7, 8])
def test_reject_misaligned_batches_or_unmatched_workloads(monkeypatch, n):
    read = evidence._lines

    def altered(path):
        rows = read(path)
        if path == evidence.DATA / f"round{n}/grpo_metrics.jsonl":
            rows[0]["pass_rate" if n == 7 else "updates"] = 0
        return rows

    monkeypatch.setattr(evidence, "_lines", altered)
    with pytest.raises(ValueError, match="mismatched behaviour" if n == 7 else "Unmatched GRPO workload"):
        evidence.build()
