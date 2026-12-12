"""Cross-check links into the original records and reject broken joins."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("replay_patch_audit", ROOT / "scripts/replay_patch_audit.py")
assert SPEC is not None and SPEC.loader is not None
replay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(replay)


def test_round8_links_and_sensitivity():
    report = replay.build()
    summary = report["summary"]
    assert summary["hidden"] == {"pass": 14, "fail": 25, "timeout": 8}
    assert summary["pass_at_1"] == 110 / 768
    assert summary["strict_pass_at_1"] == 77 / 768
    assert (summary["strong"], summary["mild"], summary["weak_tasks"]) == (16, 17, 8)
    assert len(report["weak_patches"]) == 33
    sources = {k: (ROOT / path).read_text(encoding="utf-8").splitlines()
               for k, path in report["sources"].items()}
    for patch in report["weak_patches"]:
        attempt = json.loads(sources["attempts"][patch["attempt_line"] - 1])
        assert attempt["resolved"]
        for field in ("task_id", "sample"):
            assert attempt[field] == patch[field]
        for source, link in (("audit", "audit_line"), ("checks", "check_line")):
            index = patch[link] - 1
            assert patch["task_id"] in sources[source][index]
            assert f'"sample": {patch["sample"]}' in sources[source][index + 1]
    example = report["example"]
    assert example["original"] == "pass" and example["buggy"] == example["check"] == "fail"
    assert "frozen.clear" in example["check_source"]
    assert "result_path" not in json.dumps(report)


@pytest.mark.parametrize(("mismatch", "message"), [
    ("sample", "resolved attempts"), ("timeout", "review evidence mismatch"),
])
def test_rejects_mismatched_hidden_results_even_if_counts_are_unchanged(monkeypatch, tmp_path, mismatch, message):
    checks = json.loads((ROOT / replay.SOURCES["checks"]).read_text(encoding="utf-8"))
    if mismatch == "sample":
        checks["attempts"][0]["sample"] = 1000
    else:
        failed = next(row for row in checks["attempts"] if row["result"] == "fail")
        timeout = next(row for row in checks["attempts"] if row["result"] == "timeout")
        failed["result"], timeout["result"] = "timeout", "fail"
    path = tmp_path / "checks.json"
    path.write_text(json.dumps(checks), encoding="utf-8")
    monkeypatch.setitem(replay.SOURCES, "checks", str(path))
    with pytest.raises(ValueError, match=message):
        replay.build()


def test_rejects_duplicate_attempt_in_original_ledger(monkeypatch, tmp_path):
    lines = (ROOT / replay.SOURCES["attempts"]).read_text(encoding="utf-8").splitlines()
    lines[0] = lines[1]
    path = tmp_path / "attempts.jsonl"
    path.write_text("\n".join(lines), encoding="utf-8")
    monkeypatch.setitem(replay.SOURCES, "attempts", str(path))
    with pytest.raises(ValueError, match="duplicate attempt"):
        replay.build()
