"""Check that the report and data can be reproduced from the portable archive."""
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile


def test_standalone_report_and_stale_output_detection(tmp_path):
    root = Path(__file__).resolve().parents[1]
    archive = tmp_path / "demo.zip"
    command = [sys.executable, "-B", "scripts/build_evidence.py", "--check"]
    subprocess.run([*command, "--bundle", str(archive)], cwd=root, check=True)
    with ZipFile(archive) as bundle, ZipFile(root / "docs/CodingAgent-replay.zip") as published:
        assert sorted(bundle.namelist()) == sorted(published.namelist())
        for name in bundle.namelist():
            assert bundle.read(name) == published.read(name), name
        bundle.extractall(tmp_path)
    subprocess.run(command, cwd=tmp_path, check=True)
    report = tmp_path / "docs/coding-agent.html"
    assert "%%ARCHIVE%%" not in report.read_text(encoding="utf-8")
    report.write_text("stale", encoding="utf-8")
    result = subprocess.run(command, cwd=tmp_path, capture_output=True)
    assert result.returncode == 1
    assert b"Out of date: docs/coding-agent.html" in result.stdout


def test_readme_figure_matches_all_six_pools():
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, "-B", "scripts/finish_figure.py", "--check"], cwd=root, check=True)
