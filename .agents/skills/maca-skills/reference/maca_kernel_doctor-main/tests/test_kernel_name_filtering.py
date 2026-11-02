"""Kernel name filtering tests."""

from pathlib import Path
import subprocess
import sys

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]


def ensure_example_artifact(name):
    path = REPO_ROOT / "examples" / name
    if path.exists():
        return path

    result = subprocess.run(
        ["make", "-C", "examples", name],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if result.returncode != 0:
        pytest.skip(result.stderr or result.stdout or f"Could not build {name}")
    return path


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "maca_kernel_doctor.py"] + list(args),
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )


def test_kernel_name_filtering():
    target = ensure_example_artifact("01_register_spill.o")

    result = run_cli(str(target.relative_to(REPO_ROOT)), "--summary-only")
    assert result.returncode == 1
    assert "分析 1 个 kernel" in result.stdout

    filtered = run_cli(str(target.relative_to(REPO_ROOT)), "--kernel", "*register*", "--summary-only")
    assert filtered.returncode == 1
    assert "分析 1 个 kernel" in filtered.stdout
    assert "registerSpillKernel" in filtered.stdout

    no_match = run_cli(str(target.relative_to(REPO_ROOT)), "--kernel", "*nonexistent*", "--summary-only")
    assert no_match.returncode == 0
    assert "未发现可分析的 kernel" in no_match.stdout
