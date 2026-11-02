"""Focused CLI feature tests."""

from pathlib import Path
import subprocess
import sys

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
CLI = [sys.executable, "maca_kernel_doctor.py"]


def run_cli(*args):
    return subprocess.run(
        CLI + list(args),
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )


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


def test_static_analysis_with_filtering():
    target = ensure_example_artifact("01_register_spill.o")

    result = run_cli(str(target.relative_to(REPO_ROOT)), "--kernel", "*register*", "--summary-only")
    assert "分析 1 个 kernel" in result.stdout
    assert "registerSpillKernel" in result.stdout
    assert not result.stderr


def test_help_info():
    result = run_cli("--help")
    assert result.returncode == 0, result.stderr
    assert "支持通配符" in result.stdout
