"""Program input compatibility tests for the static CLI."""

from pathlib import Path
import subprocess
import sys

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
CLI = [sys.executable, str(REPO_ROOT / "maca_kernel_doctor.py")]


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


def run_doctor(*args):
    return subprocess.run(
        CLI + list(args),
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )


def test_program_out_file_is_static_analysis_input():
    target = ensure_example_artifact("06_executable_app.out")

    result = run_doctor(str(target.relative_to(REPO_ROOT)), "--summary-only")

    assert result.returncode == 0, result.stderr
    assert "分析 2 个 kernel" in result.stdout
    assert "程序运行时分析模式" not in result.stdout
    assert result.stderr == ""


def test_static_flag_keeps_program_analysis_compatible():
    target = ensure_example_artifact("06_executable_app.out")

    result = run_doctor(str(target.relative_to(REPO_ROOT)), "--static", "--summary-only")

    assert result.returncode == 0, result.stderr
    assert "分析 2 个 kernel" in result.stdout
    assert "静态分析程序命令" not in result.stdout
    assert result.stderr == ""


def test_removed_runtime_obj_flag_is_not_part_of_current_cli():
    result = run_doctor("echo hello", "--obj", "examples/06_executable_app.out")

    assert result.returncode != 0
    assert "unrecognized arguments: --obj" in result.stderr
