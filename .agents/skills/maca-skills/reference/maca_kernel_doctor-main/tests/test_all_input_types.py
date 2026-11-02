"""Input type coverage for the CLI."""

from pathlib import Path
import subprocess
import sys

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]


def run_cmd(cmd, cwd=None):
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    return result.returncode, result.stdout, result.stderr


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


def test_static_object_file():
    code, stdout, stderr = run_cmd(
        [sys.executable, "maca_kernel_doctor.py", "examples/01_register_spill.o"],
        cwd=REPO_ROOT,
    )
    assert code == 1
    assert "分析 1 个 kernel" in stdout
    assert "R001" in stdout  # MT register overflow
    assert "R002" in stdout  # ST register overflow
    assert "R008" in stdout  # stack frame/register spill
    assert "R014" not in stdout  # ambiguous fatbin spill evidence is not double-reported
    assert stderr == ""


def test_static_object_file_with_pattern():
    code, stdout, stderr = run_cmd(
        [sys.executable, "maca_kernel_doctor.py", "examples/01_register_spill.o", "--kernel", "*register*"],
        cwd=REPO_ROOT,
    )
    assert code == 1
    assert "分析 1 个 kernel" in stdout
    assert "registerSpillKernel" in stdout
    assert stderr == ""


def test_maca_source_file():
    code, stdout, stderr = run_cmd(
        [sys.executable, "maca_kernel_doctor.py", "examples/01_register_spill.maca"],
        cwd=REPO_ROOT,
    )
    assert code == 1
    assert "分析 1 个 kernel" in stdout
    assert "R001" in stdout  # MT register overflow
    assert "R002" in stdout  # ST register overflow
    assert "R008" in stdout  # stack frame/register spill
    assert "R014" not in stdout  # resource-usage stack evidence is not double-reported
    assert stderr == ""


def test_maca_source_with_diagnostics():
    code, stdout, stderr = run_cmd(
        [
            sys.executable,
            "maca_kernel_doctor.py",
            "examples/01_register_spill.maca",
            "--compiler-diagnostics",
        ],
        cwd=REPO_ROOT,
    )
    assert code == 1
    assert "[诊断信息]" in stdout
    assert "preprocessed 文件可用" in stdout
    assert "assembly 文件可用" in stdout
    assert stderr == ""


def test_shell_command():
    code, stdout, stderr = run_cmd(["./maca-kt", "examples/01_register_spill.o"], cwd=REPO_ROOT)
    assert code == 1
    assert "分析 1 个 kernel" in stdout
    assert stderr == ""


def test_static_force_analysis():
    target = ensure_example_artifact("06_executable_app.out")
    code, stdout, stderr = run_cmd(
        [sys.executable, "maca_kernel_doctor.py", str(target.relative_to(REPO_ROOT)), "--static"],
        cwd=REPO_ROOT,
    )
    assert code == 0
    assert "分析 2 个 kernel" in stdout
    assert stderr == ""
