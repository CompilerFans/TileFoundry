"""Smoke tests for the maca-kt command shim."""

from pathlib import Path
import os
import subprocess

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
MXCC = Path("/opt/maca/mxgpu_llvm/bin/mxcc")


def run_cmd(cmd, cwd=None):
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=180)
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


def test_help():
    code, stdout, stderr = run_cmd(["./maca-kt", "--help"], cwd=REPO_ROOT)
    assert code == 0
    assert "--src" in stdout
    assert "--compile" in stdout
    assert "--kernel" in stdout
    assert "--device" in stdout
    assert stderr == ""


def test_source_file():
    code, stdout, stderr = run_cmd(
        ["./maca-kt", "examples/01_register_spill.maca", "--summary-only"],
        cwd=REPO_ROOT,
    )
    assert code == 1
    assert "分析 1 个 kernel" in stdout
    assert stderr == ""


def test_obj_file():
    code, stdout, stderr = run_cmd(
        ["./maca-kt", "examples/01_register_spill.o", "--summary-only"],
        cwd=REPO_ROOT,
    )
    assert code == 1
    assert "分析 1 个 kernel" in stdout
    assert stderr == ""


def test_out_file():
    target = ensure_example_artifact("06_executable_app.out")
    code, stdout, stderr = run_cmd(
        ["./maca-kt", str(target.relative_to(REPO_ROOT)), "--static", "--summary-only"],
        cwd=REPO_ROOT,
    )
    assert code == 0
    assert "分析 2 个 kernel" in stdout
    assert stderr == ""


def test_compile_mode():
    if not MXCC.exists():
        pytest.skip("mxcc is not available in this environment")

    test_file = REPO_ROOT / "test_compile_output.o"
    try:
        code, stdout, stderr = run_cmd([
            "./maca-kt",
            "--compile",
            f"{MXCC} -c examples/01_register_spill.maca -o {test_file}",
            "--summary-only",
        ], cwd=REPO_ROOT)
        assert code == 1
        assert "编译成功" in stdout
        assert "分析" in stdout
        assert stderr == ""
    finally:
        if test_file.exists():
            os.unlink(test_file)


def test_kernel_pattern():
    code, stdout, stderr = run_cmd([
        "./maca-kt",
        "examples/01_register_spill.o",
        "--kernel",
        "*register*",
        "--summary-only",
    ], cwd=REPO_ROOT)
    assert code == 1
    assert "分析 1 个 kernel" in stdout
    assert stderr == ""
