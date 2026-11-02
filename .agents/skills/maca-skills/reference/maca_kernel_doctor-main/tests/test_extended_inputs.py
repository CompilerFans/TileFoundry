import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
CLI = [sys.executable, str(REPO_ROOT / "maca_kernel_doctor.py")]
MXCC = Path("/opt/maca/mxgpu_llvm/bin/mxcc")
CUCC = Path("/opt/maca/tools/cu-bridge/bin/cucc")


def run_cli(*args, timeout=180):
    return subprocess.run(
        CLI + list(args),
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def compile_maca_example(source_path, output_path, *extra_args):
    if not MXCC.exists():
        pytest.skip("mxcc is not available in this environment")

    cmd = [
        str(MXCC),
        str(source_path),
        "-o",
        str(output_path),
        "-I/opt/maca/include",
        "-L/opt/maca/lib",
        "-lmcruntime",
        "-Wl,-rpath,/opt/maca/lib",
    ]
    cmd.extend(extra_args)

    result = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr or result.stdout


def compile_thrust_cub_example(source_path, output_path):
    if not CUCC.exists():
        pytest.skip("cucc is not available in this environment")

    env = os.environ.copy()
    env["MACA_PATH"] = "/opt/maca"
    env["CUCC_PATH"] = "/opt/maca/tools/cu-bridge"
    env["CUDA_PATH"] = "/opt/maca/tools/cu-bridge"
    env["PATH"] = env.get("PATH", "") + ":/opt/maca/tools/cu-bridge/tools:/opt/maca/tools/cu-bridge/bin"
    env["LIBRARY_PATH"] = "/opt/maca/tools/cu-bridge/lib:" + env.get("LIBRARY_PATH", "")

    result = subprocess.run(
        [str(CUCC), "-o", str(output_path), str(source_path)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr or result.stdout


def test_thrust_cub_program_compile_run_and_analyze():
    source_path = REPO_ROOT / "examples" / "18_thrust_cub_example.cu"

    with tempfile.TemporaryDirectory(prefix="maca_thrust_cub_") as temp_dir:
        output_path = Path(temp_dir) / "thrust_cub_example.out"
        compile_thrust_cub_example(source_path, output_path)

        run_result = subprocess.run(
            [str(output_path)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert run_result.returncode == 0, run_result.stderr
        assert "thrust/cub sum=768.0" in run_result.stdout

        full_analysis = run_cli(str(output_path), "--static", "--summary-only")
        filtered_analysis = run_cli(str(output_path), "--kernel", "transform*", "--static", "--summary-only")

    assert full_analysis.returncode == 0, full_analysis.stderr
    assert "分析 " in full_analysis.stdout
    assert ("cub" in full_analysis.stdout) or ("thrust" in full_analysis.stdout)

    assert filtered_analysis.returncode == 0, filtered_analysis.stderr
    assert "分析 1 个 kernel" in filtered_analysis.stdout
    assert "transformKernel" in filtered_analysis.stdout
