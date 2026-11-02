import json
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
SOFTMAX_EXAMPLE = REPO_ROOT / "examples" / "19_pytorch_softmax.py"
TOPK_EXAMPLE = REPO_ROOT / "examples" / "20_pytorch_topk.py"


def has_cuda_torch():
    try:
        import torch
    except Exception:
        return False
    return torch.cuda.is_available()


@pytest.mark.skipif(
    not has_cuda_torch() or not SOFTMAX_EXAMPLE.exists(),
    reason="mcPyTorch CUDA backend or softmax example is not available",
)
def test_pytorch_softmax_example():
    result = subprocess.run(
        [sys.executable, str(SOFTMAX_EXAMPLE)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["operation"] == "softmax"
    assert payload["output"][0] == pytest.approx(
        [0.09003057, 0.24472845, 0.66524088],
        rel=1e-6,
        abs=1e-6,
    )


@pytest.mark.skipif(
    not has_cuda_torch() or not TOPK_EXAMPLE.exists(),
    reason="mcPyTorch CUDA backend or topk example is not available",
)
def test_pytorch_topk_example():
    result = subprocess.run(
        [sys.executable, str(TOPK_EXAMPLE)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["operation"] == "topk"
    assert payload["values"][0] == pytest.approx([3.4, 2.5], rel=1e-6, abs=1e-6)
    assert payload["indices"] == [[3, 1]]
