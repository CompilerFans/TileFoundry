"""The installed target providers expose MACA without CUDA."""

from __future__ import annotations

import json
import subprocess
import sys


def test_the_maca_provider_unregisters_its_cuda_base() -> None:
    """Loading the providers leaves MacaTarget registered and CudaTarget absent.

    MacaTarget derives from CudaTarget, so importing the provider registers
    both; the provider narrows the registry back to MACA so a CUDA hardware
    document has one owner.
    """
    program = (
        "import json;"
        "from tilefoundry.target import load_targets;"
        "print(json.dumps(sorted(load_targets())))"
    )
    result = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    names = json.loads(result.stdout)
    assert "maca" in names
    assert "cuda" not in names
