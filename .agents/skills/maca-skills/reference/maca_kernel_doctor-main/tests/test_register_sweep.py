"""
Test: compiler register allocation matches occupancy model.

Compiles 10_register_sweep.maca with different BLOCK_SIZE values
and verifies that the compiler's reported mtreg/streg and
staticMaxWarps/PEU match the model's predictions.
"""

import os
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from lib.occupancy import _align_up, XCORE1000


MXCC = "/opt/maca/mxgpu_llvm/bin/mxcc"
SOURCE = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                      "examples", "10_register_sweep.maca")

HW = XCORE1000


def _compile_and_parse(block_size):
    """Compile with given BLOCK_SIZE, return (mtreg, streg, smem, max_warps, stack_frame)."""
    with tempfile.NamedTemporaryFile(suffix=".o", delete=False) as f:
        out_path = f.name
    try:
        result = subprocess.run(
            [MXCC, "-c", f"-DBLOCK_SIZE={block_size}", "--resource-usage",
             SOURCE, "-o", out_path],
            capture_output=True, text=True,
        )
        output = result.stdout + result.stderr

        mtreg = streg = smem = max_warps = stack_frame = 0

        m = re.search(r"Used\s+(\d+)\s+MTregisters?,\s+(\d+)\s+STregisters?,\s+(\d+)\s+bytes\s+shared", output)
        if m:
            mtreg, streg, smem = int(m.group(1)), int(m.group(2)), int(m.group(3))

        m = re.search(r"staticMaxWarps/PEU\s*:\s*(\d+)", output)
        if m:
            max_warps = int(m.group(1))

        m = re.search(r"(\d+)\s+bytes\s+stack\s+frame", output)
        if m:
            stack_frame = int(m.group(1))

        return mtreg, streg, smem, max_warps, stack_frame
    finally:
        if os.path.exists(out_path):
            os.unlink(out_path)


def _model_waves_per_peu(mtreg, streg):
    """Calculate waves/PEU from register counts using our model."""
    mt_aligned = _align_up(mtreg, HW["mt_alloc_granule"])
    st_aligned = _align_up(streg, HW["st_alloc_granule"])
    mt_waves = HW["mt_regs_per_peu"] // (mt_aligned * HW["wavefront_size"])
    st_waves = HW["st_regs_per_peu"] // (st_aligned * HW["wavefront_size"])
    return min(mt_waves, st_waves)


@pytest.mark.skipif(not os.path.exists(MXCC), reason="MXCC compiler not available")
@pytest.mark.skipif(not os.path.exists(SOURCE), reason="10_register_sweep.maca not found")
class TestRegisterSweep:
    """Verify compiler register allocation matches occupancy model."""

    @pytest.fixture(scope="class")
    def sweep_results(self):
        """Compile with different block sizes, cache results."""
        results = {}
        for bs in [1024, 768, 512, 256, 128, 64]:
            results[bs] = _compile_and_parse(bs)
        return results

    def test_register_counts_stable(self, sweep_results):
        """MXCC does NOT adjust register allocation based on __launch_bounds__.
        Same kernel code → same mtreg/streg regardless of block size."""
        mtregs = {bs: r[0] for bs, r in sweep_results.items()}
        values = set(mtregs.values())
        assert len(values) == 1, f"mtreg should be constant, got: {mtregs}"

    def test_streg_stable(self, sweep_results):
        """ST register count should also be stable across block sizes."""
        stregs = {bs: r[1] for bs, r in sweep_results.items()}
        values = set(stregs.values())
        assert len(values) == 1, f"streg should be constant, got: {stregs}"

    def test_no_stack_frame(self, sweep_results):
        """128 variables should fit in registers without spilling."""
        for bs, (mt, st, smem, w, sf) in sweep_results.items():
            assert sf == 0, f"BLOCK_SIZE={bs}: unexpected stack frame ({sf} bytes)"

    def test_model_matches_static_max_warps(self, sweep_results):
        """Our model's waves/PEU should match compiler's staticMaxWarps/PEU."""
        for bs, (mt, st, smem, compiler_warps, sf) in sweep_results.items():
            model_waves = _model_waves_per_peu(mt, st)
            assert model_waves == compiler_warps, \
                f"BLOCK_SIZE={bs}: model={model_waves} vs compiler={compiler_warps}"

    def test_mtreg_within_encoding_limit(self, sweep_results):
        """Reported mtreg should never exceed instruction encoding limit."""
        for bs, (mt, st, smem, w, sf) in sweep_results.items():
            assert mt <= HW["mt_max_per_thread"], \
                f"BLOCK_SIZE={bs}: mtreg={mt} > encoding limit {HW['mt_max_per_thread']}"

    def test_streg_within_encoding_limit(self, sweep_results):
        """Reported streg should never exceed instruction encoding limit."""
        for bs, (mt, st, smem, w, sf) in sweep_results.items():
            assert st <= HW["st_max_per_thread"], \
                f"BLOCK_SIZE={bs}: streg={st} > encoding limit {HW['st_max_per_thread']}"


@pytest.mark.skipif(not os.path.exists(MXCC), reason="MXCC compiler not available")
class TestExtremeRegisterPressure:
    """Test with very high register pressure to verify overflow behavior."""

    EXTREME_SRC = "/tmp/_reg_extreme_test.maca"

    @pytest.fixture(scope="class", autouse=True)
    def setup_source(self):
        """Create a kernel with extreme register pressure."""
        # 200 independent variables → should exceed MT encoding limit
        lines = ['#include <mcr/maca.h>', '',
                 '__launch_bounds__(64, 1)',
                 '__global__ void extremeKernel(volatile float* out, const volatile float* in, int n) {',
                 '    int tid = blockIdx.x * blockDim.x + threadIdx.x;',
                 '    if (tid >= n) return;']
        for i in range(200):
            factor = 1.0 + i * 0.1
            if i == 0:
                lines.append(f'    volatile float v{i} = in[tid] * {factor:.1f}f;')
            else:
                lines.append(f'    volatile float v{i} = in[tid] * {factor:.1f}f + v{i-1};')
        sum_vars = "+".join(f"v{i}" for i in range(0, 200, 4))
        lines.append(f'    out[tid] = {sum_vars};')
        lines.append('}')

        with open(self.EXTREME_SRC, "w") as f:
            f.write("\n".join(lines))

        yield

        if os.path.exists(self.EXTREME_SRC):
            os.unlink(self.EXTREME_SRC)

    def test_extreme_pressure_result(self):
        """200 variables: compiler should allocate registers and may spill."""
        mt, st, smem, warps, sf = _compile_and_parse_with_src(self.EXTREME_SRC, 64)
        # MT should be at or near encoding limit
        assert mt > 0, "Should have MT register usage"
        assert mt <= HW["mt_max_per_thread"], f"mtreg={mt} exceeds encoding limit"
        # staticMaxWarps should match model
        if mt > 0:
            model_waves = _model_waves_per_peu(mt, st)
            assert warps == model_waves, f"model={model_waves} vs compiler={warps}"


def _compile_and_parse_with_src(source, block_size):
    """Like _compile_and_parse but with explicit source path."""
    with tempfile.NamedTemporaryFile(suffix=".o", delete=False) as f:
        out_path = f.name
    try:
        result = subprocess.run(
            [MXCC, "-c", f"-DBLOCK_SIZE={block_size}", "--resource-usage",
             source, "-o", out_path],
            capture_output=True, text=True,
        )
        output = result.stdout + result.stderr

        mtreg = streg = smem = max_warps = stack_frame = 0
        m = re.search(r"Used\s+(\d+)\s+MTregisters?,\s+(\d+)\s+STregisters?,\s+(\d+)\s+bytes\s+shared", output)
        if m:
            mtreg, streg, smem = int(m.group(1)), int(m.group(2)), int(m.group(3))
        m = re.search(r"staticMaxWarps/PEU\s*:\s*(\d+)", output)
        if m:
            max_warps = int(m.group(1))
        m = re.search(r"(\d+)\s+bytes\s+stack\s+frame", output)
        if m:
            stack_frame = int(m.group(1))

        return mtreg, streg, smem, max_warps, stack_frame
    finally:
        if os.path.exists(out_path):
            os.unlink(out_path)
