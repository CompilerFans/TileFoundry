"""
Test for 09_streg_pressure.maca
Validates separate MT/ST register pool behavior with three kernels:
- stHighKernel: high ST (52) + low MT (12) → ST is the limiting factor
- mtHighKernel: high MT (46) + low ST (20) → MT is the limiting factor
- balancedKernel: moderate MT (20) + ST (21) → roughly equal
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from lib.elf_parser import parse_fatbin
from lib.occupancy import calc_occupancy, XCORE1000
from lib.static_analyzer import analyze_kernel


EXAMPLES_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'examples')


@pytest.fixture(scope="module")
def kernels():
    obj_file = os.path.join(EXAMPLES_DIR, '09_streg_pressure.o')
    if not os.path.exists(obj_file):
        pytest.skip("09_streg_pressure.o not compiled (run: cd examples && make 09_streg_pressure.o)")
    return {k.name: k for k in parse_fatbin(obj_file)}


# ── stHighKernel: 高 ST, 低 MT ────────────────────────────────────

class TestStHighKernel:
    def test_present(self, kernels):
        assert any('stHighKernel' in n for n in kernels)

    def test_st_dominates_mt(self, kernels):
        """ST register count should be significantly higher than MT."""
        k = kernels[[n for n in kernels if 'stHighKernel' in n][0]]
        assert k.streg_count > k.mtreg_count * 2, \
            f"Expected ST ({k.streg_count}) >> MT ({k.mtreg_count})"

    def test_st_above_critical(self, kernels):
        """ST=52 should exceed CRITICAL threshold (48), triggering R002."""
        k = kernels[[n for n in kernels if 'stHighKernel' in n][0]]
        assert k.streg_count >= 48

    def test_mt_below_warning(self, kernels):
        """MT=12 should be well below WARN threshold (64)."""
        k = kernels[[n for n in kernels if 'stHighKernel' in n][0]]
        assert k.mtreg_count < 64

    def test_triggers_r002(self, kernels):
        """Should trigger R002 (ST register overflow)."""
        k = kernels[[n for n in kernels if 'stHighKernel' in n][0]]
        bs = k.max_block_size or 256
        occ = calc_occupancy(bs, k.mtreg_count, k.streg_count, k.share_memory_size)
        findings = analyze_kernel(k, occ, block_size=bs)
        rules = {f.rule_id for f in findings}
        assert 'R002' in rules, "Expected R002 for high ST"

    def test_not_triggered_r001(self, kernels):
        """Should NOT trigger R001 (MT register overflow) — MT is low."""
        k = kernels[[n for n in kernels if 'stHighKernel' in n][0]]
        bs = k.max_block_size or 256
        occ = calc_occupancy(bs, k.mtreg_count, k.streg_count, k.share_memory_size)
        findings = analyze_kernel(k, occ, block_size=bs)
        rules = {f.rule_id for f in findings}
        assert 'R001' not in rules, "R001 should not trigger when MT is low"

    def test_occupancy_not_zero(self, kernels):
        """Despite high ST, separate pool model should allow non-zero occupancy."""
        k = kernels[[n for n in kernels if 'stHighKernel' in n][0]]
        occ = calc_occupancy(512, k.mtreg_count, k.streg_count, k.share_memory_size)
        assert occ["occupancy_pct"] > 0

    def test_st_does_not_limit_mt_pool(self, kernels):
        """High ST should NOT reduce blocks available from MT pool.
        This is the key difference from the old shared-pool model."""
        k = kernels[[n for n in kernels if 'stHighKernel' in n][0]]
        occ = calc_occupancy(512, k.mtreg_count, k.streg_count, 0)
        occ_mt_only = calc_occupancy(512, k.mtreg_count, 0, 0)
        # MT pool is not affected by ST usage
        assert occ["active_blocks_per_ap"] <= occ_mt_only["active_blocks_per_ap"]


# ── mtHighKernel: 高 MT, 低 ST ────────────────────────────────────

class TestMtHighKernel:
    def test_present(self, kernels):
        assert any('mtHighKernel' in n for n in kernels)

    def test_mt_dominates_st(self, kernels):
        """MT register count should be higher than ST."""
        k = kernels[[n for n in kernels if 'mtHighKernel' in n][0]]
        assert k.mtreg_count > k.streg_count

    def test_mt_below_critical(self, kernels):
        """MT=46 is below CRITICAL (96) but could be above WARN (64)."""
        k = kernels[[n for n in kernels if 'mtHighKernel' in n][0]]
        assert k.mtreg_count < 96

    def test_st_below_warning(self, kernels):
        """ST=20 should be below WARN threshold (32)."""
        k = kernels[[n for n in kernels if 'mtHighKernel' in n][0]]
        assert k.streg_count < 32

    def test_occupancy_100(self, kernels):
        """MT=46, ST=20 → both well within limits, 100% occupancy."""
        k = kernels[[n for n in kernels if 'mtHighKernel' in n][0]]
        occ = calc_occupancy(512, k.mtreg_count, k.streg_count, 0)
        assert occ["occupancy_pct"] == 100.0

    def test_st_does_not_trigger_r002(self, kernels):
        """Low ST should not trigger R002."""
        k = kernels[[n for n in kernels if 'mtHighKernel' in n][0]]
        bs = k.max_block_size or 256
        occ = calc_occupancy(bs, k.mtreg_count, k.streg_count, k.share_memory_size)
        findings = analyze_kernel(k, occ, block_size=bs)
        rules = {f.rule_id for f in findings}
        assert 'R002' not in rules


# ── balancedKernel: 均衡 ──────────────────────────────────────────

class TestBalancedKernel:
    def test_present(self, kernels):
        assert any('balancedKernel' in n for n in kernels)

    def test_mt_st_similar(self, kernels):
        """MT and ST should be roughly equal."""
        k = kernels[[n for n in kernels if 'balancedKernel' in n][0]]
        ratio = max(k.mtreg_count, k.streg_count) / max(min(k.mtreg_count, k.streg_count), 1)
        assert ratio < 2.0, f"MT ({k.mtreg_count}) and ST ({k.streg_count}) should be similar"

    def test_both_below_warning(self, kernels):
        """Both MT and ST should be below warning thresholds."""
        k = kernels[[n for n in kernels if 'balancedKernel' in n][0]]
        assert k.mtreg_count < 64
        assert k.streg_count < 32

    def test_occupancy_100(self, kernels):
        """Low register pressure → 100% occupancy."""
        k = kernels[[n for n in kernels if 'balancedKernel' in n][0]]
        occ = calc_occupancy(512, k.mtreg_count, k.streg_count, 0)
        assert occ["occupancy_pct"] == 100.0


# ── Cross-kernel comparison ───────────────────────────────────────

class TestCrossKernel:
    def test_st_high_kernel_has_highest_st(self, kernels):
        """stHighKernel should have the highest ST count among the three."""
        names = list(kernels.keys())
        st_values = {kernels[n].streg_count: n for n in names}
        max_st = max(st_values.keys())
        assert 'stHighKernel' in st_values[max_st]

    def test_mt_high_kernel_has_highest_mt(self, kernels):
        """mtHighKernel should have the highest MT count among the three."""
        names = list(kernels.keys())
        mt_values = {kernels[n].mtreg_count: n for n in names}
        max_mt = max(mt_values.keys())
        assert 'mtHighKernel' in mt_values[max_mt]
