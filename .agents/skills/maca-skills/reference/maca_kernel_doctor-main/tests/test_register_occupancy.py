"""
Tests for register occupancy model: separate MT/ST pools, alignment,
encoding limits, and cross-PEU wave distribution.
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from lib.occupancy import (
    XCORE1000,
    _align_up,
    calc_active_blocks_regs,
    calc_active_blocks_smem,
    calc_occupancy,
    calc_waves_per_block,
    suggest_block_size,
)


# ── Hardware constants ──────────────────────────────────────────────

HW = XCORE1000
WAVE = HW["wavefront_size"]       # 64
PEU  = HW["peu_per_ap"]           # 4
MT_POOL = HW["mt_regs_per_peu"]   # 32768
ST_POOL = HW["st_regs_per_peu"]   # 51200
MT_GRAN = HW["mt_alloc_granule"]  # 16
ST_GRAN = HW["st_alloc_granule"]  # 8
MT_MAX  = HW["mt_max_per_thread"] # 256
ST_MAX  = HW["st_max_per_thread"] # 104


# ── Alignment ───────────────────────────────────────────────────────

class TestAlignment:
    def test_align_up_exact(self):
        assert _align_up(16, 16) == 16
        assert _align_up(8, 8) == 8

    def test_align_up_rounds(self):
        assert _align_up(1, 16) == 16
        assert _align_up(17, 16) == 32
        assert _align_up(1, 8) == 8
        assert _align_up(9, 8) == 16

    def test_align_up_zero(self):
        assert _align_up(0, 16) == 0


# ── Separate pool model ────────────────────────────────────────────

class TestSeparatePools:
    """MT and ST use independent register pools, not a shared one."""

    def test_mt_only(self):
        """Only MT registers constrain when ST is zero."""
        blocks = calc_active_blocks_regs(512, 64, 0)
        mt_aligned = _align_up(64, MT_GRAN)
        expected_waves = (MT_POOL // (mt_aligned * WAVE)) * PEU
        expected_blocks = expected_waves // 8  # waves_per_block=8
        assert blocks == expected_blocks

    def test_st_only(self):
        """Only ST registers constrain when MT is zero."""
        blocks = calc_active_blocks_regs(512, 0, 64)
        st_aligned = _align_up(64, ST_GRAN)
        expected_waves = (ST_POOL // (st_aligned * WAVE)) * PEU
        expected_blocks = expected_waves // 8
        assert blocks == expected_blocks

    def test_mt_st_independent_pools(self):
        """MT and ST use separate pools; reducing one doesn't help the other."""
        # MT=98, ST=108 → MT is limiting (fewer waves)
        blocks = calc_active_blocks_regs(512, 98, 108)
        assert blocks == 2

        # Reducing ST alone doesn't change the result (MT still limits)
        blocks_low_st = calc_active_blocks_regs(512, 98, 10)
        assert blocks_low_st == 2  # same as above, MT still limits

    def test_st_limits_when_mt_low(self):
        """ST becomes the limiting factor when MT is low."""
        # ST=100 aligned to 104: 51200//(104*64)=7 waves/PEU, 7*4=28, 28//8=3
        # MT=4 aligned to 16: 32768//(16*64)=32 waves/PEU, 32*4=128, 128//8=16
        blocks = calc_active_blocks_regs(512, 4, 100)
        assert blocks == 3  # ST limits

    def test_pools_are_not_shared(self):
        """Old model used shared pool (131072); new model uses separate pools.
        With separate pools, high MT + low ST behaves differently from shared."""
        # MT=200 (capped to 256), ST=10
        # MT aligned to 256: 32768//(256*64)=2 waves/PEU, 2*4=8, 8//8=1
        # ST aligned to 16: 51200//(16*64)=50 waves/PEU, 50*4=200, 200//8=25
        blocks = calc_active_blocks_regs(512, 200, 10)
        assert blocks == 1  # MT limits


# ── Cross-PEU wave distribution ────────────────────────────────────

class TestCrossPEU:
    """Block waves are distributed across all PEUs."""

    def test_block_spans_peus(self):
        """A block with 8 waves distributes 2 waves per PEU (4 PEUs)."""
        waves = calc_waves_per_block(512, WAVE)
        assert waves == 8
        assert waves % PEU == 0  # evenly distributed

    def test_register_pressure_allows_cross_peu(self):
        """Per-PEU capacity < waves_per_block but total across PEUs >= waves_per_block.
        Old per-PEU-only model would return 0; cross-PEU model returns correct value."""
        # ST=80 aligned to 80: 51200//(80*64)=10 waves/PEU
        # Per-PEU: 10//8=1 block. But total: 10*4=40 waves, 40//8=5 blocks.
        blocks = calc_active_blocks_regs(512, 4, 80)
        assert blocks == 5

    def test_single_wave_per_peu(self):
        """When each PEU can only hold 1 wave, total = PEU waves."""
        # ST=100 aligned to 104: 51200//(104*64)=7 waves/PEU
        # With block_size=256 (4 waves/block): 7*4=28, 28//4=7
        blocks = calc_active_blocks_regs(256, 4, 100)
        assert blocks == 7


# ── Allocation alignment ───────────────────────────────────────────

class TestAllocAlignment:
    def test_mt_granule_16(self):
        """MT register count is aligned up to multiples of 16."""
        # mtreg=1 → aligned to 16
        blocks_1 = calc_active_blocks_regs(512, 1, 0)
        blocks_16 = calc_active_blocks_regs(512, 16, 0)
        assert blocks_1 == blocks_16  # same after alignment

    def test_mt_granule_boundary(self):
        """Values at granule boundary don't round up."""
        # mtreg=32 → aligned=32, mtreg=33 → aligned=48
        blocks_32 = calc_active_blocks_regs(512, 32, 0)
        blocks_33 = calc_active_blocks_regs(512, 33, 0)
        assert blocks_33 < blocks_32  # 33 rounds up to 48, fewer blocks

    def test_st_granule_8(self):
        """ST register count is aligned up to multiples of 8."""
        blocks_1 = calc_active_blocks_regs(512, 0, 1)
        blocks_8 = calc_active_blocks_regs(512, 0, 8)
        assert blocks_1 == blocks_8

    def test_st_granule_boundary(self):
        """ST values at granule boundary don't round up."""
        blocks_64 = calc_active_blocks_regs(512, 0, 64)
        blocks_65 = calc_active_blocks_regs(512, 0, 65)
        assert blocks_65 < blocks_64


# ── Encoding limits ────────────────────────────────────────────────

class TestEncodingLimits:
    def test_mt_capped_at_256(self):
        """MT register count is capped at 256 (v0-v255)."""
        blocks_256 = calc_active_blocks_regs(512, 256, 0)
        blocks_300 = calc_active_blocks_regs(512, 300, 0)
        assert blocks_256 == blocks_300  # 300 is capped to 256

    def test_st_capped_at_104(self):
        """ST register count is capped at 104 (s0-s103)."""
        blocks_104 = calc_active_blocks_regs(512, 0, 104)
        blocks_200 = calc_active_blocks_regs(512, 0, 200)
        assert blocks_104 == blocks_200  # 200 is capped to 104

    def test_mt_256_is_minimum_capacity(self):
        """At MT=256 (aligned=256), each wave uses all 32768 PEU slots."""
        # 32768 // (256*64) = 2 waves/PEU, 2*4=8, 8//8=1 block
        blocks = calc_active_blocks_regs(512, 256, 0)
        assert blocks == 1

    def test_st_104_is_minimum_capacity(self):
        """At ST=104 (aligned=104), each wave uses 6656 of 51200 PEU slots."""
        # 51200 // (104*64) = 7 waves/PEU, 7*4=28, 28//8=3
        blocks = calc_active_blocks_regs(512, 0, 104)
        assert blocks == 3


# ── Occupancy integration ──────────────────────────────────────────

class TestOccupancyIntegration:
    def test_register_spill_case(self):
        """01_register_spill: MT=98, ST=108, bs=512 → 2 blocks, 50%."""
        occ = calc_occupancy(512, 98, 108, 0)
        assert occ["active_blocks_per_ap"] == 2
        assert occ["occupancy_pct"] == 50.0
        assert occ["limiting_factor"] == "registers"

    def test_low_register_kernel(self):
        """Low register usage → occupancy limited by waves, not registers."""
        occ = calc_occupancy(512, 4, 16, 0)
        assert occ["occupancy_pct"] == 100.0
        assert occ["limiting_factor"] == "waves"

    def test_shared_memory_limits_before_registers(self):
        """When shared memory is the bottleneck, it limits blocks."""
        occ = calc_occupancy(512, 4, 16, 65536)
        assert occ["limiting_factor"] == "shared_memory"
        assert occ["active_blocks_per_ap"] == 1

    def test_combined_register_and_smem(self):
        """Both register and shared memory constraints apply; min wins."""
        # MT/ST allow 16 blocks, smem allows 2 → smem limits
        occ = calc_occupancy(512, 4, 16, 32768)
        assert occ["active_blocks_per_ap"] == 2
        assert occ["limiting_factor"] == "shared_memory"

    def test_zero_register_usage(self):
        """Zero registers → no register constraint."""
        blocks = calc_active_blocks_regs(512, 0, 0)
        assert blocks == float('inf')

    def test_high_register_pressure_both(self):
        """High MT and ST: both pools constrain, min wins."""
        occ = calc_occupancy(512, 77, 80, 0)
        # MT=77 aligned=80: 32768//(80*64)=6, 6*4=24, 24//8=3
        # ST=80: 51200//(80*64)=10, 10*4=40, 40//8=5
        # min(3, 5) = 3
        assert occ["active_blocks_per_ap"] == 3
        assert occ["limiting_factor"] == "registers"


# ── Block size interaction ─────────────────────────────────────────

class TestBlockSizeInteraction:
    def test_small_block_more_blocks(self):
        """Smaller block size allows more blocks per AP."""
        occ_256 = calc_occupancy(256, 4, 16, 0)
        occ_512 = calc_occupancy(512, 4, 16, 0)
        assert occ_256["active_blocks_per_ap"] >= occ_512["active_blocks_per_ap"]

    def test_non_wavefront_aligned_block(self):
        """Block size not aligned to wavefront wastes wave capacity."""
        occ_33 = calc_occupancy(33, 4, 11, 0)
        assert occ_33["waves_per_block"] == 1  # ceil(33/64)

    def test_suggest_block_size(self):
        """suggest_block_size returns sorted candidates."""
        suggestions = suggest_block_size(4, 16, 0)
        assert len(suggestions) > 0
        # First suggestion should have highest occupancy
        assert suggestions[0][1] >= suggestions[1][1]
