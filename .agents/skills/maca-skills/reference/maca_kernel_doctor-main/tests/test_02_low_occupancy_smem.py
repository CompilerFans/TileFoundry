"""
Test for 02_low_occupancy_smem.maca
Tests the lowOccSmemKernel against expected findings
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lib.elf_parser import parse_fatbin
from lib.occupancy import calc_occupancy
from lib.static_analyzer import analyze_kernel


EXAMPLES_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'examples')


def test_low_occ_smem_kernel():
    """Test lowOccSmemKernel expected findings"""
    obj_file = os.path.join(EXAMPLES_DIR, '02_low_occupancy_smem.o')
    assert os.path.exists(obj_file), f"Object file not found: {obj_file}"

    kernels = parse_fatbin(obj_file)
    assert len(kernels) == 1, "Expected exactly 1 kernel"

    kernel = kernels[0]

    bs = kernel.max_block_size or 512
    occ = calc_occupancy(bs, kernel.mtreg_count, kernel.streg_count, kernel.share_memory_size)

    findings = analyze_kernel(kernel, occ, block_size=bs)
    found_rules = [f.rule_id for f in findings]

    assert 'R004' in found_rules
    assert 'R009' in found_rules
