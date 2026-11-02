"""
Test for 05_tiny_kernel.maca
Tests the tinyKernel against expected findings
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lib.elf_parser import parse_fatbin
from lib.occupancy import calc_occupancy
from lib.static_analyzer import analyze_kernel


EXAMPLES_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'examples')


def test_tiny_kernel():
    """Test tinyKernel expected findings"""
    obj_file = os.path.join(EXAMPLES_DIR, '05_tiny_kernel.o')
    assert os.path.exists(obj_file), f"Object file not found: {obj_file}"

    kernels = parse_fatbin(obj_file)
    assert len(kernels) == 1, "Expected exactly 1 kernel"

    kernel = kernels[0]

    bs = kernel.max_block_size or 512
    occ = calc_occupancy(bs, kernel.mtreg_count, kernel.streg_count, kernel.share_memory_size)

    findings = analyze_kernel(kernel, occ, block_size=bs)
    found_rules = [f.rule_id for f in findings]

    assert 'R012' in found_rules
