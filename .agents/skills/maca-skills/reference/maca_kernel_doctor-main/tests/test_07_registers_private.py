"""
Test for 07_registers_private.maca
Tests register spill and private memory detection.
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lib.elf_parser import parse_fatbin
from lib.occupancy import calc_occupancy
from lib.static_analyzer import analyze_kernel


EXAMPLES_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'examples')


def test_register_pressure_and_private_memory():
    """Test high register pressure and private memory/stack frame detection

    This file contains:
    - One bad kernel with high register pressure and stack/private spill evidence (R001, R002, R008, R009)
    - Two good small vector kernels (R012)
    """
    obj_file = os.path.join(EXAMPLES_DIR, '07_registers_private.o')
    assert os.path.exists(obj_file), f"Object file not found: {obj_file}"

    kernels = parse_fatbin(obj_file)
    assert len(kernels) == 3, "Expected 3 kernels: 1 bad + 2 good"

    # Find the bad kernel (high register pressure)
    bad_kernel = None
    good_kernels = []
    for kernel in kernels:
        if 'highRegisterPressureKernel' in kernel.name:
            bad_kernel = kernel
        else:
            good_kernels.append(kernel)

    assert bad_kernel is not None, "Expected highRegisterPressureKernel"
    assert len(good_kernels) == 2, "Expected two vector kernels"

    # Check bad kernel findings
    bs = bad_kernel.max_block_size or 512
    occ = calc_occupancy(bs, bad_kernel.mtreg_count, bad_kernel.streg_count, bad_kernel.share_memory_size)
    findings = analyze_kernel(bad_kernel, occ, block_size=bs)
    found_rules = {f.rule_id for f in findings}

    # Should trigger: R001 (MT high), R002 (ST critical), R008 (stack/private spill), R009 (no __launch_bounds__)
    assert 'R001' in found_rules, "Expected R001: MT register overflow"
    assert 'R002' in found_rules, "Expected R002: ST register overflow"
    assert 'R008' in found_rules, "Expected R008: stack/private spill evidence"
    assert 'R014' not in found_rules, "R014 should not duplicate ambiguous fatbin spill evidence"
    assert 'R009' in found_rules, "Expected R009: no __launch_bounds__"

    # Verify the values match expectations
    assert bad_kernel.mtreg_count > 64, "MT registers should exceed warning threshold (64)"
    assert bad_kernel.streg_count > 48, "ST registers should exceed critical threshold (48)"
    # stack_frame may be zero in raw mc_fatbin; parser normalizes ambiguous
    # private_memory_size evidence into stack/spill evidence for R008.

    # Check good vector kernels
    for kernel in good_kernels:
        bs = kernel.max_block_size or 512
        occ = calc_occupancy(bs, kernel.mtreg_count, kernel.streg_count, kernel.share_memory_size)
        findings = analyze_kernel(kernel, occ, block_size=bs)
        found_rules = {f.rule_id for f in findings}
        assert 'R012' in found_rules, "Small vector kernels should trigger R012 (small kernel)"
