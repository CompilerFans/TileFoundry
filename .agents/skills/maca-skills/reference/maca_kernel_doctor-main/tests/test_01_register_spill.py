"""
Test for 01_register_spill.maca
Tests the registerSpillKernel against expected findings
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from lib.elf_parser import parse_fatbin
from lib.occupancy import calc_occupancy
from lib.static_analyzer import analyze_kernel


EXAMPLES_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'examples')


def test_register_spill_kernel():
    """Test registerSpillKernel expected findings
    Now 01_register_spill.maca is focused on register spill and private memory detection:
    - R001: MT register overflow (critical)
    - R002: ST register overflow (critical)
    - R008: Stack frame usage indicates register spilling (critical)
    - R009: No __launch_bounds__ (info)
    - No longer triggers R004 (shared memory removed)
    """
    obj_file = os.path.join(EXAMPLES_DIR, '01_register_spill.o')
    assert os.path.exists(obj_file), f"Object file not found: {obj_file}"

    kernels = parse_fatbin(obj_file)
    # Only __global__ functions are exported - consumeArray is __device__ so not in the list
    assert len(kernels) == 1, "Expected exactly 1 __global__ kernel in 01_register_spill"

    # Get the main kernel
    main_kernel = kernels[0]
    assert 'registerSpillKernel' in main_kernel.name
    assert main_kernel is not None, "Expected registerSpillKernel"

    # Calculate occupancy
    bs = main_kernel.max_block_size or 256
    occ = calc_occupancy(bs, main_kernel.mtreg_count, main_kernel.streg_count, main_kernel.share_memory_size)

    findings = analyze_kernel(main_kernel, occ, block_size=bs)
    found_rules = {f.rule_id for f in findings}

    # Should trigger register and spill checks.
    assert 'R001' in found_rules, "Expected R001: MT register overflow"
    assert 'R002' in found_rules, "Expected R002: ST register overflow"
    assert 'R008' in found_rules, "Expected R008: stack/private spill evidence"
    assert 'R014' not in found_rules, "R014 should not duplicate ambiguous fatbin spill evidence"
    assert 'R009' in found_rules, "Expected R009: no __launch_bounds__"

    # Should NOT trigger shared memory check now
    assert 'R004' not in found_rules, "R004 (shared memory) should not be triggered anymore"

    # Verify the values
    assert main_kernel.mtreg_count > 64, "MT registers should be > 64"
    assert main_kernel.streg_count > 48, "ST registers should be > 48"
    # stack_frame may not be explicit in mc_fatbin, but parser normalizes the
    # ambiguous private_memory_size evidence into R008 stack/spill evidence.
