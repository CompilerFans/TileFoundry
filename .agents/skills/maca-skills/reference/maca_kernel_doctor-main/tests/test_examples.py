"""
Tests for examples
Tests each example kernel against expected findings
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import subprocess
import tempfile
import unittest

from lib.elf_parser import parse_fatbin, KernelMeta
from lib.occupancy import calc_occupancy
from lib.static_analyzer import analyze_kernel, Severity, Finding
from lib.device_info import get_device_info

EXAMPLES_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'examples')
MXCC_PATH = '/opt/maca/mxgpu_llvm/bin/mxcc'
MXCC_FLAGS = ['-c', '--resource-usage']


class TestExampleKernel(unittest.TestCase):
    """Base test class for example kernel tests"""

    def run_mxcc(self, source_file, output_file):
        """Run mxcc to compile a kernel to object file"""
        cmd = [MXCC_PATH] + MXCC_FLAGS + [
            '-o', output_file,
            source_file
        ]
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True
        )

        if result.returncode != 0:
            print(f"Compilation failed: {result.stderr}")
            return False
        return True

    def analyze_kernel_from_file(self, filename, kernel_name, block_size=None):
        """Compile and analyze a kernel from source file"""
        base_name = os.path.splitext(filename)[0]
        obj_path = os.path.join(EXAMPLES_DIR, f"{base_name}.o")

        # Check if object file exists
        if not os.path.exists(obj_path):
            # Try to compile
            if not self.run_mxcc(os.path.join(EXAMPLES_DIR, filename), obj_path):
                return None, None

        try:
            kernels = parse_fatbin(obj_path)
        except Exception as e:
            print(f"Parsing error: {e}")
            return None, None

        for kernel in kernels:
            if kernel_name in kernel.name:
                bs = block_size or kernel.max_block_size or 512
                occ = calc_occupancy(bs, kernel.mtreg_count, kernel.streg_count, kernel.share_memory_size)
                findings = analyze_kernel(kernel, occ, block_size=bs)
                return kernel, findings

        return None, None


class TestRegisterSpill(TestExampleKernel):
    """Test for 01_register_spill.maca"""

    def test_register_spill_kernel(self):
        """Test registerSpillKernel expected findings
        01_register_spill now focuses on register spill and private memory:
        - R001: MT register overflow
        - R002: ST register overflow
        - R008: Stack frame indicates register spilling
        - R009: no __launch_bounds__
        No longer triggers R004 (shared memory removed)
        """
        kernel, findings = self.analyze_kernel_from_file(
            '01_register_spill.maca',
            'registerSpillKernel'
        )
        self.assertIsNotNone(kernel)
        self.assertIsNotNone(findings)

        # Check expected findings
        found_rules = [f.rule_id for f in findings]
        self.assertIn('R001', found_rules)
        self.assertIn('R002', found_rules)
        self.assertIn('R008', found_rules)
        self.assertNotIn('R014', found_rules)
        self.assertIn('R009', found_rules)


class TestLowOccupancySmem(TestExampleKernel):
    """Test for 02_low_occupancy_smem.maca"""

    def test_low_occ_smem_kernel(self):
        """Test lowOccSmemKernel expected findings"""
        kernel, findings = self.analyze_kernel_from_file(
            '02_low_occupancy_smem.maca',
            'lowOccSmemKernel'
        )
        self.assertIsNotNone(kernel)
        self.assertIsNotNone(findings)

        found_rules = [f.rule_id for f in findings]
        self.assertIn('R004', found_rules)
        self.assertIn('R009', found_rules)


class TestLowOccupancyRegs(TestExampleKernel):
    """Test for 03_low_occupancy_regs.maca"""

    def test_low_occ_regs_kernel(self):
        """Test lowOccRegsKernel expected findings"""
        kernel, findings = self.analyze_kernel_from_file(
            '03_low_occupancy_regs.maca',
            'lowOccRegsKernel'
        )
        self.assertIsNotNone(kernel)
        self.assertIsNotNone(findings)

        found_rules = [f.rule_id for f in findings]
        self.assertIn('R004', found_rules)
        self.assertIn('R009', found_rules)


class TestSuboptimalBlocksize(TestExampleKernel):
    """Test for 04_suboptimal_blocksize.maca"""

    def test_suboptimal_block_kernel(self):
        """Test suboptimalBlockKernel expected findings"""
        kernel, findings = self.analyze_kernel_from_file(
            '04_suboptimal_blocksize.maca',
            'suboptimalBlockKernel',
            block_size=33,
        )
        self.assertIsNotNone(kernel)
        self.assertIsNotNone(findings)

        found_rules = [f.rule_id for f in findings]
        self.assertIn('R005', found_rules)
        self.assertIn('R006', found_rules)


class TestTinyKernel(TestExampleKernel):
    """Test for 05_tiny_kernel.maca"""

    def test_tiny_kernel(self):
        """Test tinyKernel expected findings"""
        kernel, findings = self.analyze_kernel_from_file(
            '05_tiny_kernel.maca',
            'tinyKernel'
        )
        self.assertIsNotNone(kernel)
        self.assertIsNotNone(findings)

        found_rules = [f.rule_id for f in findings]
        self.assertIn('R012', found_rules)


class TestRegistersPrivate(TestExampleKernel):
    """Test for 07_registers_private.maca"""

    def test_register_spill_kernel(self):
        """Test vectorAddKernel expected findings"""
        kernel, findings = self.analyze_kernel_from_file(
            '07_registers_private.maca',
            'vectorAddKernel'
        )
        self.assertIsNotNone(kernel)
        self.assertIsNotNone(findings)

        found_rules = [f.rule_id for f in findings]
        self.assertIn('R012', found_rules)

    def test_private_memory_kernel(self):
        """Test vectorMulKernel expected findings"""
        kernel, findings = self.analyze_kernel_from_file(
            '07_registers_private.maca',
            'vectorMulKernel'
        )
        self.assertIsNotNone(kernel)
        self.assertIsNotNone(findings)

        found_rules = [f.rule_id for f in findings]
        self.assertIn('R012', found_rules)

    def test_stack_frame_kernel(self):
        """Test highRegisterPressureKernel for stack frame and private memory
        - R001: MT register overflow
        - R002: ST register overflow
        - R008: Stack frame detection
        - R009: no __launch_bounds__
        """
        kernel, findings = self.analyze_kernel_from_file(
            '07_registers_private.maca',
            'highRegisterPressureKernel'
        )
        self.assertIsNotNone(kernel)
        self.assertIsNotNone(findings)

        found_rules = [f.rule_id for f in findings]
        self.assertIn('R001', found_rules)
        self.assertIn('R002', found_rules)
        self.assertIn('R008', found_rules)
        self.assertNotIn('R014', found_rules)
        self.assertIn('R009', found_rules)


def run_tests():
    """Run all tests"""
    test_loader = unittest.TestLoader()
    test_runner = unittest.TextTestRunner(verbosity=2)

    # Run all tests from this module
    test_suite = test_loader.loadTestsFromModule(sys.modules['__main__'])
    test_result = test_runner.run(test_suite)

    # Return exit code based on test result
    if test_result.wasSuccessful():
        return 0
    else:
        return 1


if __name__ == '__main__':
    sys.exit(run_tests())
