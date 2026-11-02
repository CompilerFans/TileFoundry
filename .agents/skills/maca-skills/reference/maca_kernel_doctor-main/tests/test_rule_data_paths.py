"""Focused tests for rule evidence data paths."""

from lib.elf_parser import KernelMeta
from lib.occupancy import calc_occupancy
from lib.static_analyzer import Severity, analyze_kernel


def test_ambiguous_fatbin_private_memory_reports_r008_only():
    meta = KernelMeta(
        name="ambiguousSpillKernel",
        mtreg_count=96,
        streg_count=16,
        share_memory_size=0,
        max_block_size=256,
        stack_frame=128,
        stack_frame_source="fatbin_private_memory_size",
        private_memory_size=0,
    )
    occ = calc_occupancy(
        meta.max_block_size,
        meta.mtreg_count,
        meta.streg_count,
        meta.share_memory_size,
    )

    findings = analyze_kernel(meta, occ)
    rule_ids = {finding.rule_id for finding in findings}

    assert "R008" in rule_ids
    assert "R014" not in rule_ids


def test_explicit_private_memory_reports_r014():
    meta = KernelMeta(
        name="explicitPrivateKernel",
        mtreg_count=16,
        streg_count=16,
        share_memory_size=0,
        max_block_size=256,
        private_memory_size=96,
        private_memory_source="fatbin_private_memory_size",
    )
    occ = calc_occupancy(
        meta.max_block_size,
        meta.mtreg_count,
        meta.streg_count,
        meta.share_memory_size,
    )

    findings = analyze_kernel(meta, occ)
    rule_ids = {finding.rule_id for finding in findings}

    assert "R008" not in rule_ids
    assert "R014" in rule_ids


def test_r013_fires_when_memory_width_data_is_present():
    meta = KernelMeta(
        name="narrowMemoryKernel",
        mtreg_count=16,
        streg_count=16,
        share_memory_size=0,
        max_block_size=256,
        memory_access_widths={32: 8, 64: 1},
    )
    occ = calc_occupancy(
        meta.max_block_size,
        meta.mtreg_count,
        meta.streg_count,
        meta.share_memory_size,
    )

    findings = analyze_kernel(meta, occ)
    r013 = [finding for finding in findings if finding.rule_id == "R013"]

    assert len(r013) == 1
    assert r013[0].severity == Severity.CRITICAL
