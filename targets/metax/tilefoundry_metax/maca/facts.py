"""Analyzer facts projected from the documented C500 profile."""

from __future__ import annotations

from tilefoundry.analysis.facts import (
    ExplicitMemoryLevelFacts,
    ImplicitMemoryLevelFacts,
    MemoryHierarchyFacts,
    MemoryLevelRelation,
    MemoryRelationKind,
    PerformanceServiceFacts,
    ThroughputFacts,
)
from tilefoundry.ir.types import DType

from .target import MacaTarget


def memory_hierarchy(target: MacaTarget, query: object = None) -> MemoryHierarchyFacts:
    """Return C500 addressable storage and cache hierarchy."""
    del query
    architecture, device = target.architecture, target.device
    return MemoryHierarchyFacts(
        explicit_levels=(
            ExplicitMemoryLevelFacts("gmem", device.dram_capacity_bytes, "device", "target"),
            ExplicitMemoryLevelFacts(
                "smem", architecture.shared_memory_per_ap_bytes, "cta", "cta"
            ),
            ExplicitMemoryLevelFacts(
                "rmem", architecture.registers_per_ap_bytes, "cta", "thread"
            ),
        ),
        implicit_levels=(
            ImplicitMemoryLevelFacts(
                "l1", architecture.shared_l1_capacity_per_ap_bytes, "cta"
            ),
            ImplicitMemoryLevelFacts("l2", device.l2_capacity_bytes, "device"),
        ),
        relations=(
            MemoryLevelRelation(MemoryRelationKind.CACHES, "l1", "l2"),
            MemoryLevelRelation(MemoryRelationKind.CACHES, "l2", "gmem"),
        ),
    )


def throughput(target: MacaTarget, query: object = None) -> ThroughputFacts:
    """Return only rates with valid per-second evidence.

    Static ceilings are projected only where the reference supplies the needed
    rate and clock. The scalar F32 rate is a derived one-FMA-per-lane envelope;
    matrix-unit peaks are not inferred from it.
    """
    del query
    rate = target.device.dram_bandwidth_bytes_per_second
    clock = target.device.core_clock_hz
    f32_rate = target.architecture.f32_flops_per_cycle_per_ap
    bf16_rate = target.architecture.bf16_flops_per_cycle_per_ap
    peak_flops = (
        tuple(
            (dtype, rate * clock * target.architecture.ap_count)
            for dtype, rate in ((DType.f32, f32_rate), (DType.bf16, bf16_rate))
            if rate is not None
        )
        if clock is not None
        else ()
    )
    return ThroughputFacts(peak_flops, rate, "gmem")


def performance_service(target: MacaTarget, query: object = None) -> PerformanceServiceFacts:
    """Project only rates whose units can be resolved from the profile."""
    unit = "cta" if query is None else str(query[0] if isinstance(query, tuple) else query)
    if unit not in ("gpu", "cta", "thread"):
        raise ValueError(f"MACA performance services have no topology level {unit!r}")
    bandwidth: tuple[tuple[str, int], ...] = ()
    rate = target.device.dram_bandwidth_bytes_per_second
    if rate is not None:
        units = {
            "gpu": 1,
            "cta": target.architecture.ap_count,
            "thread": target.architecture.ap_count * target.architecture.wavefront_width,
        }[unit]
        bandwidth = (("gmem", rate // units),)
    shared_rate = target.architecture.shared_bandwidth_bytes_per_cycle_per_ap
    clock = target.device.core_clock_hz
    if shared_rate is not None and clock is not None and unit in ("cta", "thread"):
        units = 1 if unit == "cta" else target.architecture.wavefront_width
        shared_bytes_per_second = shared_rate * clock
        bandwidth += (("smem", shared_bytes_per_second // units),)
    register_rate = target.architecture.register_bandwidth_bytes_per_cycle_per_ap
    if register_rate is not None and clock is not None and unit in ("cta", "thread"):
        units = 1 if unit == "cta" else target.architecture.wavefront_width
        bandwidth += (("rmem", register_rate * clock // units),)
    f32_rate = target.architecture.f32_flops_per_cycle_per_ap
    clock = target.device.core_clock_hz
    flops: tuple[tuple[DType, int], ...] = ()
    bf16_rate = target.architecture.bf16_flops_per_cycle_per_ap
    if clock is not None and unit in ("cta", "thread"):
        units = 1 if unit == "cta" else target.architecture.wavefront_width
        flops = tuple(
            (dtype, rate * clock // units)
            for dtype, rate in ((DType.f32, f32_rate), (DType.bf16, bf16_rate))
            if rate is not None
        )
    special_rate = target.architecture.special_ops_per_cycle_per_ap
    ops = (
        (("special", special_rate * clock // units),)
        if special_rate is not None and clock is not None and unit in ("cta", "thread")
        else ()
    )
    return PerformanceServiceFacts(flops, ops, bandwidth, unit, allow_unpriced=True)


__all__ = ["memory_hierarchy", "performance_service", "throughput"]
