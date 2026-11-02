"""Facts projected by the analyzer-facing MetaX target."""

from __future__ import annotations

from dataclasses import replace

import pytest
from tilefoundry.ir.types import DType

from tilefoundry.analysis.facts import (
    MemoryHierarchyFacts,
    PerformanceServiceFacts,
    ThroughputFacts,
)
from tilefoundry.target import TopologyFacts, TopologyLevelFacts, UnsupportedCapabilityError
from tilefoundry_metax import C500Target, MacaTarget
from tilefoundry_metax.maca.spec import (
    ARCHITECTURE_SCHEMA,
    C500_ARCHITECTURE_ID,
    C500_DEVICE_ID,
    DEVICE_SCHEMA,
)


def test_c500_target_projects_documented_topology() -> None:
    target = MacaTarget()

    topology = target.get_facts(TopologyFacts)
    assert tuple(level.name for level in topology.topologies) == (
        "gpu",
        "cta",
        "thread",
    )
    assert topology.parallel_level == "cta"
    assert topology.level("gpu") == TopologyLevelFacts("gpu", 1, 1, from_target=True)
    assert topology.level("cta") == TopologyLevelFacts("cta", None, 104)
    assert topology.level("thread") == TopologyLevelFacts("thread", 64, 6656)
    assert target.architecture.threads_per_peu == 16
    assert target.architecture.wavefront_width == 64
    assert target.hardware.resolve(C500_ARCHITECTURE_ID).document.schema == ARCHITECTURE_SCHEMA
    assert target.hardware.resolve(C500_DEVICE_ID).document.schema == DEVICE_SCHEMA
    assert target.topology_limit("cta") == 104
    assert C500Target() == target


def test_c500_target_projects_memory_hierarchy_and_owners() -> None:
    memory = MacaTarget().get_facts(MemoryHierarchyFacts)

    assert {
        level.name: (level.capacity_bytes, level.scope, level.owner)
        for level in memory.explicit_levels
    } == {
        "gmem": (65_120 * 1024**2, "device", "target"),
        "smem": (64 * 1024, "cta", "cta"),
        "rmem": (512 * 1024, "cta", "thread"),
    }
    assert memory.implicit("l1").capacity_bytes == 32 * 1024
    assert memory.implicit("l2").capacity_bytes == 8 * 1024**2
    assert memory.backing_level("l1") == "gmem"


def test_c500_rates_project_documented_theoretical_ceilings() -> None:
    target = MacaTarget()

    throughput = target.get_facts(ThroughputFacts)
    services = target.get_facts(PerformanceServiceFacts, ("cta", 1))
    assert throughput.peak_for(DType.f32) == 19_302_400_000_000
    assert throughput.memory_bandwidth_bytes_per_second == 1_800_000_000_000
    assert services.unit == "cta"
    assert services.flops(DType.f32) == 185_600_000_000
    assert services.bandwidth("gmem") == 17_307_692_307
    assert services.bandwidth("smem") == 185_600_000_000
    assert services.flops(DType.bf16) is None
    assert services.ops("special") is None
    assert services.bandwidth("rmem") is None
    assert services.allow_unpriced


def test_c500_device_facts_include_clock_and_bandwidth_but_keep_latency_unknown() -> None:
    target = MacaTarget()
    assert target.device.core_clock_hz == 1_450_000_000
    assert target.device.dram_bandwidth_bytes_per_second == 1_800_000_000_000
    assert target.device.gmem_latency_ns is None
    assert target.architecture.shared_bandwidth_bytes_per_cycle_per_ap == 128
    assert target.architecture.shared_l1_capacity_per_ap_bytes == 32 * 1024
    assert target.get_facts(ThroughputFacts).memory_bandwidth_bytes_per_second == 1_800_000_000_000


def test_shared_bandwidth_converts_only_with_a_clock() -> None:
    target = MacaTarget(
        architecture=MacaTarget().architecture,
        device=replace(MacaTarget().device, core_clock_hz=1_000_000_000),
    )
    services = target.get_facts(PerformanceServiceFacts, ("cta", 1))
    assert services.bandwidth("smem") == 128_000_000_000


def test_optional_calibrated_rates_project_at_cta_and_thread_scope() -> None:
    base = MacaTarget()
    architecture = replace(
        base.architecture,
        bf16_flops_per_cycle_per_ap=256,
        special_ops_per_cycle_per_ap=2,
        register_bandwidth_bytes_per_cycle_per_ap=64,
    )
    target = MacaTarget(architecture=architecture, device=base.device)

    cta = target.get_facts(PerformanceServiceFacts, ("cta", 1))
    thread = target.get_facts(PerformanceServiceFacts, ("thread", 1))
    throughput = target.get_facts(ThroughputFacts)
    assert cta.flops(DType.bf16) == 371_200_000_000
    assert cta.ops("special") == 2_900_000_000
    assert cta.bandwidth("rmem") == 92_800_000_000
    assert thread.flops(DType.bf16) == 5_800_000_000
    assert thread.ops("special") == 45_312_500
    assert thread.bandwidth("rmem") == 1_450_000_000
    assert throughput.peak_for(DType.bf16) == 38_604_800_000_000


def test_unsupported_maca_facts_and_topology_fail_clearly() -> None:
    class UnknownFacts:
        pass

    target = MacaTarget()
    with pytest.raises(UnsupportedCapabilityError, match="no Facts projection"):
        target.get_facts(UnknownFacts)
    with pytest.raises(ValueError, match="supported levels"):
        target.topology_limit("warp")


def test_standard_analyzers_are_selected_for_maca() -> None:
    target = MacaTarget()

    assert target.get_analyzer("memory").selector == "memory"
    assert target.get_analyzer("roofline").selector == "roofline"
