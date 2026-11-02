"""MACA architecture capabilities represented by analyzer profiles."""

from __future__ import annotations

from dataclasses import dataclass

from tilefoundry.target.base import Architecture


@dataclass(frozen=True)
class MacaArchitecture(Architecture):
    """C500 execution geometry and per-AP resources."""

    name: str = "c500"
    ap_count: int = 104
    peu_per_ap: int = 4
    threads_per_peu: int = 16
    wavefront_width: int = 64
    capabilities: tuple[str, ...] = ()
    shared_memory_per_ap_bytes: int = 65_536
    registers_per_ap_bytes: int = 524_288
    shared_l1_capacity_per_ap_bytes: int | None = None
    shared_bandwidth_bytes_per_cycle_per_ap: int | None = None
    f32_flops_per_cycle_per_ap: int | None = None
    bf16_flops_per_cycle_per_ap: int | None = None
    special_ops_per_cycle_per_ap: int | None = None
    register_bandwidth_bytes_per_cycle_per_ap: int | None = None

    def topology_limit(self, name: str) -> int:
        if name == "thread":
            return self.peu_per_ap * self.threads_per_peu
        raise ValueError(f"{self.name}: no architecture limit for topology level {name!r}")


__all__ = ["MacaArchitecture"]
