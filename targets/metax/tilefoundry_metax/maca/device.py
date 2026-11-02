"""MACA device facts that are independent of architecture generation."""

from __future__ import annotations

from dataclasses import dataclass

from tilefoundry.target.base import Device


@dataclass(frozen=True)
class MacaDevice(Device):
    """C500 product and device-wide memory profile."""

    name: str = "c500"
    dram_capacity_bytes: int = 65_120 * 1024**2
    l2_capacity_bytes: int | None = 8_388_608
    dram_bandwidth_bytes_per_second: int | None = None
    core_clock_hz: int | None = None
    gmem_latency_ns: int | None = None


__all__ = ["MacaDevice"]
