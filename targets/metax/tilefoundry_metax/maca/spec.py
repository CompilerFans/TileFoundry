"""Typed schemas for installed MACA architecture and device profiles."""

from __future__ import annotations

from tilefoundry.target.hardware.envelope import HardwareDocument, SchemaValidationError
from tilefoundry.target.hardware.schema import SchemaReader

from .architecture import MacaArchitecture
from .device import MacaDevice

ARCHITECTURE_SCHEMA = "tilefoundry.maca.architecture/v1"
DEVICE_SCHEMA = "tilefoundry.maca.device/v1"
C500_ARCHITECTURE_ID = "metax.c500.architecture"
C500_DEVICE_ID = "metax.c500"


def build_maca_architecture(document: HardwareDocument) -> MacaArchitecture:
    reader = SchemaReader(document)
    result = MacaArchitecture(
        name=reader.text("identity.name"),
        ap_count=reader.integer("compute.ap_count", unit="count"),
        peu_per_ap=reader.integer("compute.peu_per_ap", unit="count"),
        threads_per_peu=reader.integer("compute.threads_per_peu", unit="thread"),
        wavefront_width=reader.integer("compute.wavefront_width", unit="thread"),
        capabilities=reader.names("instruction.capabilities"),
        shared_memory_per_ap_bytes=reader.integer("memory.shared.per_ap", unit="byte"),
        registers_per_ap_bytes=reader.integer("memory.register.per_ap", unit="byte"),
        shared_l1_capacity_per_ap_bytes=reader.optional_integer(
            "memory.shared_l1.per_ap", unit="byte"
        ),
        shared_bandwidth_bytes_per_cycle_per_ap=reader.optional_integer(
            "memory.shared.bandwidth", unit="byte/cycle/ap"
        ),
        f32_flops_per_cycle_per_ap=reader.optional_integer(
            "compute.f32", unit="flop/cycle/ap"
        ),
        bf16_flops_per_cycle_per_ap=reader.optional_integer(
            "compute.bf16", unit="flop/cycle/ap"
        ),
        special_ops_per_cycle_per_ap=reader.optional_integer(
            "compute.special", unit="op/cycle/ap"
        ),
        register_bandwidth_bytes_per_cycle_per_ap=reader.optional_integer(
            "memory.register.bandwidth", unit="byte/cycle/ap"
        ),
    )
    reader.close()
    if result.wavefront_width != result.peu_per_ap * result.threads_per_peu:
        raise SchemaValidationError(
            f"{document.id}: wavefront width must equal PEUs per AP times threads per PEU"
        )
    return result


def build_maca_device(document: HardwareDocument) -> MacaDevice:
    reader = SchemaReader(document)
    result = MacaDevice(
        name=reader.text("identity.name"),
        dram_capacity_bytes=reader.integer("memory.dram.capacity", unit="byte"),
        l2_capacity_bytes=reader.optional_integer("memory.l2.capacity", unit="byte"),
        dram_bandwidth_bytes_per_second=reader.optional_integer(
            "memory.dram.bandwidth", unit="byte/s"
        ),
        core_clock_hz=reader.optional_integer("compute.core_clock", unit="Hz"),
        gmem_latency_ns=reader.optional_integer("memory.dram.latency", unit="ns"),
    )
    reader.close()
    return result


__all__ = [
    "ARCHITECTURE_SCHEMA",
    "C500_ARCHITECTURE_ID",
    "C500_DEVICE_ID",
    "DEVICE_SCHEMA",
    "build_maca_architecture",
    "build_maca_device",
]
