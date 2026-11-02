"""Analyzer-facing target composition for MetaX C500/MACA."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache
from typing import ClassVar

from tilefoundry.target.base import HardwareSpec, Target, check_compatible, register_target
from tilefoundry.target.facts import (
    MemoryExecutionFacts,
    TopologyFacts,
    TopologyLevelFacts,
    facts_result,
)
from tilefoundry.utils.python_source import PythonExpr

from .architecture import MacaArchitecture
from .device import MacaDevice
from .spec import (
    ARCHITECTURE_SCHEMA,
    C500_ARCHITECTURE_ID,
    C500_DEVICE_ID,
    DEVICE_SCHEMA,
    build_maca_architecture,
    build_maca_device,
)


_HARDWARE = HardwareSpec(
    package="tilefoundry_metax.maca.hardware",
    schemas={
        ARCHITECTURE_SCHEMA: build_maca_architecture,
        DEVICE_SCHEMA: build_maca_device,
    },
)


@cache
def _default_profile() -> tuple[MacaArchitecture, MacaDevice]:
    architecture = _HARDWARE.resolve(C500_ARCHITECTURE_ID)
    device = _HARDWARE.resolve(C500_DEVICE_ID)
    check_compatible(architecture, device)
    return architecture.value, device.value


def _default_architecture() -> MacaArchitecture:
    return _default_profile()[0]


def _default_device() -> MacaDevice:
    return _default_profile()[1]


@register_target
@dataclass(frozen=True)
class MacaTarget(Target):
    """A fixed C500 profile used by TileFoundry analysis."""

    name: ClassVar[str] = "maca"
    hardware: ClassVar[HardwareSpec] = _HARDWARE
    architecture: MacaArchitecture = field(default_factory=_default_architecture)
    device: MacaDevice = field(default_factory=_default_device)

    @property
    def identity(self) -> str:
        return "metax.c500"

    def _topology_facts(self) -> TopologyFacts:
        arch = self.architecture
        return TopologyFacts(
            (
                TopologyLevelFacts("gpu", 1, 1, from_target=True),
                TopologyLevelFacts("cta", None, arch.ap_count),
                TopologyLevelFacts(
                    "thread",
                    arch.topology_limit("thread"),
                    arch.ap_count * arch.topology_limit("thread"),
                ),
            ),
            parallel_level="cta",
        )

    def topology_limit(self, name: str) -> int:
        """Return the documented hardware extent for one topology level."""
        limits = {
            "gpu": 1,
            "cta": self.architecture.ap_count,
            "thread": self.architecture.topology_limit("thread"),
        }
        try:
            return limits[name]
        except KeyError:
            raise ValueError(
                f"maca: unsupported topology level {name!r}; supported levels are {tuple(limits)}"
            ) from None

    def get_facts(self, facts_type: type, query: object | None = None):
        """Project C500 hardware into target and analyzer Facts aggregates."""
        if facts_type is TopologyFacts and query is None:
            return facts_result(self, facts_type, self._topology_facts())
        if facts_type is MemoryExecutionFacts and query is None:
            return facts_result(
                self,
                facts_type,
                MemoryExecutionFacts(("cta", "thread")),
            )
        if facts_type is TopologyLevelFacts:
            level = self._topology_facts().level(query if isinstance(query, str) else None)
            if level is not None:
                return facts_result(self, facts_type, level)
            return super().get_facts(facts_type, query)

        from tilefoundry.analysis.facts import (  # noqa: PLC0415
            MemoryHierarchyFacts,
            PerformanceServiceFacts,
            ThroughputFacts,
        )

        from .facts import (  # noqa: PLC0415
            memory_hierarchy,
            performance_service,
            throughput,
        )

        projections = {
            MemoryHierarchyFacts: memory_hierarchy,
            PerformanceServiceFacts: performance_service,
            ThroughputFacts: throughput,
        }
        projection = projections.get(facts_type)
        if projection is not None:
            return facts_result(self, facts_type, projection(self, query))
        return super().get_facts(facts_type, query)

    def torch_device_type(self) -> str:
        """MACA exposes its PyTorch device through the CUDA-compatible API."""
        return "cuda"

    def to_python(self) -> PythonExpr:
        if type(self) is MacaTarget and self == MacaTarget():
            return PythonExpr(("from tilefoundry_metax import MacaTarget",), "MacaTarget()")
        return super().to_python()


C500Target = MacaTarget


__all__ = ["C500Target", "MacaTarget"]
