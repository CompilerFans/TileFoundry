"""Place modeled work by querying the shared IterationScope tree."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from tilefoundry.ir.core import Call, Expr, get_metadata
from tilefoundry.ir.core import attach_metadata as attach
from tilefoundry.ir.hir.function import Function
from tilefoundry.ir.hir.math.binary import Binary
from tilefoundry.target import UnsupportedCapabilityError
from tilefoundry.target.facts import TopologyFacts, TopologyLevelFacts
from tilefoundry.visitor_registry.valuation import ValuationVisitor

from .compute_cost import inflight_bytes, local_duration_ns
from .errors import AnalysisError
from .facts import PerformanceServiceFacts, ThroughputFacts
from .iteration_scope import IterationScope
from .metadata import (
    ComputeCostMetadata,
    MemoryMetadata,
    PerformanceMetadata,
    PerformanceSummaryMetadata,
    RooflineMetadata,
    TimelineMetadata,
)
from .visitor import AnalyzeContext

SELECTOR = "performance"


@dataclass(frozen=True)
class PerformanceOptions:
    """How one physical unit is filled, and how far one thread's access reaches.

    The model assumes one unit of the selected level per physical unit and
    one synchronous access in flight per thread; a compiled shape that
    differs states ``resident`` (units one physical unit holds at once) and
    ``accesses`` (synchronous accesses one thread keeps outstanding) here.
    Neither changes a position's work, only how many run together and how
    many bytes stay in flight. ``resident`` is the achieved residency, not
    a structural ceiling: threads bound it, resources can lower it.

    ``launch_latency_ns`` is the fixed cost one launch pays before any of
    that work starts -- the dispatch and drain a kernel takes whatever its
    grid. It is added once to a function's roofline, not per call: the
    calls inside a kernel overlap, the launch does not.
    """

    resident_units_per_physical: int = 1
    accesses_in_flight_per_thread: int = 1
    launch_latency_ns: int = 0

    def __post_init__(self) -> None:
        for name in ("resident_units_per_physical", "accesses_in_flight_per_thread"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(
                    f"performance: {name} must be a positive integer, got {value!r}"
                )
        launch = self.launch_latency_ns
        if isinstance(launch, bool) or not isinstance(launch, int) or launch < 0:
            raise ValueError(
                f"performance: launch_latency_ns must be a non-negative integer, got {launch!r}"
            )


@dataclass
class PerformanceContext(AnalyzeContext):
    """State carried through the performance-family expression walk."""

    facts: ThroughputFacts | None = None
    active: int = 1
    parallel: TopologyLevelFacts | None = None
    resident: int = 1
    accesses: int = 1
    occurrences: list[tuple[IterationScope, Call, int]] = field(default_factory=list)
    unpriced: set[str] = field(default_factory=set)


class PerformanceVisitor(ValuationVisitor[None]):
    """Collect one duration per Call in authored order."""

    def visit_Call(self, call, ctx):
        self.visit_operands(call, ctx)
        callee = ctx.callee
        if callee is None:
            return self.default_visit_leaf(call, (), ctx)
        summary = get_metadata(callee, PerformanceSummaryMetadata, ctx=ctx)
        if summary is None:
            raise AnalysisError(f"performance: missing summary for {callee.name!r}")
        waves = _waves(ctx.definitions[id(callee)], ctx.parallel, ctx.resident)
        duration = (summary.timeline.end_ns - summary.timeline.start_ns) // waves
        ctx.unpriced.update(summary.unpriced_services)
        ctx.occurrences.append((ctx.scope, call, duration))

    def default_visit_leaf(
        self, expr: Expr, _operands: tuple[None, ...], ctx: PerformanceContext
    ) -> None:
        if not isinstance(expr, Call):
            return
        scope = ctx.scope
        cost = get_metadata(expr, ComputeCostMetadata)
        moved = get_metadata(expr, MemoryMetadata)
        if cost is None or moved is None:
            raise AnalysisError(f"performance: missing compute/memory record for {expr!r}")
        if ctx.facts is None:
            raise AnalysisError("performance: visitor context is missing target facts")
        inflight = inflight_bytes(
            expr,
            scope,
            ctx.target,
            ctx.facts.bandwidth_level,
            accesses_per_thread=ctx.accesses,
        )
        services = ctx.target.get_facts(
            PerformanceServiceFacts, (ctx.topology_level, ctx.active, inflight, ctx.resident)
        )
        duration = local_duration_ns(
            cost,
            ctx.facts,
            services,
            moved=moved,
            topology_level=ctx.topology_level,
            positions=min(scope.mesh_positions(ctx.topology_level), ctx.active),
            unpriced=ctx.unpriced,
            allow_unpriced=services.allow_unpriced,
        )
        ctx.occurrences.append((scope, expr, duration))


def _waves(scope, level, resident: int = 1) -> int:
    """Whole waves of *level*'s physical units the positions *scope* runs need.

    *resident* is how many units of the level one physical unit holds at once,
    so a level that runs two units per position needs half the waves.
    """
    return -(-scope.active_positions(level.name) // (level.max_physical_units * resident))


def schedule(occurrences, context, *, origin):
    """Schedule one definition relative to its function or call scope."""
    scope_periods: dict[object, int] = defaultdict(int)
    for scope, call, duration in occurrences:
        if not (
            (len(scope.loop_scopes) - len(origin.loop_scopes)) == 2
            and isinstance(call.target, Binary)
            and getattr(call.type, "shape", ()) == ()
        ):
            scope_periods[scope] += duration

    cursor = 0
    total_cursor = 0
    records = []
    for scope, call, duration in occurrences:
        if not duration:
            continue
        trips = scope.repeats_of(call, context.topology_level, stop=origin).loop_trips
        scheduled = duration * trips
        serialize_boundary = (
            (len(scope.loop_scopes) - len(origin.loop_scopes)) >= 4
            and getattr(call.type, "shape", ()) != ()
        ) or (
            (len(scope.loop_scopes) - len(origin.loop_scopes)) == 2
            and isinstance(call.target, Binary)
            and getattr(call.type, "shape", ()) == ()
        )
        start = cursor
        if serialize_boundary:
            trips = 1
            stride = 0
            end = start + scheduled
            cursor += scheduled
        else:
            stride = scope_periods[scope] if trips > 1 else 0
            end = start + duration
            cursor += (
                duration if (len(scope.loop_scopes) - len(origin.loop_scopes)) < 4 else scheduled
            )
        records.append((call, start, end, trips, stride, scheduled))
        total_cursor += scheduled
    for call, start, end, trips, stride, scheduled in records:
        if end + (trips - 1) * stride > total_cursor:
            end, trips, stride = start + scheduled, 1, 0
        attach(
            call,
            PerformanceMetadata(
                TimelineMetadata(
                    start_ns=start,
                    end_ns=end,
                    trips=trips,
                    stride_ns=stride,
                )
            ),
        )
    return total_cursor


def analyze_performance(function: Function, context: AnalyzeContext) -> None:
    """Attach flat occurrence intervals and one function envelope.

    Rates are those of the units the function's meshes run, and the envelope
    repeats once per wave of those positions. Both sides are whole-grid times:
    the local timeline is per wave, and the roofline is taken over the whole
    program's traffic.
    """
    if context.topology_level is None:
        raise AnalysisError("performance requires a resolved topology level")
    options = (
        context.options
        if isinstance(context.options, PerformanceOptions)
        else PerformanceOptions()
    )
    topologies = context.target.get_facts(TopologyFacts)
    level = topologies.parallel()
    if level is None or level.max_physical_units is None:
        raise UnsupportedCapabilityError(
            f"{type(context.target).__name__}: no default parallel topology level"
        )
    positions = context.scope.active_positions(context.topology_level)
    physical = topologies.level(context.topology_level).max_physical_units
    capacity = physical * options.resident_units_per_physical
    active = min(positions, capacity)
    performance_context = PerformanceContext(
        **vars(context),
        facts=context.target.get_facts(ThroughputFacts),
        active=active,
        parallel=level,
        resident=options.resident_units_per_physical,
        accesses=options.accesses_in_flight_per_thread,
    )
    PerformanceVisitor().visit(function.body, performance_context)
    total_cursor = schedule(performance_context.occurrences, context, origin=context.scope.root)
    waves = _waves(context.scope, level, options.resident_units_per_physical)
    summary_end = total_cursor * waves
    roofline = get_metadata(function, RooflineMetadata)
    if function is context.entry and roofline is not None:
        summary_end = max(summary_end, roofline.ideal_ns)
    attach(
        function,
        PerformanceSummaryMetadata(
            timeline=TimelineMetadata(start_ns=0, end_ns=summary_end),
            wave=(positions, physical),
            unpriced_services=tuple(sorted(performance_context.unpriced)),
        ),
    )


__all__ = ["PerformanceOptions", "SELECTOR", "analyze_performance"]
