"""Projection of permitted execution reports into a bounded nominal forecast."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import combinations
from math import dist, hypot, isfinite
from types import MappingProxyType
from typing import TYPE_CHECKING

from shapely.geometry import Point as GeometryPoint

from autonomy_at_scale.planning import (
    Completion,
    Constraint,
    Forecast,
    JointPlan,
    Motion,
    Obligation,
    Observations,
    Origin,
    Request,
    Robot,
    Status,
    Task,
    evaluate,
    following,
    route_tasks,
)
from autonomy_at_scale.planning_conflicts import ConflictIndex
from autonomy_at_scale.production_economics import ErlangService, ServiceObservation

if TYPE_CHECKING:
    from autonomy_at_scale.facility import Facility
    from autonomy_at_scale.planning import CrossingDelays, ResourceRules
    from autonomy_at_scale.production_economics import Economics
    from autonomy_at_scale.robot_execution import PlannerPort
    from autonomy_at_scale.route_catalogue import RouteCatalogue

type Point = tuple[float, float]


@dataclass(frozen=True, slots=True)
class RobotReport:
    robot: int
    position: Point | None
    velocity: Point | None
    edge: str | None
    along: float | None
    at_vertex: str | None
    assignment: int | None
    loaded: bool
    waiting: bool
    target: Point | None = None
    continuation: tuple[str, ...] = ()
    occupied_edges: tuple[str, ...] = ()
    tentative: tuple[str, ...] = ()
    transport_stage: str | None = None
    buffer_id: str | None = None
    lifecycle: str = "external"


@dataclass(frozen=True, slots=True)
class JobReport:
    job: int
    deadline: float
    holding: float
    weight: float
    stage: str
    request: int | None
    pickup: str | None
    dropoff: str | None
    nominal: float
    downstream: float
    pickup_mean: float
    dropoff_mean: float
    service_shape: int | None = None
    service_rate: float | None = None
    service_started: float | None = None


@dataclass(frozen=True, slots=True)
class Span:
    robot: int
    edges: tuple[str, ...]
    entry: str
    clearance: str
    active: bool = False


@dataclass(frozen=True, slots=True)
class Position:
    robot: int
    edge: str
    along: float
    speed: float
    stop_after: float


@dataclass(frozen=True, slots=True)
class Input:
    now: float
    observed: Observations
    plan: JointPlan
    jobs: tuple[Completion, ...]
    fixed: tuple[Task, ...]
    spans: tuple[Span, ...]
    positions: tuple[Position, ...]
    delays: Mapping[str, float]
    unavailable: tuple[str, ...]
    estimates: tuple[str, ...]
    buffer_members: tuple[tuple[str, int], ...] = ()
    # Optional detached nominal clearance predictions, never live release times.
    following_release: tuple[tuple[int, float], ...] = ()


def _report(cls, payload):
    if not isinstance(payload, Mapping):
        raise ValueError("planning publication must be a plain-data mapping")
    return cls(**payload)


def project(
    port: PlannerPort,
    facility: Facility,
    catalogue: RouteCatalogue,
    *,
    robot_streams: tuple[tuple[str, str], ...] = (),
    production_streams: tuple[tuple[str, str], ...] = (),
    history: CrossingDelays | None = None,
    phase: str = "",
    horizon: float = 120,
) -> Input:
    """Use only locally permitted data and messages delivered to this port."""
    now, own = port.planning_observations()
    robots = {own.robot: (own, now)} if own is not None else {}
    jobs: dict[int, tuple[JobReport, float]] = {}
    missing = []
    if robot_streams or production_streams:
        delivered = port.capture()

        def collect(streams, cls, key, rows):
            for source, stream in streams:
                message = delivered.latest(source, stream).message
                if message is None:
                    missing.append(f"{source}/{stream}")
                    continue
                try:
                    payload = message.payload
                    values = payload if isinstance(payload, tuple) else (payload,)
                    for value in values:
                        row = _report(cls, value)
                        identifier = getattr(row, key)
                        prior = rows.get(identifier)
                        if prior is None or message.generated > prior[1]:
                            rows[identifier] = row, message.generated
                except (TypeError, ValueError):
                    missing.append(f"{source}/{stream}:invalid")

        collect(robot_streams, RobotReport, "robot", robots)
        collect(production_streams, JobReport, "job", jobs)
    for robot, edges in port.issued_routes():
        if robot in robots:
            report, observed = robots[robot]
            robots[robot] = replace(report, tentative=edges), observed
    delays = {}
    if history is not None:
        for crossing in facility.crossings:
            delays[f"pedestrian:{crossing.identifier}"] = history.estimate(
                crossing.identifier, phase
            )
    projected = compose(
        catalogue,
        facility,
        now,
        tuple(robots.values()),
        tuple(jobs.values()),
        delays=delays,
        horizon=horizon,
    )
    return replace(projected, unavailable=(*missing, *projected.unavailable))


def _origin(
    row: RobotReport,
    facility: Facility,
    catalogue: RouteCatalogue,
) -> tuple[Origin, float, tuple[str, ...]]:
    speed = facility.physical.robot_speed
    if row.position is None or row.velocity is None:
        raise ValueError("external pose unavailable")
    if row.edge is None:
        if (
            row.at_vertex is None
            or dist(row.position, facility.robot.vertices[row.at_vertex].position) > 1e-9
        ):
            raise ValueError("routing anchor unavailable")
        return Origin(row.at_vertex), 0.0, ()
    edge = catalogue.edge_by_name[row.edge]
    if row.along is None or not -1e-9 <= row.along <= edge.length + 1e-9:
        raise ValueError("invalid longitudinal coordinate")
    along = min(edge.length, max(0.0, row.along))
    a = facility.robot.vertices[edge.source].position
    b = facility.robot.vertices[edge.destination].position
    expected = tuple(x + (y - x) * along / edge.length for x, y in zip(a, b, strict=True))
    if dist(row.position, expected) > 1e-9:
        raise ValueError("pose does not lie on reported edge")
    signed_speed = sum(
        v * (y - x) / edge.length for v, x, y in zip(row.velocity, a, b, strict=True)
    )
    if signed_speed < -1e-9 or abs(hypot(*row.velocity) - signed_speed) > 1e-9:
        raise ValueError("velocity does not follow reported directed edge")
    if row.target is None:
        if along >= edge.length - 1e-9:
            return Origin(edge.destination), signed_speed, ()
        remaining = edge.length - along
        return Origin(edge.destination, remaining, remaining / speed), signed_speed, (row.edge,)
    remaining = dist(row.position, row.target)
    directed = tuple(
        x + (y - x) * (along + remaining) / edge.length for x, y in zip(a, b, strict=True)
    )
    if dist(directed, row.target) > 1e-9 or along + remaining > edge.length + 1e-9:
        raise ValueError("commitment target lies outside the directed edge")
    vertex = edge.destination
    travelled = along + remaining
    if row.continuation and travelled < edge.length - 1e-9:
        raise ValueError("protected continuation starts before a vertex")
    # Interior terminal points are not new routing vertices.
    remaining += max(0.0, edge.length - travelled)
    for name in row.continuation:
        following_edge = catalogue.edge_by_name[name]
        if following_edge.source != vertex:
            raise ValueError("disconnected protected clearance")
        remaining += following_edge.length
        vertex = following_edge.destination
    return Origin(vertex, remaining, remaining / speed), signed_speed, (row.edge, *row.continuation)


def compose(
    catalogue: RouteCatalogue,
    facility: Facility,
    now: float,
    robots: tuple[tuple[RobotReport, float], ...],
    jobs: tuple[tuple[JobReport, float], ...],
    *,
    delays: Mapping[str, float],
    horizon: float = 120,
    two_leg: bool = False,
) -> Input:
    """Assemble snapshots; delayed positions are held as estimates, never advanced as truth."""
    if not isfinite(horizon) or horizon <= 0:
        raise ValueError("positive finite detailed horizon required")
    by_request = {job.request: job for job, _ in jobs if job.request is not None}
    observed_robots, requests, motions, completions, fixed, spans, positions = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    missing, estimates = [], []
    buffer_members: dict[str, int] = {}
    capacities = {buffer.identifier: buffer.capacity for buffer in facility.buffers}
    for row, time in robots:
        try:
            if row.lifecycle in ("parked", "entering", "exiting"):
                if row.buffer_id is None or row.buffer_id not in capacities:
                    raise ValueError("unresolved buffer occupancy")
                buffer_members[row.buffer_id] = buffer_members.get(row.buffer_id, 0) + 1
                if row.lifecycle in ("parked", "exiting"):
                    if two_leg and row.lifecycle == "parked":
                        portal = next(
                            b.exit for b in facility.buffers if b.identifier == row.buffer_id
                        )
                        observed_robots.append(
                            Robot(row.robot, Origin(portal), row.assignment is None, row.assignment)
                        )
                    continue
            if time > now:
                raise ValueError("future robot report")
            origin, velocity, prefix = _origin(row, facility, catalogue)
            if row.occupied_edges and (row.target is None or not prefix):
                raise ValueError("protected clearance unavailable")
            if any(edge not in catalogue.edge_by_name for edge in row.occupied_edges):
                raise ValueError("unknown occupied sweep edge")
            if row.occupied_edges and row.occupied_edges[-len(prefix) :] != prefix:
                raise ValueError("reported clearance disagrees with occupied continuation")
            if time < now:
                estimates.append(f"robot {row.robot}:held report at {time}")
            job = by_request.get(row.assignment) if row.assignment is not None else None
            before = (
                job is not None
                and job.stage == "assigned"
                and not row.loaded
                and row.transport_stage not in ("pickup", "dropoff")
            )
            observed_robots.append(
                Robot(
                    row.robot,
                    origin,
                    row.assignment is None and not row.loaded,
                    row.assignment,
                    before,
                )
            )
            if (
                row.edge is not None
                and row.along is not None
                and catalogue.edge_by_name[row.edge].infrastructure
                in ("ordinary", "primary", "bypass")
            ):
                edge = catalogue.edge_by_name[row.edge]
                speed = 0.0 if row.waiting else velocity
                stop = horizon if speed == 0 else min(horizon, (edge.length - row.along) / speed)
                if row.target is not None and speed > 0 and row.position is not None:
                    stop = min(stop, dist(row.position, row.target) / speed)
                positions.append(Position(row.robot, row.edge, row.along, speed, max(0.0, stop)))
            destination = origin.vertex
            if job is not None and job.stage in ("assigned", "loaded"):
                destination = job.dropoff if row.loaded else job.pickup
            elif row.tentative:
                destination = catalogue.edge_by_name[row.tentative[-1]].destination
            options = (
                catalogue.candidates(origin.vertex, destination) if destination is not None else ()
            )
            if not options:
                raise ValueError("unreachable known destination")
            route = options[0]
            if (
                row.tentative
                and catalogue.edge_by_name[row.tentative[-1]].destination == destination
            ):
                suffix = next(
                    (
                        row.tentative[i:]
                        for i, edge in enumerate(row.tentative)
                        if catalogue.edge_by_name[edge].source == origin.vertex
                    ),
                    (),
                )
                if suffix:
                    known = next(
                        (candidate for candidate in options if candidate.edges == suffix), None
                    )
                    if known is None:
                        raise ValueError("issued continuation is outside the catalogue")
                    route = known
            if row.waiting and row.occupied_edges:
                raise ValueError("stopped protected movement has no observed resumption")
            handling = 0.0
            if job is not None and job.stage in ("assigned", "loaded"):
                handling = job.dropoff_mean if row.loaded else job.pickup_mean
            loaded_route = None
            if two_leg and job is not None and job.stage == "assigned" and not row.loaded:
                loaded_route = (
                    catalogue.route(route.nodes[-1], job.dropoff)
                    if job.dropoff is not None
                    else None
                )
                if loaded_route is None:
                    raise ValueError("unreachable loaded continuation")
            motions.append(
                Motion(
                    row.robot,
                    origin,
                    route,
                    facility.physical.robot_speed,
                    now,
                    handling,
                    loaded_route,
                    job.dropoff_mean if loaded_route is not None and job else 0,
                )
            )
            if row.occupied_edges or prefix:
                spans.append(
                    Span(
                        row.robot,
                        row.occupied_edges or prefix,
                        f"{row.robot}:prefix",
                        f"{row.robot}:prefix",
                        True,
                    )
                )
        except (KeyError, TypeError, ValueError) as error:
            missing.append(f"robot {row.robot}: {error}")
    physical_reports = {report.robot: report for report, _ in robots}
    motion_by_assignment = {r.assigned: r for r in observed_robots if r.assigned is not None}
    for row, time in jobs:
        if time > now:
            missing.append(f"job {row.job}: future report")
            continue
        parent = Obligation(row.job, row.deadline, row.holding, row.weight, time)
        nominal = row.nominal
        if (
            row.service_shape is not None
            and row.service_rate is not None
            and row.service_started is not None
        ):
            service = ServiceObservation(
                ErlangService(row.service_shape, row.service_rate), row.service_started, time
            )
            nominal = service.remaining(now, confirmed_active=time == now) + row.downstream
        if row.request is not None and row.pickup is not None and row.dropoff is not None:
            requests.append(
                Request(
                    row.request,
                    parent,
                    row.pickup,
                    row.dropoff,
                    nominal,
                    row.downstream,
                    row.stage == "unassigned",
                )
            )
        assigned = motion_by_assignment.get(row.request) if row.request is not None else None
        if (
            assigned
            and physical_reports[assigned.identifier].loaded
            and any(m.robot == assigned.identifier for m in motions)
        ):
            key = f"{assigned.identifier}:terminal"
            tail = row.downstream
        else:
            key = f"job:{row.job}"
            fixed.append(Task(key, 0, now))
            tail = nominal
            if (
                row.stage == "assigned"
                and assigned
                and row.pickup is not None
                and any(m.robot == assigned.identifier for m in motions)
            ):
                # Link deadheading to pickup; subsequent nominal transport excludes empty travel.
                key = f"{assigned.identifier}:terminal"
                if two_leg:
                    tail = row.downstream
                elif row.dropoff is not None:
                    tail = (
                        catalogue.distance(row.pickup, row.dropoff) / facility.physical.robot_speed
                        + row.dropoff_mean
                        + row.downstream
                    )
        completions.append(Completion(parent, ((key, tail),)))
    return Input(
        now,
        Observations(now, tuple(observed_robots), tuple(requests)),
        JointPlan(tuple(motions)),
        tuple(completions),
        tuple(fixed),
        tuple(spans),
        tuple(positions),
        MappingProxyType(dict(delays)),
        tuple(missing),
        tuple(estimates),
        tuple(sorted(buffer_members.items())),
    )


def predictions(
    positions: tuple[Position, ...],
    separation: float,
    horizon: float,
) -> tuple[tuple[int, float, float, bool], ...]:
    """Return robot, longitudinal coordinate, stop epoch and blocked indicator."""
    by_edge: dict[str, list[Position]] = {}
    for position in positions:
        by_edge.setdefault(position.edge, []).append(position)
    results = []
    for group in by_edge.values():
        leader = None
        for row in sorted(group, key=lambda p: (-p.along, p.robot)):
            end = min(row.stop_after, horizon)
            blocked = False
            if leader is not None:
                x, speed, duration = leader
                common = min(duration, end)
                _, first = following(row.along, x, row.speed, speed, separation, common)
                if first < common:
                    end = first
                    blocked = True
                elif end > common:
                    advanced = row.along + row.speed * common
                    leader_stop = x + speed * common
                    _, second = following(
                        advanced, leader_stop, row.speed, 0, separation, end - common
                    )
                    if second < end - common:
                        end = common + second
                        blocked = True
            results.append((row.robot, row.along + row.speed * end, end, blocked))
            leader = row.along, row.speed, end
    return tuple(sorted(results))


def _route_spans(
    motion: Motion,
    continuations: Mapping[str, tuple[str, ...]],
    narrow: frozenset[str],
    exits: frozenset[str],
    *,
    phase: str = "",
) -> tuple[Span, ...]:
    spans = []
    edges = motion.route.edges
    i = 0
    while i < len(edges):
        edge = edges[i]
        expected = continuations.get(edge, ())
        if expected and edges[i : i + len(expected)] != expected:
            raise ValueError("route breaks accepted crossing continuation")
        if edge in narrow:
            if i + 1 == len(edges) or edges[i + 1] not in exits:
                raise ValueError("narrow route without immediate exit")
            expected = edges[i : i + 2]
        expected = expected or (edge,)
        spans.append(
            Span(
                motion.robot,
                expected,
                f"{motion.robot}:{phase}{edge}",
                f"{motion.robot}:{phase}{expected[-1]}",
            )
        )
        i += len(expected)
    return tuple(spans)


class ForecastPreparation:
    """Bounded current-batch cache of immutable span comparisons."""

    def __init__(self, inputs: Input, facility: Facility, rules: ResourceRules) -> None:
        self._inputs = inputs
        self._facility = facility
        self._rules = rules
        self._docks = frozenset(dock.vertex for dock in facility.docks if dock.capacity == 1)
        dock_conflicts = frozenset((f"dock:{name}", f"dock:{name}") for name in self._docks)
        self._index = ConflictIndex(
            replace(rules, incompatible=rules.incompatible | dock_conflicts)
        )
        self._continuations = {
            edge: traversal.edges[i:]
            for crossing in facility.crossings
            for traversal in crossing.traversals
            for i, edge in enumerate(traversal.edges[:-1])
        }
        self._narrow = frozenset(facility.passage.edges)
        self._exits = frozenset(
            edge.identifier
            for edge in facility.robot.edges
            if edge.source in facility.passage.entrances
            and edge.identifier not in self._narrow
            and facility.passage.region.distance(
                GeometryPoint(facility.robot.vertices[edge.destination].position)
            )
            > facility.physical.robot_radius
        )
        self._prefixes = {
            m.robot: tuple(span for span in inputs.spans if span.robot == m.robot)
            for m in inputs.plan.motions
        }
        self._base = {m.robot: self._spans(m) for m in inputs.plan.motions}
        self._paths = {m.robot: m.route.edges for m in inputs.plan.motions}
        self._pairs = {
            (a, b): self._compare(self._base[a], self._base[b])
            for a, b in combinations(self._base, 2)
        }

    def _spans(self, motion: Motion) -> tuple[Span, ...]:
        route = _route_spans(motion, self._continuations, self._narrow, self._exits)
        dock = motion.route.nodes[-1]
        loaded = motion.loaded_route
        if loaded is not None:
            suffix = _route_spans(
                replace(motion, route=loaded),
                self._continuations,
                self._narrow,
                self._exits,
                phase="loaded:",
            )
            pickup = f"{motion.robot}:pickup"
            clearance = suffix[0].clearance if suffix else pickup
            route = self._dock_span(motion, route, dock, pickup, clearance)
            suffix = self._dock_span(
                motion,
                suffix,
                loaded.nodes[-1],
                f"{motion.robot}:terminal",
                f"{motion.robot}:terminal",
            )
            return (*self._prefixes[motion.robot], *route, *suffix)
        if motion.handling > 0:
            terminal = f"{motion.robot}:terminal"
            route = self._dock_span(motion, route, dock, terminal, terminal)
        return (*self._prefixes[motion.robot], *route)

    def _dock_span(
        self, motion: Motion, route: tuple[Span, ...], dock: str, entry: str, clearance: str
    ) -> tuple[Span, ...]:
        if dock not in self._docks:
            return route
        if route:
            last = route[-1]
            return (
                *route[:-1],
                replace(last, edges=(*last.edges, f"dock:{dock}"), clearance=clearance),
            )
        return (Span(motion.robot, (f"dock:{dock}",), entry, clearance),)

    def _compare(
        self,
        left: tuple[Span, ...],
        right: tuple[Span, ...],
    ) -> tuple[tuple[Span, Span], ...]:
        positions: dict[str, set[int]] = {}
        for i, span in enumerate(right):
            for edge in span.edges:
                positions.setdefault(edge, set()).add(i)
        pairs = []
        for span in left:
            opposing = set()
            for edge in span.edges:
                for other in self._index.adjacency.get(edge, ()):
                    opposing.update(positions.get(other, ()))
            pairs.extend((span, right[i]) for i in sorted(opposing))
        return tuple(pairs)

    def conflicts(self, plan: JointPlan) -> tuple[tuple[Span, ...], tuple[tuple[Span, Span], ...]]:
        groups = {
            m.robot: self._base[m.robot]
            if m.route.edges == self._paths[m.robot]
            else self._spans(m)
            for m in plan.motions
        }
        pairs = []
        for a, b in combinations(groups, 2):
            if (a, b) in self._pairs and groups[a] is self._base[a] and groups[b] is self._base[b]:
                pairs.extend(self._pairs[a, b])
            else:
                pairs.extend(self._compare(groups[a], groups[b]))
        return tuple(span for group in groups.values() for span in group), tuple(pairs)


def forecast(
    inputs: Input,
    plan: JointPlan,
    economics: Economics,
    facility: Facility,
    rules: ResourceRules,
    *,
    horizon: float = 120,
    access_order: tuple[tuple[int, int], ...] = (),
    prepared: ForecastPreparation | None = None,
    span_order: tuple[tuple[str, str], ...] = (),
    continue_blockage: bool = False,
) -> Forecast:
    if inputs.unavailable:
        return Forecast(Status.UNAVAILABLE, detail="; ".join(inputs.unavailable))
    capacities = {buffer.identifier: buffer.capacity for buffer in facility.buffers}
    if any(count > capacities.get(name, 0) for name, count in inputs.buffer_members):
        return Forecast(Status.INVALID, detail="observed buffer occupancy exceeds capacity")
    immutable = {
        m.robot: (m.origin, m.route.nodes[-1], m.loaded_route) for m in inputs.plan.motions
    }
    if immutable != {m.robot: (m.origin, m.route.nodes[-1], m.loaded_route) for m in plan.motions}:
        return Forecast(Status.INVALID, detail="changed protected prefix or destination")
    if any(a == b or (b, a) in access_order for a, b in access_order):
        return Forecast(Status.INVALID, detail="contradictory proposed access order")
    try:
        projected = predictions(inputs.positions, facility.physical.robot_separation, horizon)
        if prepared is not None and (
            prepared._inputs is not inputs
            or prepared._facility is not facility
            or prepared._rules != rules
        ):
            raise ValueError("forecast preparation belongs to another observation snapshot")
        prepared = prepared or ForecastPreparation(inputs, facility, rules)
        spans, pairs = prepared.conflicts(plan)
        tasks, constraints = route_tasks(plan, inputs.now, horizon, delays=inputs.delays)
    except (KeyError, ValueError) as error:
        return Forecast(Status.INVALID, detail=str(error))
    stopped = {robot: stop for robot, _, stop, blocked in projected if blocked}
    durations = {task.key: task.duration for task in tasks}
    constraints = tuple(constraints)
    orders = frozenset(access_order)
    specific = frozenset(span_order)
    permitted = {
        order
        for left, right in pairs
        for order in ((left.clearance, right.entry), (right.clearance, left.entry))
    }
    if specific - permitted:
        return Forecast(Status.INVALID, detail="order is not an applicable span conflict")
    additional = []
    for left, right in pairs:
        if not right.active and (
            left.active
            or (left.robot, right.robot) in orders
            or (left.clearance, right.entry) in specific
        ):
            additional.append(Constraint(left.clearance, right.entry, durations[left.clearance]))
        if not left.active and (
            right.active
            or (right.robot, left.robot) in orders
            or (right.clearance, left.entry) in specific
        ):
            additional.append(Constraint(right.clearance, left.entry, durations[right.clearance]))
    result = evaluate(
        inputs.now, economics, (*tasks, *inputs.fixed), (*constraints, *additional), inputs.jobs
    )
    if result.status is not Status.OK:
        return replace(result, positions=projected)
    if stopped and not continue_blockage:
        return Forecast(
            Status.BLOCKED, detail="longitudinal no-resumption bound", positions=projected
        )
    continuation = set()
    restarts = set()
    if stopped:
        positions = {position.robot: position for position in inputs.positions}
        shifts = {}
        estimated_releases = dict(inputs.following_release)
        for robot, stop in stopped.items():
            follower = positions[robot]
            leaders = [
                item
                for item in inputs.positions
                if item.edge == follower.edge and item.along > follower.along
            ]
            leader = min(leaders, key=lambda item: item.along)
            lead_motion = next((m for m in plan.motions if m.robot == leader.robot), None)
            # A positive observed motion can supply finite clearance only when its
            # reported prefix reaches a downstream routing state and does not itself block.
            arrival = durations.get(f"{leader.robot}:prefix", horizon)
            estimate = estimated_releases.get(leader.robot, float("inf")) - inputs.now
            if leader.robot not in stopped and stop <= estimate < horizon:
                restart = estimate
                restarts.add(robot)
            elif (
                lead_motion is not None
                and leader.speed > 0
                and leader.robot not in stopped
                and leader.stop_after < horizon
                and arrival <= horizon
                and lead_motion.origin.prefix_distance <= leader.speed * leader.stop_after + 1e-9
            ):
                restart = max(stop, arrival)
                restarts.add(robot)
            else:
                restart = horizon
                continuation.add(robot)
            shifts[f"{robot}:prefix"] = max(0.0, restart - stop)
        tasks = tuple(
            replace(task, duration=task.duration + shifts.get(task.key, 0.0)) for task in tasks
        )
        constraints = tuple(
            replace(edge, lag=edge.lag + shifts.get(edge.before, 0.0))
            for edge in (*constraints, *additional)
        )
        additional = []
        result = evaluate(inputs.now, economics, (*tasks, *inputs.fixed), constraints, inputs.jobs)
        if result.status is not Status.OK:
            return replace(result, positions=projected)
    dates = {key: (start, end) for key, start, end in result.schedule}
    occupied = tuple(
        (span.robot, span.edges, dates[span.entry][0], dates[span.clearance][1]) for span in spans
    )
    affected = set()
    for left, right in pairs:
        start = max(dates[left.entry][0], dates[right.entry][0])
        end = min(dates[left.clearance][1], dates[right.clearance][1], inputs.now + horizon)
        if start < end:
            if not continue_blockage or left.active and right.active:
                return Forecast(
                    Status.BLOCKED,
                    result.schedule,
                    operations=result.operations,
                    detail="unordered protected overlap",
                    positions=projected,
                    occupied=occupied,
                )
            affected.update(span.entry for span in (left, right) if not span.active)
            continuation.update(span.robot for span in (left, right) if not span.active)
    if affected:
        tasks = tuple(
            replace(task, earliest=max(task.earliest, inputs.now + horizon))
            if task.key in affected
            else task
            for task in tasks
        )
        result = evaluate(
            inputs.now, economics, (*tasks, *inputs.fixed), (*constraints, *additional), inputs.jobs
        )
        if result.status is not Status.OK:
            return replace(result, positions=projected)
        dates = {key: (start, end) for key, start, end in result.schedule}
        occupied = tuple(
            (span.robot, span.edges, dates[span.entry][0], dates[span.clearance][1])
            for span in spans
        )
    return replace(
        result,
        positions=projected,
        occupied=occupied,
        continuation=tuple(sorted(continuation)),
        restarts=tuple(sorted(restarts)),
    )
