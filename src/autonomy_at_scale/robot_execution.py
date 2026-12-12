"""Common bounded graph execution and local safety on the authoritative DES."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from math import dist, hypot, isfinite, nextafter
from typing import TYPE_CHECKING

from shapely.geometry import LineString, Point

from autonomy_at_scale.collision import first_contact_time, minimum_separation
from autonomy_at_scale.des import (
    PEDESTRIAN,
    ROBOT,
    EventKind,
    Precedence,
    RobotLifecycle,
    SimulatorIntegrityError,
)
from autonomy_at_scale.pedestrian_exposure import _disk, segment_exposure
from autonomy_at_scale.trajectory import TrajectorySegment, position_at, successor_segment

if TYPE_CHECKING:
    from collections.abc import Iterable

    from autonomy_at_scale.des import DESEngine, EntityIdentity
    from autonomy_at_scale.event_calendar import Event
    from autonomy_at_scale.facility import Edge, EmbeddedGraph, Facility
    from autonomy_at_scale.information import RecipientObservations
    from autonomy_at_scale.trajectory import Position2D

# Numerical position comparison, never a behavioral time or distance allowance.
POSITION_TOLERANCE = 1e-9


@dataclass(frozen=True, slots=True)
class Control:
    radius: float
    margin: float
    sensing: float
    speed: float
    pedestrian_radius: float
    pedestrian_max: float
    clearance_margin: float
    persistent_wait: float

    def __post_init__(self) -> None:
        values = (
            self.radius,
            self.margin,
            self.sensing,
            self.speed,
            self.pedestrian_radius,
            self.pedestrian_max,
            self.clearance_margin,
            self.persistent_wait,
        )
        if (
            any(not isfinite(x) or x < 0 for x in values)
            or min(self.radius, self.sensing, self.speed, self.pedestrian_max, self.persistent_wait)
            <= 0
        ):
            raise ValueError("invalid robot safety configuration")
        if self.sensing <= max(2 * self.radius, self.radius + self.pedestrian_radius) + self.margin:
            raise ValueError("sensing disk must exceed protective separation")

    @classmethod
    def from_facility(
        cls,
        facility: Facility,
        *,
        margin: float,
        sensing: float,
        clearance_margin: float,
        persistent_wait: float,
    ) -> Control:
        p = facility.physical
        return cls(
            p.robot_radius,
            margin,
            sensing,
            p.robot_speed,
            p.pedestrian_exclusion_radius,
            p.pedestrian_max_speed,
            clearance_margin,
            persistent_wait,
        )


@dataclass(frozen=True, slots=True)
class Sensed:
    identity: EntityIdentity
    position: Position2D
    velocity: Position2D
    radius: float


@dataclass(frozen=True, slots=True)
class Movement:
    edge: str
    distance: float | None = None
    parking: bool = False


@dataclass(frozen=True, slots=True)
class Admission:
    status: str
    blockers: tuple[int, ...] = ()
    pedestrians: tuple[int, ...] = ()


@dataclass(slots=True)
class Commitment:
    token: int
    movement: Movement
    target: Position2D
    path: LineString
    requested_at: float
    started_at: float
    protected: bool
    resource: str | None
    stopped: bool = False
    continuation: tuple[str, ...] = ()
    stopped_at: float | None = None
    stop_reason: str | None = None
    protected_edges: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class _ControlEvent:
    kind: str
    robot: int = -1
    token: int = -1


@dataclass(frozen=True, slots=True)
class _Blocked:
    movement: Movement
    since: float
    outcome: Admission


@dataclass(frozen=True, slots=True)
class RobotStatus:
    robot: int
    position: Position2D | None
    velocity: Position2D | None
    edge: str | None
    longitudinal: float | None
    commitment: int | None
    waiting: bool
    resources: tuple[str, ...]
    outcome: Admission | None
    assignment: int | None
    parent_job: int | None
    loaded: bool
    blocked_since: float | None


@dataclass(frozen=True, slots=True)
class ExecutionNotice:
    time: float
    outcome: str
    edge: str | None
    reason: str | None


class PlannerPort:
    """Bound command capability. Capture returns only delivered information."""

    __slots__ = ("__fleet", "__recipient", "__robot", "__request_streams", "__issued_routes")

    def __init__(
        self,
        fleet: Fleet,
        recipient: str,
        robot: int | None,
        request_streams: tuple[tuple[str, str], ...],
    ) -> None:
        self.__fleet = fleet
        self.__recipient = recipient
        self.__robot = robot
        self.__request_streams = request_streams
        self.__issued_routes: dict[int, tuple[str, ...]] = {}

    def capture(self) -> RecipientObservations:
        information = self.__fleet.engine._information
        if information is None:
            raise ValueError("no observation channel attached")
        return information.capture(self.__recipient)

    def planning_observations(self):
        """Decision time and only local own execution. ERP uses delivery channels."""
        now = self.__fleet.engine.current_time
        if self.__robot is not None:
            return now, self.__fleet.planning_report(self.__robot)
        return now, None

    def own_state(self) -> RobotStatus:
        if self.__robot is None:
            raise PermissionError("coordinator physical state comes from delivered observations")
        status = self.__fleet.status(self.__robot)
        outcome = None if status.outcome is None else Admission(status.outcome.status)
        return replace(status, outcome=outcome)

    def local_pedestrians(self) -> tuple[Sensed, ...]:
        if self.__robot is None:
            raise PermissionError("coordinator pedestrian state comes from delivered observations")
        if self.own_state().position is None:
            return ()
        return tuple(s for s in self.__fleet.sense(self.__robot) if s.identity[0] == PEDESTRIAN)

    def own_notices(self) -> tuple[ExecutionNotice, ...]:
        if self.__robot is None:
            raise PermissionError("coordinator motion outcomes come from delivered observations")
        return tuple(self.__fleet._notices[self.__robot].values())

    def requests(self) -> tuple[int, ...]:
        if self.__robot is not None:
            current = self.own_state().assignment
            known = set() if current is None else {current}
            if self.__request_streams:
                view = self.capture()
                for source, stream in self.__request_streams:
                    message = view.latest(source, stream).message
                    if message is not None and type(message.payload) is int:
                        known.add(message.payload)
            return tuple(sorted(known))
        # ERP request identifiers are immediate for the coordinator.
        return tuple(sorted(self.__fleet._production()._requests))

    def _check_robot(self, robot: int) -> None:
        if self.__robot is not None and self.__robot != robot:
            raise PermissionError("movement authority belongs to the bound robot")

    def assign(self, request: int, robot: int, *, reassign: bool = False) -> None:
        self._check_robot(robot)
        if reassign and self.__robot is not None:
            raise PermissionError("transfer across robots requires transfer authority")
        if request not in self.requests():
            raise ValueError("request is unavailable in the authorized observation")
        if reassign:
            self.__fleet.reassign(request, robot)
        else:
            self.__fleet.assign(robot, request)

    def issued_routes(self) -> tuple[tuple[int, tuple[str, ...]], ...]:
        return tuple(self.__issued_routes.items())

    def tentative(self, robot: int, edges: tuple[str, ...]) -> None:
        self._check_robot(robot)
        self.__fleet.tentative(robot, edges)
        self.__issued_routes[robot] = edges

    def submit(self, robot: int, movement: Movement) -> Admission:
        self._check_robot(robot)
        return Admission(self.__fleet.submit(robot, movement).status)

    def cancel(self, robot: int) -> bool:
        self._check_robot(robot)
        return self.__fleet.cancel_pending(robot)


class Fleet:
    """Trusted execution interface. Read-only planner information remains separate."""

    def __init__(
        self,
        engine: DESEngine,
        graph: EmbeddedGraph,
        control: Control,
        *,
        crossing_edges: Iterable[str] = (),
        narrow_edges: Iterable[str] = (),
    ) -> None:
        if engine._started or engine._fleet is not None:
            raise ValueError("fleet attaches once before execution")
        if engine._facility is not None and graph is not engine._facility.robot:
            raise ValueError("fleet must use the engine's facility graph")
        self.engine, self.graph, self.control = engine, graph, control
        self.edges = {edge.identifier: edge for edge in graph.edges}
        facility = engine._facility
        if facility is not None:
            expected = Control.from_facility(
                facility,
                margin=control.margin,
                sensing=control.sensing,
                clearance_margin=control.clearance_margin,
                persistent_wait=control.persistent_wait,
            )
            if control != expected:
                raise ValueError("physical fleet parameters must match the accepted facility")
            self.crossings = frozenset(facility.exposed_edges)
            self.narrow = frozenset(facility.passage.edges)
            self.continuations = {
                edge: traversal.edges[i + 1 :]
                for crossing in facility.crossings
                for traversal in crossing.traversals
                for i, edge in enumerate(traversal.edges[:-1])
            }
        else:
            self.crossings, self.narrow = frozenset(crossing_edges), frozenset(narrow_edges)
            self.continuations: dict[str, tuple[str, ...]] = {}
        self._dock_egress: dict[str, dict[str, LineString]] = {}
        if facility is not None:
            for dock in facility.docks:
                self._dock_egress[dock.vertex] = {
                    edge.identifier: LineString(self._points(edge))
                    for edge in graph.edges
                    if edge.source == dock.vertex
                }
        separation = 2 * control.radius + control.margin
        self._dock_approaches = {
            edge.identifier: tuple(
                dock
                for dock, departures in self._dock_egress.items()
                if dock != edge.source
                and any(
                    path.distance(Point(self._points(edge)[1])) < separation
                    for path in departures.values()
                )
            )
            for edge in graph.edges
        }
        if (self.crossings | self.narrow) - self.edges.keys():
            raise ValueError("unknown protected edge")
        self.routes: dict[int, tuple[str, ...]] = {}
        self.edge_at: dict[int, str] = {}
        self.commitments: dict[int, Commitment] = {}
        self.blocked: dict[int, _Blocked] = {}
        self._blocked_by: dict[int, set[int]] = defaultdict(set)
        self.outcomes: dict[int, Admission] = {}
        self._owners: dict[str, int] = {}
        self._queue: dict[int, tuple[float, Movement]] = {}
        self._notices: dict[int, dict[str, ExecutionNotice]] = defaultdict(dict)
        self._batch = False
        self._last_attempt: dict[int, float] = {}
        self._pending: dict[int, tuple[float, int]] = {}
        self.parking_distance = 0.0
        self._parking_generation: dict[int, int] = {}
        self._next = 0
        self._discard_budget = 0
        self._cycle: frozenset[int] = frozenset()
        self._cycle_token = 0
        self._internal = False
        self.admitted = self.denied = self.suppressed = self.wakeups = self.clearances = 0
        self.stops = self.resumptions = self.deadlocks = 0
        self.reevaluations = 0
        self.starved_at_horizon = self.suspected_retry_loops = 0
        self._retry_noted: set[int] = set()
        self.pedestrian_stops = self.crossing_stops = 0
        self.pedestrian_wait_seconds = 0.0
        self.blocked_seconds: dict[int, float] = defaultdict(float)
        for identity, entity in engine._entities.items():
            if entity.current_trajectory is not None:
                self._validate_install(identity, entity.current_trajectory, entity.lifecycle)
        engine._fleet = self

    def planner_port(
        self,
        recipient: str,
        *,
        robot: int | None = None,
        request_streams: tuple[tuple[str, str], ...] = (),
    ) -> PlannerPort:
        """Trusted composition binds recipient and command permissions outside planners."""
        if robot is not None and robot not in self.routes:
            raise ValueError("robot is not enlisted")
        return PlannerPort(self, recipient, robot, request_streams)

    def enlist(self, robot: int) -> None:
        if robot in self.routes:
            raise ValueError("robot already enlisted")
        segment = self.engine.inspect_entity(ROBOT, robot).current_trajectory
        if segment is not None and segment.velocity != (0.0, 0.0):
            raise ValueError("enlist at a stationary state")
        self.routes[robot] = ()
        self._predict(robot)

    def assign(self, robot: int, request: int) -> None:
        self._production().assign(request, robot)

    def reassign(self, request: int, to_robot: int) -> None:
        self._production().reassign(request, to_robot)

    def release_assignment(self, request: int) -> None:
        self._production().cancel_assignment(request)

    def _production(self):
        if self.engine._production is None:
            raise ValueError("no production subsystem attached")
        return self.engine._production

    def tentative(self, robot: int, edges: tuple[str, ...]) -> None:
        if robot not in self.routes:
            raise ValueError("robot is not enlisted")
        selected = [self.edges[name] for name in edges]
        if any(a.destination != b.source for a, b in zip(selected, selected[1:], strict=False)):
            raise ValueError("tentative route must be directed and contiguous")
        self.routes[robot] = tuple(edges)

    def _emit(
        self,
        outcome: str,
        robot: int | None = None,
        commit: Commitment | None = None,
        *,
        edge: str | None = None,
        reason: str | None = None,
    ) -> None:
        if robot is not None:
            self._notices[robot][outcome] = ExecutionNotice(
                self.engine.current_time, outcome, commit.movement.edge if commit else edge, reason
            )
        recorder = self.engine._recorder
        if recorder is not None:
            recorder.record_execution(
                {
                    "time": self.engine.current_time,
                    "outcome": outcome,
                    "robot": robot,
                    "commitment": commit.token if commit else None,
                    "edge": commit.movement.edge if commit else edge,
                    "reason": reason,
                }
            )

    def _finalize(self) -> None:
        for robot, state in sorted(self.blocked.items()):
            waited = self.engine.current_time - state.since
            self.blocked_seconds[robot] += waited
            if waited >= self.control.persistent_wait:
                self.starved_at_horizon += 1
                self._emit("starvation_at_horizon", robot, edge=state.movement.edge)
            self._emit(
                "blocked_at_horizon", robot, edge=state.movement.edge, reason=state.outcome.status
            )
        for robot, state in sorted(self.commitments.items()):
            if state.stop_reason == "pedestrian" and state.stopped_at is not None:
                self.pedestrian_wait_seconds += self.engine.current_time - state.stopped_at
            self._emit("active_at_horizon", robot, state)

    def _schedule(self, time: float, event: _ControlEvent, phase: int) -> None:
        if time <= self.engine.horizon:
            if time == self.engine.current_time and self.engine._precedence is not None:
                phase = max(phase, self.engine._precedence)
            self.engine._schedule(time, phase, EventKind.ROBOT_CONTROL, event)

    def _suppress(self, robot: int, movement: Movement) -> None:
        self.suppressed += 1
        if robot not in self._retry_noted:
            self._retry_noted.add(robot)
            self.suspected_retry_loops += 1
            self._emit("repeated_request", robot, edge=movement.edge)

    def submit(self, robot: int, movement: Movement) -> Admission:
        self.engine._require_active()
        if robot not in self.routes:
            raise ValueError("robot is not enlisted")
        if robot in self.commitments:
            return Admission("committed")
        if self.engine.inspect_entity(ROBOT, robot).lifecycle is not RobotLifecycle.EXTERNAL:
            return Admission("physical_lifecycle")
        if self.blocked.get(robot) is not None and self.blocked[robot].movement == movement:
            self._suppress(robot, movement)
            return self.blocked[robot].outcome
        if robot in self._queue and self._queue[robot][1] == movement:
            self._suppress(robot, movement)
            return Admission("queued")
        if self._last_attempt.get(robot) == self.engine.current_time:
            self._suppress(robot, movement)
            return Admission("retry_coalesced")
        try:
            self._geometry(robot, movement)
        except (KeyError, ValueError):
            return Admission("invalid_movement")
        if self._clearance_route(robot, movement) is None:
            return Admission("clearance_required")
        self._enqueue(robot, self.engine.current_time, movement)
        return Admission("queued")

    def _enqueue(self, robot: int, when: float, movement: Movement) -> None:
        self._queue[robot] = (when, movement)
        if not self._batch:
            self._batch = True
            self._schedule(
                self.engine.current_time, _ControlEvent("batch"), Precedence.PLANNING_DISPATCH
            )

    def sense(self, robot: int) -> tuple[Sensed, ...]:
        now = self.engine.current_time
        centre = self.engine.position_of(ROBOT, robot)
        result = []
        for identity, entity in sorted(self.engine._entities.items()):
            segment = entity.current_trajectory
            if identity != (ROBOT, robot) and segment is not None:
                point = position_at(segment, now)
                if dist(centre, point) <= self.control.sensing:
                    radius = (
                        self.control.radius
                        if identity[0] == ROBOT
                        else self.control.pedestrian_radius
                    )
                    result.append(Sensed(identity, point, segment.velocity, radius))
        return tuple(result)

    def status(self, robot: int) -> RobotStatus:
        entity = self.engine.inspect_entity(ROBOT, robot)
        model = self.engine._production
        request = model._assigned.get(robot) if model else None
        blocked = self.blocked.get(robot)
        segment = entity.current_trajectory
        point = None if segment is None else position_at(segment, self.engine.current_time)
        edge_name = self.edge_at.get(robot)
        along = None
        if edge_name is not None and point is not None:
            start, end = self._points(self.edges[edge_name])
            dx, dy = end[0] - start[0], end[1] - start[1]
            along = ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / hypot(dx, dy)
        active = self.commitments.get(robot)
        held = tuple(key for key, owner in self._owners.items() if owner == robot)
        if active and active.protected:
            held += (f"swept:{active.movement.edge}",)
        return RobotStatus(
            robot,
            point,
            segment.velocity if segment else None,
            edge_name,
            along,
            active.token if active else None,
            bool(active and active.stopped) or robot in self.blocked,
            held,
            self.outcomes.get(robot),
            request.identifier if request else None,
            request.job_id if request else None,
            bool(model and robot in model._loaded),
            blocked.since if blocked else None,
        )

    def planning_report(self, robot: int):
        """Trusted publication source. The port grants direct access only for self."""
        from autonomy_at_scale.planning_integration import RobotReport

        state = self.status(robot)
        active = self.commitments.get(robot)
        vertex = None
        if state.position is not None and state.edge is None:
            vertex = next(
                (name for name, v in self.graph.vertices.items() if v.position == state.position),
                None,
            )
        production = self.engine._production
        stage = (
            production.inspect(state.parent_job).stage
            if production is not None and state.parent_job is not None
            else None
        )
        return RobotReport(
            robot,
            state.position,
            state.velocity,
            state.edge,
            state.longitudinal,
            vertex,
            state.assignment,
            state.loaded,
            state.waiting,
            active.target if active else None,
            active.continuation if active else (),
            active.protected_edges if active else (),
            self.routes[robot],
            stage,
            self.engine.inspect_entity(ROBOT, robot).buffer_id,
            self.engine.inspect_entity(ROBOT, robot).lifecycle.value,
        )

    def _points(self, edge: Edge) -> tuple[Position2D, Position2D]:
        return self.graph.vertices[edge.source].position, self.graph.vertices[
            edge.destination
        ].position

    def _geometry(self, robot: int, movement: Movement) -> tuple[LineString, Position2D, bool]:
        edge = self.edges[movement.edge]
        if not isfinite(edge.length) or edge.length <= 0:
            raise ValueError("edge length must be finite and positive")
        point = self.engine.position_of(ROBOT, robot)
        start, end = self._points(edge)
        line = LineString((start, end))
        if line.distance(Point(point)) > POSITION_TOLERANCE:
            raise ValueError("robot is not on the proposed directed edge")
        if dist(point, start) > POSITION_TOLERANCE and self.edge_at.get(robot) not in (
            None,
            movement.edge,
        ):
            raise ValueError("change direction only at a graph vertex")
        available = dist(point, end)
        length = available if movement.distance is None else movement.distance
        if not isfinite(length) or not 0 < length <= available + POSITION_TOLERANCE:
            raise ValueError("movement must fit the remaining edge")
        protected = (
            movement.edge in self.narrow
            or movement.edge in self.crossings
            or movement.edge in self.continuations
            and length >= available - POSITION_TOLERANCE
            or (edge.infrastructure not in ("ordinary", "primary", "bypass"))
        )
        if protected and length < available - POSITION_TOLERANCE:
            raise ValueError("protected movement must reach its clearance endpoint")
        if length >= available - POSITION_TOLERANCE:
            target = end
        else:
            fraction = length / available
            target = (
                point[0] + (end[0] - point[0]) * fraction,
                point[1] + (end[1] - point[1]) * fraction,
            )
        return LineString((point, target)), target, protected

    def _judge(
        self, robot: int, movement: Movement, line: LineString, protected: bool
    ) -> Admission:
        now = self.engine.current_time
        control = self.control
        separation = 2 * control.radius + control.margin
        own = self.engine.inspect_entity(ROBOT, robot)
        if own.lifecycle is not RobotLifecycle.EXTERNAL:
            return Admission("physical_lifecycle")
        req = self.engine._production
        if req is not None:
            assigned = req._assigned.get(robot)
            if assigned is not None and req.inspect(assigned.job_id).stage in ("pickup", "dropoff"):
                return Admission("handling")
        # Protect the departure of a robot already at the service location,
        # including one whose incoming protected commitment has yet to clear.
        # The existing trajectory remains authoritative throughout the hold.
        end = movement.edge
        continuation = self._clearance_route(robot, movement) if protected else ()
        if continuation:
            end = continuation[-1]
        for dock in self._dock_approaches[end]:
            at_dock = self.graph.vertices[dock].position
            departure = self._dock_egress[dock]
            for other in self.routes:
                if other == robot:
                    continue
                segment = self.engine._entities[ROBOT, other].current_trajectory
                if segment is None:
                    continue
                commit = self.commitments.get(other)
                incoming = (
                    commit is not None
                    and self.edges[(commit.continuation or (self.edge_at[other],))[-1]].destination
                    == dock
                )
                if not incoming and dist(position_at(segment, now), at_dock) > POSITION_TOLERANCE:
                    continue
                selected = next((departure[e] for e in self.routes[other] if e in departure), None)
                paths = (selected,) if selected is not None else departure.values()
                if any(path.distance(Point(line.coords[-1])) < separation for path in paths):
                    return Admission("dock_egress", (other,))
        blockers = set()
        if movement.edge in self.narrow and "narrow" in self._owners:
            owner = self._owners["narrow"]
            if owner != robot:
                blockers.add(owner)
        for other, commitment in self.commitments.items():
            if (
                other != robot
                and (protected or commitment.protected)
                and line.distance(commitment.path) < separation
            ):
                blockers.add(other)
        if protected:
            for (kind, other), entity in self.engine._entities.items():
                segment = entity.current_trajectory
                if kind == ROBOT and other != robot and segment is not None:
                    a = position_at(segment, now)
                    b = position_at(segment, min(segment.t_end, now + line.length / control.speed))
                    footprint = Point(a) if a == b else LineString((a, b))
                    if line.distance(footprint) < separation:
                        blockers.add(other)
        if blockers:
            return Admission("resource", tuple(sorted(blockers)))
        return Admission("admitted")

    def _clearance_route(self, robot: int, movement: Movement) -> tuple[str, ...] | None:
        facility = self.engine._facility
        if movement.edge not in self.narrow or facility is None:
            return self.continuations.get(movement.edge, ())
        route = self.routes[robot]
        if movement.edge not in route:
            return None
        index = route.index(movement.edge) + 1
        if index == len(route) or route[index] in self.narrow:
            return None
        destination = self._points(self.edges[route[index]])[1]
        if facility.passage.region.distance(Point(destination)) <= self.control.radius:
            return None
        return (route[index],)

    def _attempt(self, robot: int, when: float, movement: Movement) -> None:
        self._last_attempt[robot] = self.engine.current_time
        line, target, protected = self._geometry(robot, movement)
        continuation = self._clearance_route(robot, movement) if protected else ()
        if continuation is None:
            self._unblock(robot)
            self.outcomes[robot] = Admission("clearance_required")
            self.denied += 1
            self._emit("denied", robot, edge=movement.edge, reason="clearance_required")
            return
        if continuation:
            line = LineString(
                [*line.coords, *(self._points(self.edges[e])[1] for e in continuation)]
            )
        outcome = self._judge(robot, movement, line, protected)
        self.outcomes[robot] = outcome
        if outcome.status != "admitted":
            self.denied += 1
            self._emit("denied", robot, edge=movement.edge, reason=outcome.status)
            self._block(robot, movement, when, outcome)
            self._predict(robot)
            return
        self._unblock(robot)
        self._retry_noted.discard(robot)
        self._next += 1
        resource = "narrow" if movement.edge in self.narrow else None
        commit = Commitment(
            self._next,
            movement,
            target,
            line,
            when,
            self.engine.current_time,
            protected,
            resource,
            continuation=continuation,
            protected_edges=(movement.edge, *continuation) if protected else (),
        )
        self.commitments[robot] = commit
        self.edge_at[robot] = movement.edge
        if resource is not None:
            self._owners[resource] = robot
        self.admitted += 1
        self._emit("admitted", robot, commit)
        self._go(robot, commit)

    def _block(self, robot: int, movement: Movement, when: float, outcome: Admission) -> None:
        old = self.blocked.get(robot)
        since = old.since if old is not None and old.movement == movement else when
        self._unblock(robot, accrue=old is not None and old.movement != movement)
        self.blocked[robot] = _Blocked(movement, since, outcome)
        for blocker in outcome.blockers:
            self._blocked_by[blocker].add(robot)
        self._update_cycle()

    def _unblock(self, robot: int, *, accrue: bool = True) -> None:
        old = self.blocked.pop(robot, None)
        if old is not None:
            for blocker in old.outcome.blockers:
                self._blocked_by[blocker].discard(robot)
                if not self._blocked_by[blocker]:
                    del self._blocked_by[blocker]
            if accrue:
                self.blocked_seconds[robot] += self.engine.current_time - old.since
                self._update_cycle()

    def _update_cycle(self) -> None:
        cyclic = set()
        for start in self.blocked:
            seen = set()
            pending = list(self.blocked[start].outcome.blockers)
            while pending:
                r = pending.pop()
                if r == start:
                    cyclic.add(start)
                    break
                if r in self.blocked and r not in seen:
                    seen.add(r)
                    pending.extend(self.blocked[r].outcome.blockers)
        result = frozenset(cyclic)
        if result == self._cycle:
            return
        if self._cycle:
            self._discard_budget += 1
        self._cycle = result
        self._cycle_token += 1
        if result:
            self._schedule(
                self.engine.current_time + self.control.persistent_wait,
                _ControlEvent("deadlock", token=self._cycle_token),
                Precedence.OPERATIONAL_RESOURCE,
            )

    @property
    def circular_wait(self) -> frozenset[int]:
        return self._cycle

    def _moving_segment(self, robot: int, commit: Commitment) -> TrajectorySegment:
        current = self.engine._trajectory((ROBOT, robot))
        now = self.engine.current_time
        point = position_at(current, now)
        delta = commit.target[0] - point[0], commit.target[1] - point[1]
        duration = hypot(*delta) / self.control.speed
        end = now + duration
        if duration <= 0 or end <= now:
            raise ValueError("movement duration cannot advance the clock")
        return successor_segment(current, now, (delta[0] / duration, delta[1] / duration), end)

    def _go(self, robot: int, commit: Commitment) -> None:
        now = self.engine.current_time
        motion = self._moving_segment(robot, commit)
        conflict = self._conflict(robot, motion)
        still_blocked = (
            commit.stop_reason == "pedestrian"
            and self._conflict(robot, motion, pedestrians_only=True) is not None
        )
        if still_blocked or conflict is not None and conflict[0] == now:
            if not commit.stopped and conflict is not None:
                self._stop(robot, commit, conflict[1])
            self._predict(robot)
            return
        if commit.stopped:
            self.resumptions += 1
            if commit.stop_reason == "pedestrian" and commit.stopped_at is not None:
                self.pedestrian_wait_seconds += now - commit.stopped_at
            self._emit("resumed", robot, commit, reason=commit.stop_reason)
            commit.stopped_at = None
            commit.stop_reason = None
        commit.stopped = False
        segment = TrajectorySegment(
            motion.t0,
            motion.x0,
            motion.velocity,
            min(motion.t_end, self.engine.horizon),
            motion.generation,
        )
        self._install(robot, segment)
        if motion.t_end <= self.engine.horizon:
            self._schedule(
                motion.t_end,
                _ControlEvent("finish", robot, motion.generation),
                Precedence.MOTION_COMPLETION,
            )
        self._predict(robot)

    def _install(self, robot: int, segment: TrajectorySegment) -> None:
        self._internal = True
        try:
            self.engine._install((ROBOT, robot), segment, schedule_completion=False)
            active = self.commitments.get(robot)
            if active is not None and active.movement.parking and segment.velocity != (0, 0):
                self._parking_generation[robot] = segment.generation
        finally:
            self._internal = False

    def _retire_parking_motion(self, robot: int, segment: TrajectorySegment, end: float) -> None:
        if self._parking_generation.get(robot) == segment.generation:
            self.parking_distance += hypot(*segment.velocity) * (end - segment.t0)
            del self._parking_generation[robot]

    def _stop(self, robot: int, state: Commitment, kind: int) -> None:
        state.stopped = True
        state.stopped_at = self.engine.current_time
        state.stop_reason = "pedestrian" if kind == PEDESTRIAN else "robot"
        self.stops += 1
        self.pedestrian_stops += int(kind == PEDESTRIAN)
        self.crossing_stops += int(self.edge_at[robot] in self.crossings)
        self._emit("stopped", robot, state, reason=state.stop_reason)

    def _conflict(
        self, robot: int, own: TrajectorySegment, *, pedestrians_only: bool = False
    ) -> tuple[float, int] | None:
        now = self.engine.current_time
        boundary = None
        for sensed in self.sense(robot):
            if pedestrians_only and sensed.identity[0] != PEDESTRIAN:
                continue
            # A forecast uses the observation and the robot's proposed motion horizon only.
            peer = TrajectorySegment(now, sensed.position, sensed.velocity, own.t_end, 0)
            radius = self.control.radius + sensed.radius + self.control.margin
            minimum = minimum_separation(own, peer)
            if minimum is None or minimum[0] >= radius**2:
                continue
            a, b = position_at(own, now), sensed.position
            relative = (a[0] - b[0]) * (own.velocity[0] - peer.velocity[0]) + (a[1] - b[1]) * (
                own.velocity[1] - peer.velocity[1]
            )
            if dist(a, b) <= radius + POSITION_TOLERANCE and relative >= 0:
                continue
            candidate = first_contact_time(own, peer, radius)
            if candidate is not None:
                hit = (
                    now if dist(a, b) <= radius + POSITION_TOLERANCE else candidate,
                    sensed.identity[0],
                )
                boundary = hit if boundary is None else min(boundary, hit)
        return boundary

    def _range_boundaries(self, robot: int, own: TrajectorySegment) -> list[float]:
        now = self.engine.current_time
        point = position_at(own, now)
        times = []
        for identity, entity in self.engine._entities.items():
            peer = entity.current_trajectory
            if identity == (ROBOT, robot) or peer is None:
                continue
            end = min(own.t_end, peer.t_end)
            other = position_at(peer, now)
            interval = _disk(
                point[0] - other[0],
                point[1] - other[1],
                own.velocity[0] - peer.velocity[0],
                own.velocity[1] - peer.velocity[1],
                self.control.sensing,
                end - now,
            )
            if interval is not None:
                lo, hi = interval
                times.extend(now + t for t in (lo, hi) if now < now + t < end)
        return times

    def _restart_wakes(self, robot: int, own: TrajectorySegment, state: Commitment) -> list[float]:
        now = self.engine.current_time
        x, y = position_at(own, now)
        times = []
        for peer in self.sense(robot):
            if peer.velocity == (0, 0):
                continue
            vx, vy = peer.velocity
            radius = self.control.radius + peer.radius + self.control.margin
            if state.stop_reason == "pedestrian" and peer.identity[0] == PEDESTRIAN:
                proposed = self._moving_segment(robot, state)
                duration = proposed.t_end - now
                endpoint = (
                    (proposed.velocity[0] - vx) * duration,
                    (proposed.velocity[1] - vy) * duration,
                )
                relative = TrajectorySegment(
                    now,
                    (peer.position[0] - x, peer.position[1] - y),
                    peer.velocity,
                    self.engine.horizon,
                    0,
                )
                if endpoint != (0, 0):
                    for start, end in segment_exposure(
                        relative, (0, 0), endpoint, radius + POSITION_TOLERANCE
                    ):
                        if start == now and end > now:
                            times.append(nextafter(end, float("inf")))
                    continue
            inside = _disk(
                peer.position[0] - x,
                peer.position[1] - y,
                vx,
                vy,
                radius + POSITION_TOLERANCE,
                self.engine.horizon - now,
            )
            if inside is not None and inside[0] == 0 and inside[1] > 0:
                times.append(nextafter(now + inside[1], float("inf")))
        return times

    def _predict(self, robot: int, *, changed: bool = False) -> None:
        entity = self.engine._entities.get((ROBOT, robot))
        if entity is None or entity.current_trajectory is None:
            return
        now = self.engine.current_time
        own = entity.current_trajectory
        times = self._range_boundaries(robot, own) if robot not in self.blocked else []
        state = self.commitments.get(robot)
        if state is not None and not state.stopped:
            safety = self._conflict(robot, own)
            if safety is not None:
                times.append(safety[0])
        elif state is not None:
            times.extend(self._restart_wakes(robot, own, state))
        if changed and (robot in self.blocked or state is not None and state.stopped):
            times.append(now)
        time = min(times, default=float("inf"))
        old = self._pending.get(robot)
        if old is not None and old[0] == time:
            return
        if self._pending.pop(robot, None) is not None:
            self._discard_budget += 1
        if time <= self.engine.horizon:
            self._next += 1
            self._pending[robot] = (time, self._next)
            self._schedule(
                time, _ControlEvent("wake", robot, self._next), Precedence.PHYSICAL_SAFETY
            )
        if self._discard_budget >= 64 + 2 * len(self.routes):
            self.engine._calendar.compact(
                lambda event: event.kind != EventKind.ROBOT_CONTROL or not self._stale(event)
            )
            self._discard_budget = 0

    def _validate_install(
        self, identity: EntityIdentity, segment: TrajectorySegment, lifecycle: RobotLifecycle
    ) -> None:
        kind, identifier = identity
        if kind == ROBOT and identifier in self.routes and not self._internal:
            prior = self.engine._entities[identity].lifecycle
            if (
                identifier in self.commitments
                or (prior == lifecycle == RobotLifecycle.EXTERNAL)
                or segment.velocity != (0, 0)
            ):
                raise SimulatorIntegrityError("managed robot motion requires a commitment")
            self.edge_at.pop(identifier, None)

    def _portal_clear(self, position: Position2D) -> bool:
        separation = 2 * self.control.radius + self.control.margin
        return all(
            c.path.distance(Point(position)) >= separation for c in self.commitments.values()
        )

    def cancel_pending(self, robot: int) -> bool:
        self.engine._require_active()
        if robot in self.commitments:
            return False
        changed = self._queue.pop(robot, None) is not None or robot in self.blocked
        if changed:
            self._unblock(robot)
            self._emit("cancelled", robot)
            self._predict(robot)
        return changed

    def _handling_complete(self, robot: int) -> None:
        if robot in self.routes:
            self._emit("handling_complete", robot)
        blocked = self.blocked.get(robot)
        if blocked is not None and blocked.outcome.status == "handling":
            self._predict(robot, changed=True)

    def _changed(self, identity: EntityIdentity) -> None:
        current = self.engine._entities.get(identity)
        segment = current.current_trajectory if current else None
        now = self.engine.current_time
        for robot in sorted(self.routes):
            if identity == (ROBOT, robot):
                continue
            entity = self.engine._entities.get((ROBOT, robot))
            own = entity.current_trajectory if entity else None
            if own is None:
                continue
            blocked = self.blocked.get(robot)
            if blocked is not None:
                relevant = (
                    robot in self._blocked_by.get(identity[1], ())
                    if identity[0] == ROBOT
                    else identity[1] in blocked.outcome.pedestrians
                )
                if relevant:
                    self._predict(robot, changed=True)
                continue
            if segment is None:
                self._predict(robot, changed=True)
            else:
                minimum = minimum_separation(
                    TrajectorySegment(now, position_at(own, now), own.velocity, own.t_end, 0),
                    TrajectorySegment(
                        now, position_at(segment, now), segment.velocity, segment.t_end, 0
                    ),
                )
                if minimum is not None and minimum[0] <= self.control.sensing**2:
                    self._predict(robot, changed=True)
                elif robot in self._pending:
                    # A changed agent can invalidate a previously queued approach.
                    self._predict(robot)

    def _stale(self, event: Event) -> bool:
        payload = event.payload
        if not isinstance(payload, _ControlEvent):
            return True
        if payload.kind == "wake":
            return self._pending.get(payload.robot) != (event.time, payload.token)
        if payload.kind == "finish":
            entity = self.engine._entities.get((ROBOT, payload.robot))
            return (
                payload.robot not in self.commitments
                or entity is None
                or entity.generation != payload.token
            )
        if payload.kind == "deadlock":
            return payload.token != self._cycle_token or not self._cycle
        return False

    def _finish(self, robot: int) -> None:
        state = self.commitments[robot]
        identity = ROBOT, robot
        motion = self.engine._trajectory(identity)
        now = self.engine.current_time
        if dist(position_at(motion, now), state.target) > POSITION_TOLERANCE:
            raise RuntimeError("commitment did not reach its authorized endpoint")
        if state.continuation:
            if now == self.engine.horizon:
                return
            edge, *remaining = state.continuation
            self.edge_at[robot] = edge
            checkpoint, state.target = self._points(self.edges[edge])
            # If the new segment must stop immediately, its stationary law still spans the stop.
            self._install(
                robot,
                TrajectorySegment(
                    now, checkpoint, (0, 0), self.engine.horizon, motion.generation + 1
                ),
            )
            state.continuation = tuple(remaining)
            self._go(robot, state)
            return
        del self.commitments[robot]
        self._install(
            robot,
            TrajectorySegment(
                now, state.target, (0, 0), self.engine.horizon, motion.generation + 1
            ),
        )
        self.clearances += 1
        self._emit("cleared", robot, state)
        if self._owners.get("narrow") == robot and (
            self.engine._facility is None
            or self.engine._facility.passage.region.distance(Point(state.target))
            > self.control.radius
        ):
            del self._owners["narrow"]
        for waiter in sorted(self._blocked_by.get(robot, ())):
            self._emit("resource_changed", waiter)
            self._predict(waiter, changed=True)
        self._predict(robot)

    def _dispatch(self, event: Event) -> None:
        payload = event.payload
        assert isinstance(payload, _ControlEvent)
        if payload.kind == "batch":
            self._batch = False
            queued = self._queue
            self._queue = {}
            for robot, (when, movement) in sorted(
                queued.items(), key=lambda item: (item[1][0], item[0])
            ):
                self._attempt(robot, when, movement)
        elif payload.kind == "finish":
            self._finish(payload.robot)
        elif payload.kind == "deadlock":
            self.deadlocks += 1
            self._emit("persistent_cycle")
        else:
            robot = payload.robot
            self._pending.pop(robot, None)
            self.wakeups += 1
            state = self.commitments.get(robot)
            if state is not None:
                own = self.engine._trajectory((ROBOT, robot))
                now = self.engine.current_time
                if state.stopped:
                    self._go(robot, state)
                else:
                    conflict = self._conflict(robot, own)
                    if conflict is not None and conflict[0] == now:
                        self._stop(robot, state, conflict[1])
                        self._discard_budget += 1
                        self._install(
                            robot, successor_segment(own, now, (0, 0), self.engine.horizon)
                        )
                    self._predict(robot)
            elif robot in self.blocked and robot not in self._queue:
                blocked = self.blocked[robot]
                self.reevaluations += 1
                self._enqueue(robot, blocked.since, blocked.movement)
            else:
                self._predict(robot)
