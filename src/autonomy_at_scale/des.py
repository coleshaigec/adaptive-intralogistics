"""Authoritative, sequential physical execution for scripted replications."""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass, field, replace
from enum import IntEnum, StrEnum
from math import dist, isfinite
from numbers import Integral
from typing import TYPE_CHECKING

from autonomy_at_scale.event_calendar import Event, EventCalendar
from autonomy_at_scale.physical_diagnostics import (
    DiagnosticMode,
    DiagnosticSummary,
    PhysicalMonitor,
)
from autonomy_at_scale.trajectory import (
    Position2D,
    TrajectorySegment,
    position_at,
    successor_segment,
)

if TYPE_CHECKING:
    from autonomy_at_scale.facility import Edge, EmbeddedGraph, Facility, HoldingBuffer
    from autonomy_at_scale.information import InformationTransport
    from autonomy_at_scale.persistence import RunRecorder
    from autonomy_at_scale.production import Production
    from autonomy_at_scale.robot_execution import Fleet

WAYPOINT_TOLERANCE = 1e-9

# Match the artifact identity convention without loading the persistence backend.
ROBOT = 0
PEDESTRIAN = 1


class SimulatorIntegrityError(RuntimeError):
    """An invalid execution or violation of an authoritative engine invariant."""


class EventKind(IntEnum):
    TRAJECTORY_COMPLETION = 0
    SCRIPTED_MOTION_CHANGE = 1
    PEDESTRIAN_SPAWN = 2
    PEDESTRIAN_DESPAWN = 3
    SCRIPTED_ROUTE = 4
    SCRIPTED_WAIT = 5
    BUFFER_REQUEST = 6
    BUFFER_COMPLETION = 7
    BUFFER_RETRY = 8
    PEDESTRIAN_BEHAVIOR = 9
    PEDESTRIAN_CANDIDATE = 10
    INFORMATION_MESSAGE = 11
    PRODUCTION = 12
    ROBOT_CONTROL = 13


class Precedence(IntEnum):
    PHYSICAL_SAFETY = 0
    MOTION_COMPLETION = 10
    EXOGENOUS_PHYSICAL = 20
    OPERATIONAL_RESOURCE = 30
    INFORMATION_DELIVERY = 40
    PLANNING_DISPATCH = 50


type EntityIdentity = tuple[int, int]


class RobotLifecycle(StrEnum):
    EXTERNAL = "external"
    ENTERING = "entering"
    PARKED = "parked"
    EXITING = "exiting"


class PhysicalAbsenceError(SimulatorIntegrityError):
    """The entity has no external trajectory."""


@dataclass(frozen=True, slots=True)
class PhysicalEntity:
    entity_kind: int
    entity_id: int
    current_trajectory: TrajectorySegment | None
    lifecycle: RobotLifecycle = RobotLifecycle.EXTERNAL
    _absent_generation: int | None = None
    buffer_id: str | None = None

    @property
    def generation(self) -> int | None:
        if self.current_trajectory is not None:
            return self.current_trajectory.generation
        return self._absent_generation


@dataclass(frozen=True, slots=True)
class TrajectoryCompletion:
    entity_kind: int
    entity_id: int
    expected_generation: int


@dataclass(frozen=True, slots=True)
class ScriptedMotionChange:
    entity_kind: int
    entity_id: int
    new_velocity: Position2D
    new_end_time: float


@dataclass(frozen=True, slots=True)
class PedestrianSpawn:
    segment: TrajectorySegment


@dataclass(frozen=True, slots=True)
class PedestrianDespawn:
    entity_id: int


@dataclass(frozen=True, slots=True)
class ScriptedRoute:
    identity: EntityIdentity
    edge_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ScriptedWait:
    identity: EntityIdentity
    vertex_id: str
    duration: float


@dataclass(frozen=True, slots=True)
class _RouteProgress:
    edge_ids: tuple[str, ...]
    index: int


class BufferAction(StrEnum):
    ENTRY = "entry"
    EXIT = "exit"
    RETRY = "retry"


class BufferStatus(StrEnum):
    ADMITTED = "admitted"
    ENTRANCE_BUSY = "entrance_busy"
    FULL = "full"
    EXIT_BUSY = "exit_busy"
    PARKED = "parked"
    BLOCKED = "blocked"
    EMERGED = "emerged"


@dataclass(frozen=True, slots=True)
class BufferRequest:
    buffer_id: str
    robot_id: int
    action: BufferAction
    duration: float


@dataclass(frozen=True, slots=True)
class BufferCompletion:
    buffer_id: str
    robot_id: int
    action: BufferAction
    operation_id: int


@dataclass(frozen=True, slots=True)
class BufferOutcome:
    time: float
    sequence_id: int
    buffer_id: str
    robot_id: int
    action: BufferAction
    status: BufferStatus
    operation_id: int | None = None


@dataclass(frozen=True, slots=True)
class BufferSnapshot:
    capacity: int
    entering: int | None
    parked: frozenset[int]
    exiting: int | None

    @property
    def used_capacity(self) -> int:
        return len(self.parked) + int(self.entering is not None) + int(self.exiting is not None)

    @property
    def members(self) -> frozenset[int]:
        return self.parked if self.exiting is None else self.parked | {self.exiting}


@dataclass(frozen=True, slots=True)
class _Operation:
    identifier: int
    robot_id: int
    deadline: float
    blocked: bool = False


@dataclass(slots=True)
class _BufferState:
    definition: HoldingBuffer
    entry: _Operation | None = None
    parked: set[int] = field(default_factory=set)
    exit: _Operation | None = None

    @property
    def used_capacity(self) -> int:
        return len(self.parked) + int(self.entry is not None) + int(self.exit is not None)


@dataclass(frozen=True, slots=True)
class LifecycleCounters:
    pedestrian_spawns: int
    pedestrian_departures: int
    peak_active_pedestrians: int
    trajectory_retirements: int


@dataclass(frozen=True, slots=True)
class ExecutionCounters:
    valid_events_processed: int
    stale_events_discarded: int
    trajectory_installations: int
    peak_calendar_size: int


def _integer(value: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{label} must be an integer")
    return int(value)


def _identity(entity_kind: int, entity_id: int) -> EntityIdentity:
    kind, identifier = _integer(entity_kind, "entity_kind"), _integer(entity_id, "entity_id")
    if kind not in (ROBOT, PEDESTRIAN) or identifier < 0:
        raise ValueError(f"invalid entity identity {(kind, identifier)}")
    return kind, identifier


def _time(value: float, label: str) -> float:
    try:
        if isfinite(value) and value >= 0:
            return float(value)
    except OverflowError as error:
        raise ValueError(f"{label} must be finite and nonnegative") from error
    raise ValueError(f"{label} must be finite and nonnegative")


class DESEngine:
    """Own a replication's clock, calendar and current physical state."""

    _fleet: Fleet | None = None

    def __init__(
        self,
        start_time: float,
        horizon: float,
        *,
        same_timestamp_limit: int = 100_000,
        facility: Facility | None = None,
        recorder: RunRecorder | None = None,
        diagnostic_mode: DiagnosticMode = DiagnosticMode.RECORD,
    ) -> None:
        self._start_time = _time(start_time, "start_time")
        self._horizon = _time(horizon, "horizon")
        if self._horizon < self._start_time:
            raise ValueError("horizon precedes start_time")
        self._same_timestamp_limit = _integer(same_timestamp_limit, "same_timestamp_limit")
        if self._same_timestamp_limit <= 0:
            raise ValueError("same_timestamp_limit must be positive")
        self._current_time = self._start_time
        self._calendar = EventCalendar()
        self._entities: dict[EntityIdentity, PhysicalEntity] = {}
        self._started = False
        self._executing = False
        self._finalized = False
        self._failed = False
        self._precedence: int | None = None
        self._timestamp_events = 0
        self._valid_events = 0
        self._stale_events = 0
        self._installations = 0
        self._peak_calendar = 0
        self._initial_pedestrians: set[int] = set()
        self._first_dynamic_pedestrian = 0
        self._next_pedestrian_id = 0
        self._active_pedestrians = 0
        self._pedestrian_spawns = 0
        self._pedestrian_departures = 0
        self._peak_active_pedestrians = 0
        self._retirements = 0
        mode = DiagnosticMode(diagnostic_mode)
        self._monitor = None
        if mode is not DiagnosticMode.OFF:
            from autonomy_at_scale.facility import PhysicalParameters

            self._monitor = PhysicalMonitor(
                mode,
                facility.physical if facility is not None else PhysicalParameters(),
                facility.passage if facility is not None else None,
                recorder,
            )
        self._recorder = recorder
        if recorder is not None:
            recorder.attach_execution(self._start_time, self._horizon, facility)
        self._facility = facility
        self._routes: dict[EntityIdentity, _RouteProgress] = {}
        self._buffers = (
            {buffer.identifier: _BufferState(buffer) for buffer in facility.buffers}
            if facility is not None
            else {}
        )
        self._next_operation_id = 0
        self._last_buffer_outcome: BufferOutcome | None = None
        self._edge_index = (
            tuple(
                {edge.identifier: edge for edge in graph.edges}
                for graph in (facility.robot, facility.pedestrian)
            )
            if facility is not None
            else None
        )

    @property
    def current_time(self) -> float:
        return self._current_time

    @property
    def horizon(self) -> float:
        return self._horizon

    @property
    def finalized(self) -> bool:
        return self._finalized

    @property
    def entity_count(self) -> int:
        return len(self._entities)

    @property
    def calendar_size(self) -> int:
        """Physical heap population, including stale and beyond-horizon events."""
        return len(self._calendar)

    @property
    def counters(self) -> ExecutionCounters:
        return ExecutionCounters(
            self._valid_events, self._stale_events, self._installations, self._peak_calendar
        )

    @property
    def active_pedestrian_count(self) -> int:
        return self._active_pedestrians

    @property
    def lifecycle_counters(self) -> LifecycleCounters:
        return LifecycleCounters(
            self._pedestrian_spawns,
            self._pedestrian_departures,
            self._peak_active_pedestrians,
            self._retirements,
        )

    def peek_event(self) -> Event:
        """Inspect the next resident event. Raise IndexError if the heap is empty."""
        return self._calendar.peek()

    def inspect_entity(self, entity_kind: int, entity_id: int) -> PhysicalEntity:
        """Return an immutable diagnostic record of the current installed segment."""
        return self._entities[_identity(entity_kind, entity_id)]

    def position_of(self, entity_kind: int, entity_id: int) -> Position2D:
        """Evaluate an entity at the authoritative clock using the installed segment."""
        return position_at(self._trajectory(_identity(entity_kind, entity_id)), self._current_time)

    def _trajectory(self, identity: EntityIdentity) -> TrajectorySegment:
        segment = self._entities[identity].current_trajectory
        if segment is None:
            raise PhysicalAbsenceError(f"entity {identity} has no external trajectory")
        return segment

    def register_entity(self, entity_kind: int, entity_id: int, segment: TrajectorySegment) -> None:
        self._require_active()
        if self._started:
            raise SimulatorIntegrityError("initial registration is closed")
        identity = _identity(entity_kind, entity_id)
        if identity in self._entities:
            raise ValueError(f"entity {identity} already registered")
        if not isinstance(segment, TrajectorySegment):
            raise TypeError("segment must be a TrajectorySegment")
        if segment.t0 != self._start_time or segment.generation != 0:
            raise ValueError("initial segment must start at start_time with generation zero")
        if segment.t_end > self._horizon:
            raise ValueError("initial segment exceeds the horizon")
        self._install(identity, segment)
        if identity[0] == PEDESTRIAN:
            self._initial_pedestrians.add(identity[1])
            self._first_dynamic_pedestrian = max(self._first_dynamic_pedestrian, identity[1] + 1)
            self._next_pedestrian_id = self._first_dynamic_pedestrian
            self._add_active_pedestrian()

    def schedule_pedestrian_spawn(
        self, time: float, position: Position2D, velocity: Position2D, end_time: float
    ) -> Event:
        """Queue a spawn without allocating an authoritative identity."""
        self._require_active()
        segment = TrajectorySegment(time, position, velocity, end_time, 0)
        if segment.t_end > self._horizon:
            raise ValueError("pedestrian segment exceeds the horizon")
        return self._schedule(
            segment.t0,
            Precedence.EXOGENOUS_PHYSICAL,
            EventKind.PEDESTRIAN_SPAWN,
            PedestrianSpawn(segment),
        )

    def schedule_pedestrian_despawn(self, time: float, entity_id: int) -> Event:
        """Queue departure of a currently registered pedestrian."""
        self._require_active()
        identity = _identity(PEDESTRIAN, entity_id)
        if identity not in self._entities:
            raise ValueError(f"unregistered entity {identity}")
        return self._schedule(
            time,
            Precedence.EXOGENOUS_PHYSICAL,
            EventKind.PEDESTRIAN_DESPAWN,
            PedestrianDespawn(identity[1]),
        )

    def _add_active_pedestrian(self) -> None:
        self._active_pedestrians += 1
        self._peak_active_pedestrians = max(self._peak_active_pedestrians, self._active_pedestrians)

    def _spawn(self, payload: PedestrianSpawn) -> None:
        if payload.segment.t0 != self._current_time or payload.segment.generation != 0:
            raise SimulatorIntegrityError("invalid initial pedestrian segment")
        identity = (PEDESTRIAN, self._next_pedestrian_id)
        if payload.segment.t_end == self._current_time < self._horizon:
            fallback = self._stationary_successor(payload.segment)
            self._install(identity, payload.segment, schedule_completion=False)
            self._install(identity, fallback)
        else:
            self._install(identity, payload.segment)
        self._next_pedestrian_id += 1
        self._pedestrian_spawns += 1
        self._add_active_pedestrian()

    def _despawn(self, payload: PedestrianDespawn) -> None:
        identity = (PEDESTRIAN, payload.entity_id)
        segment = self._trajectory(identity)
        position_at(segment, self._current_time)
        self._retire_trajectory(identity, segment, self._current_time)
        del self._entities[identity]
        self._routes.pop(identity, None)
        self._active_pedestrians -= 1
        self._pedestrian_departures += 1
        if self._fleet is not None:
            self._fleet._changed(identity)

    def schedule_motion_change(
        self,
        time: float,
        entity_kind: int,
        entity_id: int,
        new_velocity: Position2D,
        new_end_time: float,
    ) -> Event:
        """Schedule an absolute-time scripted instruction for an existing entity."""
        self._require_active()
        identity = _identity(entity_kind, entity_id)
        if identity not in self._entities:
            raise ValueError(f"unregistered entity {identity}")
        time = _time(time, "event time")
        end = _time(new_end_time, "new_end_time")
        if not time <= end <= self._horizon:
            raise ValueError("scripted segment must end between event time and horizon")
        if not isinstance(new_velocity, tuple) or len(new_velocity) != 2:
            raise TypeError("new_velocity must be a two-component tuple")
        vx, vy = new_velocity
        if not isinstance(vx, (int, float)) or not isinstance(vy, (int, float)):
            raise TypeError("new_velocity components must be numeric")
        velocity = (float(vx), float(vy))
        if not all(map(isfinite, velocity)):
            raise ValueError("new_velocity must be finite")
        return self._schedule(
            time,
            self._script_precedence(identity[0]),
            EventKind.SCRIPTED_MOTION_CHANGE,
            ScriptedMotionChange(*identity, velocity, end),
        )

    @staticmethod
    def _script_precedence(kind: int) -> Precedence:
        return Precedence.EXOGENOUS_PHYSICAL if kind == PEDESTRIAN else Precedence.PLANNING_DISPATCH

    def _network(self, kind: int) -> tuple[EmbeddedGraph, dict[str, Edge], float]:
        if self._facility is None or self._edge_index is None:
            raise SimulatorIntegrityError("scripted graph motion requires a facility")
        if kind == ROBOT:
            return (
                self._facility.robot,
                self._edge_index[ROBOT],
                self._facility.physical.robot_speed,
            )
        return (
            self._facility.pedestrian,
            self._edge_index[PEDESTRIAN],
            self._facility.physical.pedestrian_speed,
        )

    def schedule_route(
        self, time: float, entity_kind: int, entity_id: int, edge_ids: tuple[str, ...]
    ) -> Event:
        """Queue a supplied route. Its starting pose is checked at execution."""
        self._require_active()
        identity = _identity(entity_kind, entity_id)
        if identity not in self._entities:
            raise ValueError(f"unregistered entity {identity}")
        ids = tuple(edge_ids)
        if not ids:
            raise ValueError("route must contain an edge")
        graph, edges, _ = self._network(identity[0])
        previous = None
        for name in ids:
            edge = edges.get(name)
            if edge is None:
                raise ValueError(f"edge {name!r} is not in the entity's transportation graph")
            if (
                not isfinite(edge.length)
                or edge.length <= 0
                or edge.source not in graph.vertices
                or edge.destination not in graph.vertices
            ):
                raise ValueError(f"edge {name!r} is not traversable")
            if (
                graph.vertices[edge.source].role == "buffer_entrance"
                or graph.vertices[edge.destination].role == "buffer_exit"
            ):
                raise ValueError("a route cannot traverse a buffer interior")
            if previous is not None and previous != edge.source:
                raise ValueError("route edges are not directed and connected")
            previous = edge.destination
        return self._schedule(
            time,
            self._script_precedence(identity[0]),
            EventKind.SCRIPTED_ROUTE,
            ScriptedRoute(identity, ids),
        )

    def schedule_wait(
        self, time: float, entity_kind: int, entity_id: int, vertex_id: str, duration: float
    ) -> Event:
        """Queue a planned stationary interval at a permitted vertex."""
        self._require_active()
        identity = _identity(entity_kind, entity_id)
        if identity not in self._entities:
            raise ValueError(f"unregistered entity {identity}")
        graph, _, _ = self._network(identity[0])
        vertex = graph.vertices.get(vertex_id)
        if vertex is None or (identity[0] == ROBOT and not vertex.waiting):
            raise ValueError("planned waiting is prohibited at this vertex")
        duration = _time(duration, "waiting duration")
        return self._schedule(
            time,
            self._script_precedence(identity[0]),
            EventKind.SCRIPTED_WAIT,
            ScriptedWait(identity, vertex_id, duration),
        )

    def _start_route(self, payload: ScriptedRoute) -> None:
        graph, edges, _ = self._network(payload.identity[0])
        start = graph.vertices[edges[payload.edge_ids[0]].source].position
        preceding = self._external_trajectory(payload.identity)
        if position_at(preceding, self._current_time) != start:
            raise SimulatorIntegrityError("route starts at a different physical waypoint")
        self._install_route_edge(payload.identity, _RouteProgress(payload.edge_ids, 0))

    def _install_route_edge(self, identity: EntityIdentity, progress: _RouteProgress) -> None:
        graph, edges, speed = self._network(identity[0])
        edge = edges[progress.edge_ids[progress.index]]
        source = graph.vertices[edge.source].position
        target = graph.vertices[edge.destination].position
        duration = edge.length / speed
        full_end = self._current_time + duration
        if full_end <= self._current_time or not isfinite(full_end):
            raise SimulatorIntegrityError("graph edge duration is not representable at this time")
        segment = TrajectorySegment(
            self._current_time,
            source,
            ((target[0] - source[0]) / duration, (target[1] - source[1]) / duration),
            min(full_end, self._horizon),
            self._trajectory(identity).generation + 1,
        )
        self._install(identity, segment, complete_at_horizon=full_end == self._horizon)
        self._routes[identity] = progress

    def _complete_route_edge(self, identity: EntityIdentity, preceding: TrajectorySegment) -> None:
        progress = self._routes[identity]
        graph, edges, _ = self._network(identity[0])
        edge = edges[progress.edge_ids[progress.index]]
        waypoint = graph.vertices[edge.destination].position
        if not dist(position_at(preceding, self._current_time), waypoint) <= WAYPOINT_TOLERANCE:
            raise SimulatorIntegrityError("graph endpoint differs from its authoritative waypoint")
        next_index = progress.index + 1
        if next_index < len(progress.edge_ids) and self._current_time < self._horizon:
            self._install_route_edge(identity, _RouteProgress(progress.edge_ids, next_index))
        else:
            self._install(
                identity,
                TrajectorySegment(
                    self._current_time,
                    waypoint,
                    (0.0, 0.0),
                    self._horizon,
                    preceding.generation + 1,
                ),
            )
            del self._routes[identity]

    def _wait(self, payload: ScriptedWait) -> None:
        graph, _, _ = self._network(payload.identity[0])
        if self.position_of(*payload.identity) != graph.vertices[payload.vertex_id].position:
            raise SimulatorIntegrityError("planned wait starts at a different physical waypoint")
        end = min(self._current_time + payload.duration, self._horizon)
        if payload.duration > 0 and end == self._current_time < self._horizon:
            raise SimulatorIntegrityError("waiting duration cannot advance the timestamp")
        self._replace_motion(payload.identity, (0.0, 0.0), end)

    def _external_trajectory(self, identity: EntityIdentity) -> TrajectorySegment:
        if self._entities[identity].lifecycle != RobotLifecycle.EXTERNAL:
            raise SimulatorIntegrityError(f"entity {identity} is not in the external lifecycle")
        return self._trajectory(identity)

    @property
    def last_buffer_outcome(self) -> BufferOutcome | None:
        """Outcome of the most recent live dispatch, if it processed a buffer request."""
        return self._last_buffer_outcome

    def inspect_buffer(self, buffer_id: str) -> BufferSnapshot:
        state = self._buffer(buffer_id)
        return BufferSnapshot(
            state.definition.capacity,
            state.entry.robot_id if state.entry is not None else None,
            frozenset(state.parked),
            state.exit.robot_id if state.exit is not None else None,
        )

    def _buffer(self, buffer_id: str) -> _BufferState:
        try:
            return self._buffers[buffer_id]
        except KeyError as error:
            raise ValueError(f"unknown buffer {buffer_id!r}") from error

    def register_parked_robot(self, robot_id: int, buffer_id: str) -> None:
        """Initialize logical membership with no previously installed trajectory."""
        self._require_active()
        if self._started:
            raise SimulatorIntegrityError("initial registration is closed")
        identity = _identity(ROBOT, robot_id)
        state = self._buffer(buffer_id)
        if identity in self._entities:
            raise ValueError(f"entity {identity} already registered")
        if state.used_capacity >= state.definition.capacity:
            raise ValueError(f"initial buffer {buffer_id!r} is full")
        self._entities[identity] = PhysicalEntity(
            *identity,
            None,
            lifecycle=RobotLifecycle.PARKED,
            buffer_id=buffer_id,
        )
        state.parked.add(identity[1])
        self._membership_transition(self._current_time, None, identity[1], buffer_id, True)

    def schedule_buffer_entry(
        self, time: float, robot_id: int, buffer_id: str, duration: float
    ) -> Event:
        return self._schedule_buffer_request(
            time, robot_id, buffer_id, duration, BufferAction.ENTRY
        )

    def schedule_buffer_exit(
        self, time: float, robot_id: int, buffer_id: str, duration: float
    ) -> Event:
        return self._schedule_buffer_request(time, robot_id, buffer_id, duration, BufferAction.EXIT)

    def _schedule_buffer_request(
        self, time: float, robot_id: int, buffer_id: str, duration: float, action: BufferAction
    ) -> Event:
        self._require_active()
        identity = _identity(ROBOT, robot_id)
        if identity not in self._entities:
            raise ValueError(f"unregistered entity {identity}")
        self._buffer(buffer_id)
        duration = _time(duration, "buffer operation duration")
        if duration == 0:
            raise ValueError("buffer operation duration must be positive")
        return self._schedule(
            time,
            Precedence.PLANNING_DISPATCH,
            EventKind.BUFFER_REQUEST,
            BufferRequest(buffer_id, identity[1], action, duration),
        )

    def schedule_emergence_retry(self, time: float, robot_id: int, buffer_id: str) -> Event:
        """Queue a later retry for the currently blocked exit operation."""
        self._require_active()
        identity = _identity(ROBOT, robot_id)
        operation = self._buffer(buffer_id).exit
        if operation is None or operation.robot_id != identity[1] or not operation.blocked:
            raise SimulatorIntegrityError("no matching blocked exit operation")
        time = _time(time, "retry time")
        if time <= self._current_time:
            raise SimulatorIntegrityError("emergence retry must be strictly later")
        return self._schedule(
            time,
            Precedence.PLANNING_DISPATCH,
            EventKind.BUFFER_RETRY,
            BufferCompletion(buffer_id, identity[1], BufferAction.RETRY, operation.identifier),
        )

    def _portal(self, vertex: str) -> Position2D:
        if self._facility is None:
            raise SimulatorIntegrityError("buffer operations require a facility")
        return self._facility.robot.vertices[vertex].position

    def _new_operation(self, request: BufferRequest, deadline: float) -> _Operation:
        operation = _Operation(self._next_operation_id, request.robot_id, deadline)
        self._schedule(
            deadline,
            Precedence.OPERATIONAL_RESOURCE,
            EventKind.BUFFER_COMPLETION,
            BufferCompletion(
                request.buffer_id, request.robot_id, request.action, operation.identifier
            ),
        )
        self._next_operation_id += 1
        return operation

    def _operation_deadline(self, duration: float) -> float:
        deadline = self._current_time + duration
        if not isfinite(deadline) or deadline <= self._current_time:
            raise SimulatorIntegrityError("buffer operation has no representable future deadline")
        return deadline

    def _buffer_outcome(
        self,
        event: Event,
        payload: BufferRequest | BufferCompletion,
        status: BufferStatus,
        operation_id: int | None = None,
    ) -> None:
        self._last_buffer_outcome = BufferOutcome(
            event.time,
            event.sequence_id,
            payload.buffer_id,
            payload.robot_id,
            payload.action,
            status,
            operation_id,
        )

    def _begin_entry(self, event: Event, request: BufferRequest) -> None:
        state = self._buffer(request.buffer_id)
        identity = (ROBOT, request.robot_id)
        segment = self._external_trajectory(identity)
        position = self._portal(state.definition.entrance)
        if not dist(position_at(segment, self._current_time), position) <= WAYPOINT_TOLERANCE:
            raise SimulatorIntegrityError("robot is not at the selected buffer entrance")
        if state.entry is not None or (
            self._fleet is not None and request.robot_id in self._fleet.commitments
        ):
            self._buffer_outcome(event, request, BufferStatus.ENTRANCE_BUSY)
            return
        if state.used_capacity >= state.definition.capacity:
            self._buffer_outcome(event, request, BufferStatus.FULL)
            return
        deadline = self._operation_deadline(request.duration)
        stationary = TrajectorySegment(
            self._current_time,
            position,
            (0.0, 0.0),
            min(deadline, self._horizon),
            segment.generation + 1,
        )
        state.entry = self._new_operation(request, deadline)
        self._install(
            identity,
            stationary,
            schedule_completion=False,
            lifecycle=RobotLifecycle.ENTERING,
            buffer_id=request.buffer_id,
        )
        self._routes.pop(identity, None)
        self._buffer_outcome(event, request, BufferStatus.ADMITTED, state.entry.identifier)

    def _begin_exit(self, event: Event, request: BufferRequest) -> None:
        state = self._buffer(request.buffer_id)
        identity = (ROBOT, request.robot_id)
        entity = self._entities[identity]
        if (
            entity.lifecycle != RobotLifecycle.PARKED
            or entity.buffer_id != request.buffer_id
            or request.robot_id not in state.parked
        ):
            raise SimulatorIntegrityError("robot is not parked in the selected buffer")
        if state.exit is not None:
            self._buffer_outcome(event, request, BufferStatus.EXIT_BUSY)
            return
        deadline = self._operation_deadline(request.duration)
        state.exit = self._new_operation(request, deadline)
        state.parked.remove(request.robot_id)
        self._entities[identity] = replace(entity, lifecycle=RobotLifecycle.EXITING)
        self._buffer_outcome(event, request, BufferStatus.ADMITTED, state.exit.identifier)

    def _is_obsolete_operation(self, event: Event) -> bool:
        payload = event.payload
        if not isinstance(payload, BufferCompletion):
            raise SimulatorIntegrityError("invalid buffer operation payload")
        if not 0 <= payload.operation_id < self._next_operation_id:
            raise SimulatorIntegrityError("buffer event refers to a never-allocated operation")
        state = self._buffer(payload.buffer_id)
        operation = state.entry if payload.action == BufferAction.ENTRY else state.exit
        if (
            operation is None
            or operation.identifier != payload.operation_id
            or operation.robot_id != payload.robot_id
        ):
            return True
        if event.kind == EventKind.BUFFER_RETRY:
            return not operation.blocked
        return operation.blocked or event.time != operation.deadline

    def _complete_entry(self, event: Event, payload: BufferCompletion) -> None:
        state = self._buffer(payload.buffer_id)
        identity = (ROBOT, payload.robot_id)
        segment = self._trajectory(identity)
        self._retire_trajectory(identity, segment, self._current_time)
        self._entities[identity] = PhysicalEntity(
            *identity,
            None,
            lifecycle=RobotLifecycle.PARKED,
            _absent_generation=segment.generation,
            buffer_id=payload.buffer_id,
        )
        state.parked.add(payload.robot_id)
        state.entry = None
        if self._fleet is not None:
            self._fleet._changed(identity)
        self._membership_transition(
            event.time, event.sequence_id, payload.robot_id, payload.buffer_id, True
        )
        self._buffer_outcome(event, payload, BufferStatus.PARKED, payload.operation_id)

    def _portal_available(self, position: Position2D) -> bool:
        if self._facility is None:
            raise SimulatorIntegrityError("emergence requires a facility")
        physical = self._facility.physical
        for entity in self._entities.values():
            segment = entity.current_trajectory
            if segment is None:
                continue
            threshold = (
                physical.robot_separation
                if entity.entity_kind == ROBOT
                else physical.pedestrian_separation
            )
            if dist(position_at(segment, self._current_time), position) <= threshold:
                return False
        return True

    def _emerge(self, event: Event, payload: BufferCompletion) -> None:
        state = self._buffer(payload.buffer_id)
        operation = state.exit
        if operation is None:
            raise SimulatorIntegrityError("exit operation disappeared before emergence")
        identity = (ROBOT, payload.robot_id)
        entity = self._entities[identity]
        position = self._portal(state.definition.exit)
        if not self._portal_available(position) or (
            self._fleet is not None and not self._fleet._portal_clear(position)
        ):
            state.exit = replace(operation, blocked=True)
            self._buffer_outcome(event, payload, BufferStatus.BLOCKED, operation.identifier)
            return
        preceding_generation = entity.generation
        generation = 0 if preceding_generation is None else preceding_generation + 1
        self._install(
            identity,
            TrajectorySegment(
                self._current_time,
                position,
                (0.0, 0.0),
                self._horizon,
                generation,
            ),
        )
        state.exit = None
        self._membership_transition(
            event.time, event.sequence_id, payload.robot_id, payload.buffer_id, False
        )
        self._buffer_outcome(event, payload, BufferStatus.EMERGED, operation.identifier)

    def _membership_transition(
        self, time: float, sequence_id: int | None, robot_id: int, buffer_id: str, entered: bool
    ) -> None:
        """Logical membership boundary. Initial memberships have no calendar sequence."""
        state = self._buffer(buffer_id)
        if (
            time != self._current_time
            or (robot_id in state.parked) != entered
            or (sequence_id is None and self._started)
        ):
            raise SimulatorIntegrityError("inconsistent logical membership transition")
        if self._recorder is not None:
            try:
                self._recorder.record_membership(time, robot_id, buffer_id, entered)
            except BaseException:
                self._failed = True
                with suppress(Exception):
                    self._recorder.abort()
                raise

    def _require_active(self) -> None:
        if self._failed:
            raise SimulatorIntegrityError("replication failed")
        if self._finalized:
            raise SimulatorIntegrityError("replication finalized")

    def _schedule(self, time: float, precedence: int, kind: int, payload: object) -> Event:
        self._require_active()
        time = _time(time, "event time")
        if time < self._current_time:
            raise SimulatorIntegrityError(f"cannot schedule in the past at time {time}")
        if (
            time == self._current_time
            and self._precedence is not None
            and precedence < self._precedence
        ):
            raise SimulatorIntegrityError(
                f"cannot schedule precedence {precedence} at time {time} after "
                f"entering precedence {self._precedence}"
            )
        try:
            event = self._calendar.schedule(time, precedence, kind, payload)
            self._peak_calendar = max(self._peak_calendar, len(self._calendar))
        except BaseException:
            self._failed = True
            raise
        return event

    def _advance_to(self, time: float) -> None:
        if not self._current_time <= time <= self._horizon:
            raise SimulatorIntegrityError(f"invalid clock advancement to {time}")
        if time > self._current_time:
            self._current_time = time
            self._precedence = None
            self._timestamp_events = 0

    @property
    def diagnostic_summary(self) -> DiagnosticSummary:
        return self._monitor.summary if self._monitor is not None else DiagnosticSummary()

    def _passage_routes(self) -> set[EntityIdentity]:
        if self._facility is None:
            return set()
        edges = self._facility.passage.edges
        planned = {
            identity
            for identity, route in self._routes.items()
            if identity[0] == ROBOT and route.edge_ids[route.index] in edges
        }
        if self._fleet is not None and (owner := self._fleet._owners.get("narrow")) is not None:
            planned.add((ROBOT, owner))
        return planned

    def _observe_elapsed(self, end: float) -> None:
        monitor = self._monitor
        if monitor is not None and end > self._current_time:
            monitor.observe_contacts(self._current_time, end, self._entities)
            routed = self._passage_routes()
            monitor.observe_passage(
                self._current_time, end, self._entities, routed, self._routes.keys() - routed
            )

    def step(self) -> Event | None:
        """Process one valid event, or reach the horizon and return None.

        Obsolete events are skipped without advancing the clock. Calling after
        normal termination or an execution failure raises SimulatorIntegrityError.
        """
        self._require_active()
        if self._executing:
            raise SimulatorIntegrityError("nested event execution")
        initial = not self._started
        self._started = True
        self._executing = True
        try:
            if initial and self._monitor is not None:
                self._monitor.observe_contacts(
                    self._current_time, self._current_time, self._entities
                )
            while self._calendar and self._calendar.peek().time <= self._horizon:
                event = self._calendar.pop()
                if self._is_stale(event):
                    self._stale_events += 1
                    continue
                self._observe_elapsed(event.time)
                self._advance_to(event.time)
                if self._precedence is not None and event.precedence < self._precedence:
                    raise SimulatorIntegrityError("calendar re-entered an earlier precedence phase")
                if self._timestamp_events >= self._same_timestamp_limit:
                    raise SimulatorIntegrityError(
                        f"same-timestamp event limit {self._same_timestamp_limit} reached at "
                        f"time {self._current_time} after {self._timestamp_events} valid events"
                    )
                self._precedence = event.precedence
                self._last_buffer_outcome = None
                self._dispatch(event)
                if self._monitor is not None:
                    self._monitor.observe_contacts(event.time, event.time, self._entities)
                    self._monitor.track_passage(self._passage_routes())
                self._timestamp_events += 1
                self._valid_events += 1
                return event
            self._observe_elapsed(self._horizon)
            self._advance_to(self._horizon)
            if self._monitor is not None:
                routed = self._passage_routes()
                self._monitor.observe_passage(
                    self._horizon,
                    self._horizon,
                    self._entities,
                    routed,
                    self._routes.keys() - routed,
                )
                self._monitor.finish(self._horizon)
            for identity, entity in self._entities.items():
                if entity.current_trajectory is not None:
                    self._retire_trajectory(identity, entity.current_trajectory, self._horizon)
            self._routes.clear()
            self._finalize_artifacts()
            self._finalized = True
            return None
        except BaseException:
            self._failed = True
            raise
        finally:
            self._executing = False
            if self._failed and self._recorder is not None:
                with suppress(Exception):
                    self._recorder.abort()

    def _finalize_artifacts(self) -> None:
        if self._fleet is not None:
            self._fleet._finalize()
        if self._production is not None:
            self._production._finalize()
        if self._recorder is not None:
            self._recorder.finalize(self._current_time)

    def run(self) -> None:
        """Process eligible events to normal inclusive-horizon termination."""
        while self.step() is not None:
            pass

    def _is_stale(self, event: Event) -> bool:
        if event.kind == EventKind.ROBOT_CONTROL and self._fleet is not None:
            return self._fleet._stale(event)
        if event.kind == EventKind.PRODUCTION and self._production is not None:
            return self._production._stale(event)
        if event.kind in (EventKind.BUFFER_COMPLETION, EventKind.BUFFER_RETRY):
            return self._is_obsolete_operation(event)
        if event.kind != EventKind.TRAJECTORY_COMPLETION:
            return False
        payload = event.payload
        if not isinstance(payload, TrajectoryCompletion):
            raise SimulatorIntegrityError("invalid completion payload")
        entity = self._entities.get((payload.entity_kind, payload.entity_id))
        if entity is None:
            identifier = payload.entity_id
            if payload.entity_kind == PEDESTRIAN and (
                identifier in self._initial_pedestrians
                or self._first_dynamic_pedestrian <= identifier < self._next_pedestrian_id
            ):
                return True
            raise SimulatorIntegrityError("completion references an unregistered entity")
        return (
            entity.current_trajectory is None
            or payload.expected_generation != entity.current_trajectory.generation
        )

    _production: Production | None = None
    _information: InformationTransport | None = None

    def _attach_information(self, transport: InformationTransport) -> None:
        self._require_active()
        if self._started or self._information is not None:
            raise SimulatorIntegrityError(
                "information transport must be attached once before execution"
            )
        self._information = transport

    def _dispatch(self, event: Event) -> None:
        if event.kind == EventKind.ROBOT_CONTROL and self._fleet is not None:
            self._fleet._dispatch(event)
            return
        if event.kind == EventKind.PRODUCTION:
            if self._production is None:
                raise SimulatorIntegrityError("production event without subsystem")
            self._production._dispatch(event)
            return
        if event.kind == EventKind.INFORMATION_MESSAGE:
            if self._information is None:
                raise SimulatorIntegrityError("information delivery without transport")
            self._information._deliver(event)
            return
        payload = event.payload
        if event.kind == EventKind.TRAJECTORY_COMPLETION and isinstance(
            payload, TrajectoryCompletion
        ):
            identity = (payload.entity_kind, payload.entity_id)
            preceding = self._external_trajectory(identity)
            if preceding.t_end != self._current_time:
                raise SimulatorIntegrityError(
                    "live completion does not match installed segment end"
                )
            if identity in self._routes:
                self._complete_route_edge(identity, preceding)
            else:
                self._install(identity, self._stationary_successor(preceding))
        elif event.kind == EventKind.SCRIPTED_MOTION_CHANGE and isinstance(
            payload, ScriptedMotionChange
        ):
            self._replace_motion(
                (payload.entity_kind, payload.entity_id), payload.new_velocity, payload.new_end_time
            )
        elif event.kind == EventKind.PEDESTRIAN_SPAWN and isinstance(payload, PedestrianSpawn):
            self._spawn(payload)
        elif event.kind == EventKind.PEDESTRIAN_DESPAWN and isinstance(payload, PedestrianDespawn):
            self._despawn(payload)
        elif event.kind == EventKind.SCRIPTED_ROUTE and isinstance(payload, ScriptedRoute):
            self._start_route(payload)
        elif event.kind == EventKind.SCRIPTED_WAIT and isinstance(payload, ScriptedWait):
            self._wait(payload)
        elif event.kind == EventKind.BUFFER_REQUEST and isinstance(payload, BufferRequest):
            if payload.action == BufferAction.ENTRY:
                self._begin_entry(event, payload)
            else:
                self._begin_exit(event, payload)
        elif event.kind in (EventKind.BUFFER_COMPLETION, EventKind.BUFFER_RETRY) and isinstance(
            payload, BufferCompletion
        ):
            if payload.action == BufferAction.ENTRY:
                self._complete_entry(event, payload)
            else:
                self._emerge(event, payload)
        else:
            raise SimulatorIntegrityError(f"unsupported domain event kind or payload: {event.kind}")

    def _stationary_successor(self, segment: TrajectorySegment) -> TrajectorySegment:
        return successor_segment(segment, self._current_time, (0.0, 0.0), self._horizon)

    def _replace_motion(
        self, identity: EntityIdentity, velocity: Position2D, end_time: float
    ) -> None:
        preceding = self._external_trajectory(identity)
        candidate = successor_segment(preceding, self._current_time, velocity, end_time)
        if candidate.t_end > self._horizon:
            raise ValueError("candidate segment exceeds the horizon")
        if candidate.t_end == self._current_time < self._horizon:
            fallback = self._stationary_successor(candidate)
            self._install(identity, candidate, schedule_completion=False)
            self._install(identity, fallback)
        else:
            self._install(identity, candidate)
        self._routes.pop(identity, None)

    def _install(
        self,
        identity: EntityIdentity,
        segment: TrajectorySegment,
        *,
        schedule_completion: bool = True,
        complete_at_horizon: bool = False,
        lifecycle: RobotLifecycle = RobotLifecycle.EXTERNAL,
        buffer_id: str | None = None,
    ) -> None:
        if not segment.t0 <= self._current_time <= segment.t_end <= self._horizon:
            raise SimulatorIntegrityError("cannot install a segment outside the clock domain")
        if self._production is not None:
            self._production._check_motion(identity, segment, lifecycle)
        if self._fleet is not None:
            self._fleet._validate_install(identity, segment, lifecycle)
        entity = PhysicalEntity(*identity, segment, lifecycle=lifecycle, buffer_id=buffer_id)
        try:
            if (segment.t_end < self._horizon or complete_at_horizon) and schedule_completion:
                self._schedule(
                    segment.t_end,
                    Precedence.MOTION_COMPLETION,
                    EventKind.TRAJECTORY_COMPLETION,
                    TrajectoryCompletion(*identity, segment.generation),
                )
            preceding = self._entities.get(identity)
            if preceding is not None and preceding.current_trajectory is not None:
                self._retire_trajectory(identity, preceding.current_trajectory, self._current_time)
            self._entities[identity] = entity
            self._installations += 1
            if self._fleet is not None:
                self._fleet._changed(identity)
        except BaseException:
            self._failed = True
            raise

    def _retire_trajectory(
        self, identity: EntityIdentity, segment: TrajectorySegment, actual_end: float
    ) -> None:
        """Single retirement boundary. P2.1c can consume the original segment here."""
        if (
            self._entities[identity].current_trajectory is not segment
            or not segment.t0 <= actual_end <= segment.t_end
        ):
            raise SimulatorIntegrityError(
                "cannot retire a nonauthoritative or out-of-interval segment"
            )
        if self._production is not None:
            self._production._retire_motion(identity, segment, actual_end)
        if self._fleet is not None and identity[0] == ROBOT:
            self._fleet._retire_parking_motion(identity[1], segment, actual_end)
        if self._recorder is not None:
            self._recorder.record_trajectory(identity[1], identity[0], segment, actual_end)
        self._retirements += 1
