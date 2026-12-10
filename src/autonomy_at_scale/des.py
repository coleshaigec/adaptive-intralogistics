"""Authoritative, sequential physical execution for scripted replications."""

from dataclasses import dataclass
from enum import IntEnum
from math import isfinite
from numbers import Integral

from autonomy_at_scale.event_calendar import Event, EventCalendar
from autonomy_at_scale.trajectory import (
    Position2D,
    TrajectorySegment,
    position_at,
    successor_segment,
)

# Match the artifact identity convention without loading the persistence backend.
ROBOT = 0
PEDESTRIAN = 1


class SimulatorIntegrityError(RuntimeError):
    """An invalid execution or violation of an authoritative engine invariant."""


class EventKind(IntEnum):
    TRAJECTORY_COMPLETION = 0
    SCRIPTED_MOTION_CHANGE = 1


class Precedence(IntEnum):
    PHYSICAL_SAFETY = 0
    MOTION_COMPLETION = 10
    EXOGENOUS_PHYSICAL = 20
    OPERATIONAL_RESOURCE = 30
    INFORMATION_DELIVERY = 40
    PLANNING_DISPATCH = 50


type EntityIdentity = tuple[int, int]


@dataclass(frozen=True, slots=True)
class PhysicalEntity:
    entity_kind: int
    entity_id: int
    current_trajectory: TrajectorySegment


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

    def __init__(
        self, start_time: float, horizon: float, *, same_timestamp_limit: int = 100_000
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

    def peek_event(self) -> Event:
        """Inspect the next resident event. Raise IndexError if the heap is empty."""
        return self._calendar.peek()

    def inspect_entity(self, entity_kind: int, entity_id: int) -> PhysicalEntity:
        """Return an immutable diagnostic record of the current installed segment."""
        return self._entities[_identity(entity_kind, entity_id)]

    def position_of(self, entity_kind: int, entity_id: int) -> Position2D:
        """Evaluate an entity at the authoritative clock using the installed segment."""
        return position_at(
            self.inspect_entity(entity_kind, entity_id).current_trajectory, self._current_time
        )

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
        precedence = (
            Precedence.EXOGENOUS_PHYSICAL
            if identity[0] == PEDESTRIAN
            else Precedence.PLANNING_DISPATCH
        )
        return self._schedule(
            time,
            precedence,
            EventKind.SCRIPTED_MOTION_CHANGE,
            ScriptedMotionChange(*identity, velocity, end),
        )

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

    def step(self) -> Event | None:
        """Process one valid event, or reach the horizon and return None.

        Obsolete events are skipped without advancing the clock. Calling after
        normal termination or an execution failure raises SimulatorIntegrityError.
        """
        self._require_active()
        if self._executing:
            raise SimulatorIntegrityError("nested event execution")
        self._started = True
        self._executing = True
        try:
            while self._calendar and self._calendar.peek().time <= self._horizon:
                event = self._calendar.pop()
                if self._is_stale(event):
                    self._stale_events += 1
                    continue
                self._advance_to(event.time)
                if self._precedence is not None and event.precedence < self._precedence:
                    raise SimulatorIntegrityError("calendar re-entered an earlier precedence phase")
                if self._timestamp_events >= self._same_timestamp_limit:
                    raise SimulatorIntegrityError(
                        f"same-timestamp event limit {self._same_timestamp_limit} reached at "
                        f"time {self._current_time} after {self._timestamp_events} valid events"
                    )
                self._precedence = event.precedence
                self._dispatch(event)
                self._timestamp_events += 1
                self._valid_events += 1
                return event
            self._advance_to(self._horizon)
            self._finalized = True
            return None
        except BaseException:
            self._failed = True
            raise
        finally:
            self._executing = False

    def run(self) -> None:
        """Process eligible events to normal inclusive-horizon termination."""
        while self.step() is not None:
            pass

    def _is_stale(self, event: Event) -> bool:
        if event.kind != EventKind.TRAJECTORY_COMPLETION:
            return False
        payload = event.payload
        if not isinstance(payload, TrajectoryCompletion):
            raise SimulatorIntegrityError("invalid completion payload")
        entity = self._entities.get((payload.entity_kind, payload.entity_id))
        if entity is None:
            raise SimulatorIntegrityError("completion references an unregistered entity")
        return payload.expected_generation != entity.current_trajectory.generation

    def _dispatch(self, event: Event) -> None:
        payload = event.payload
        if event.kind == EventKind.TRAJECTORY_COMPLETION and isinstance(
            payload, TrajectoryCompletion
        ):
            identity = (payload.entity_kind, payload.entity_id)
            preceding = self._entities[identity].current_trajectory
            if preceding.t_end != self._current_time:
                raise SimulatorIntegrityError(
                    "live completion does not match installed segment end"
                )
            self._install(identity, self._stationary_successor(preceding))
        elif event.kind == EventKind.SCRIPTED_MOTION_CHANGE and isinstance(
            payload, ScriptedMotionChange
        ):
            self._replace_motion(
                (payload.entity_kind, payload.entity_id), payload.new_velocity, payload.new_end_time
            )
        else:
            raise SimulatorIntegrityError(f"unsupported domain event kind or payload: {event.kind}")

    def _stationary_successor(self, segment: TrajectorySegment) -> TrajectorySegment:
        return successor_segment(segment, self._current_time, (0.0, 0.0), self._horizon)

    def _replace_motion(
        self, identity: EntityIdentity, velocity: Position2D, end_time: float
    ) -> None:
        preceding = self._entities[identity].current_trajectory
        candidate = successor_segment(preceding, self._current_time, velocity, end_time)
        if candidate.t_end > self._horizon:
            raise ValueError("candidate segment exceeds the horizon")
        if candidate.t_end == self._current_time < self._horizon:
            fallback = self._stationary_successor(candidate)
            self._install(identity, candidate, complete_synchronously=True)
            self._install(identity, fallback)
        else:
            self._install(identity, candidate)

    def _install(
        self,
        identity: EntityIdentity,
        segment: TrajectorySegment,
        *,
        complete_synchronously: bool = False,
    ) -> None:
        if not segment.t0 <= self._current_time <= segment.t_end <= self._horizon:
            raise SimulatorIntegrityError("cannot install a segment outside the clock domain")
        entity = PhysicalEntity(*identity, segment)
        try:
            if segment.t_end < self._horizon and not complete_synchronously:
                self._schedule(
                    segment.t_end,
                    Precedence.MOTION_COMPLETION,
                    EventKind.TRAJECTORY_COMPLETION,
                    TrajectoryCompletion(*identity, segment.generation),
                )
            self._entities[identity] = entity
            self._installations += 1
        except BaseException:
            self._failed = True
            raise
