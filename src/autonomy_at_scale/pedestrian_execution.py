"""Individual pedestrian PDMP on the authoritative physical event calendar."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from enum import StrEnum
from math import dist, isfinite
from typing import TYPE_CHECKING

from autonomy_at_scale.des import (
    PEDESTRIAN,
    WAYPOINT_TOLERANCE,
    DESEngine,
    EntityIdentity,
    EventKind,
    PedestrianDespawn,
    Precedence,
    ScriptedMotionChange,
    ScriptedRoute,
    ScriptedWait,
    SimulatorIntegrityError,
    TrajectoryCompletion,
)
from autonomy_at_scale.event_calendar import Event
from autonomy_at_scale.pedestrian_trips import Candidate, PedestrianTrips, TripStreams, Workforce
from autonomy_at_scale.random_streams import make_rng
from autonomy_at_scale.stochastic import sample_poisson_interarrival
from autonomy_at_scale.trajectory import Position2D, TrajectorySegment, position_at

if TYPE_CHECKING:
    from numpy.random import Generator

    from autonomy_at_scale.facility import Facility
    from autonomy_at_scale.facility_diagnostics import Route
    from autonomy_at_scale.pedestrian_trips import Trip
    from autonomy_at_scale.persistence import RunRecorder

from autonomy_at_scale.physical_diagnostics import DiagnosticMode


class Mode(StrEnum):
    WALKING = "walking"
    PAUSED = "paused"


class Behavior(StrEnum):
    REFRESH = "refresh"
    PAUSE = "pause"
    RESUME = "resume"


@dataclass(frozen=True, slots=True)
class WalkingParameters:
    minimum: float = 0.6
    mode: float = 1.3
    maximum: float = 2.0
    refresh_rate: float = 1 / 15
    pause_rate: float = 1 / 120
    resume_rate: float = 1 / 4

    def validate(self, maximum_admissible: float) -> None:
        if not 0 < self.minimum <= self.mode <= self.maximum <= maximum_admissible:
            raise ValueError("walking speed parameters must be ordered within facility bounds")
        rates = self.refresh_rate, self.pause_rate, self.resume_rate
        if any(not isfinite(rate) or rate < 0 for rate in rates) or not isfinite(sum(rates[:2])):
            raise ValueError("behavior rates must be finite and nonnegative")

    def speed(self, rng: Generator) -> float:
        if self.minimum == self.maximum:
            return self.minimum
        return float(rng.triangular(self.minimum, self.mode, self.maximum))

    def walking_event(self, rng: Generator) -> tuple[float, Behavior] | None:
        total = self.refresh_rate + self.pause_rate
        delay = sample_poisson_interarrival(rng, total)
        if delay is None:
            return None
        return (
            delay,
            Behavior.REFRESH if rng.random() < self.refresh_rate / total else Behavior.PAUSE,
        )

    def pause_duration(self, rng: Generator) -> float | None:
        return sample_poisson_interarrival(rng, self.resume_rate)


@dataclass(frozen=True, slots=True)
class TripRandomness:
    speed: Generator
    walking: Generator
    pause: Generator

    @classmethod
    def from_trip(cls, root: int, replication: tuple[int, ...], trip: int) -> TripRandomness:
        key = (*replication, trip)
        return cls(
            make_rng(root, "pedestrian.walking_speed", key),
            make_rng(root, "pedestrian.walking_behavior", key),
            make_rng(root, "pedestrian.pause_duration", key),
        )


@dataclass(frozen=True, slots=True)
class BehavioralEvent:
    entity_id: int
    token: int
    kind: Behavior


@dataclass(slots=True)
class _Pedestrian:
    trip: Trip
    route: Route
    rng: TripRandomness
    speed: float
    index: int = 0
    mode: Mode = Mode.WALKING
    token: int = 0
    pending: tuple[float, Behavior] | None = None


class PedestrianEngine(DESEngine):
    """Authoritative DES with opt-in stochastic walking trips."""

    def __init__(
        self,
        horizon: float,
        facility: Facility,
        *,
        root_seed: int,
        replication: tuple[int, ...] = (),
        walking: WalkingParameters = WalkingParameters(),
        recorder: RunRecorder | None = None,
        diagnostic_mode: DiagnosticMode = DiagnosticMode.RECORD,
    ) -> None:
        walking.validate(facility.physical.pedestrian_max_speed)
        super().__init__(
            0, horizon, facility=facility, recorder=recorder, diagnostic_mode=diagnostic_mode
        )
        self._walking = walking
        self._root_seed = root_seed
        self._replication = replication
        self._pedestrians: dict[int, _Pedestrian] = {}
        self._peak_behavior = 0
        self._trip_model: PedestrianTrips | None = None
        self.workforce: Workforce | None = None
        self._candidate_source: Iterator[Candidate] | None = None
        self._streams: TripStreams | None = None
        self._candidate_pending: Candidate | None = None
        self.candidates_processed = self.candidates_rejected = 0
        self.behavior_counts = dict.fromkeys(Behavior, 0)
        self.speed_samples = 0
        self._speed_sum = self._speed_sq = 0.0
        self._speed_min = float("inf")
        self._speed_max = 0.0
        self.pedestrian_installations = 0

    def attach_workforce(self, model: PedestrianTrips, workforce: Workforce) -> None:
        """Set the one candidate source before execution starts."""
        self._require_active()
        if self._started or self.workforce is not None or workforce.active:
            raise SimulatorIntegrityError("workforce must be attached once with no active trips")
        self._trip_model = model
        self.workforce = workforce
        self._streams = TripStreams.from_seed(self._root_seed, self._replication)
        self._candidate_source = model.iter_candidates(workforce.headcount, self._streams)
        self._workforce_observation("initial")
        self._schedule_candidate()

    def _schedule_candidate(self) -> None:
        if self._candidate_pending is not None:
            raise SimulatorIntegrityError("more than one pedestrian candidate pending")
        if self._candidate_source is None:
            return
        candidate = next(self._candidate_source, None)
        if candidate is None or candidate.time > self.horizon:
            self._candidate_source = None
            return
        self._schedule(
            candidate.time, Precedence.EXOGENOUS_PHYSICAL, EventKind.PEDESTRIAN_CANDIDATE, candidate
        )
        self._candidate_pending = candidate

    def _candidate(self, candidate: Candidate) -> None:
        model, workforce, streams = self._trip_model, self.workforce, self._streams
        if (
            model is None
            or workforce is None
            or streams is None
            or candidate is not self._candidate_pending
            or candidate.time != self.current_time
            or candidate.time >= model.schedule.end
        ):
            raise SimulatorIntegrityError("invalid stochastic pedestrian candidate")
        self._candidate_pending = None
        self.candidates_processed += 1
        trip = model.accept(workforce, candidate, streams)
        if trip is not None:
            identifier = self._begin_trip(trip, model.routes[trip.origin, trip.destination])
            self._workforce_observation("initiation", identifier, trip)
        else:
            self.candidates_rejected += 1
        self._schedule_candidate()

    def _workforce_observation(
        self,
        observation: str,
        identifier: int | None = None,
        trip: Trip | None = None,
    ) -> None:
        workforce = self.workforce
        if workforce is None:
            return
        if (
            len(workforce.active) != len(self._pedestrians)
            or sum(workforce.counts.values()) + len(workforce.active) != workforce.headcount
        ):
            raise SimulatorIntegrityError("pedestrian workforce conservation failed")
        if self._recorder is not None:
            self._recorder.record_workforce(
                {
                    "time": self.current_time,
                    "observation": observation,
                    "trip_id": trip.identifier if trip is not None else None,
                    "pedestrian_id": identifier,
                    "origin": trip.origin if trip is not None else None,
                    "destination": trip.destination if trip is not None else None,
                    "active": len(workforce.active),
                    **workforce.counts,
                }
            )

    def _finalize_artifacts(self) -> None:
        self._workforce_observation("horizon")
        super()._finalize_artifacts()

    @property
    def peak_behavioral_state(self) -> int:
        return self._peak_behavior

    @property
    def walking_speed_summary(self) -> dict[str, float | int | None]:
        count = self.speed_samples
        average = self._speed_sum / count if count else None
        return {
            "samples": count,
            "mean": average,
            "variance": (self._speed_sq - self._speed_sum**2 / count) / (count - 1)
            if count > 1
            else None,
            "minimum": self._speed_min if count else None,
            "maximum": self._speed_max if count else None,
        }

    def _trip_rng(self, trip: int) -> TripRandomness:
        return TripRandomness.from_trip(self._root_seed, self._replication, trip)

    def _speed(self, rng: TripRandomness) -> float:
        speed = self._walking.speed(rng.speed)
        self.speed_samples += 1
        self._speed_sum += speed
        self._speed_sq += speed * speed
        self._speed_min = min(self._speed_min, speed)
        self._speed_max = max(self._speed_max, speed)
        return speed

    def _begin_trip(self, trip: Trip, route: Route) -> int:
        graph, edges, _ = self._network(PEDESTRIAN)
        if (
            trip.time != self.current_time
            or not route.edges
            or route.edges[0].source != route.source
            or route.edges[-1].destination != route.destination
            or any(edges.get(edge.identifier) != edge for edge in route.edges)
            or any(
                first.destination != second.source
                for first, second in zip(route.edges, route.edges[1:], strict=False)
            )
        ):
            raise SimulatorIntegrityError("invalid stochastic pedestrian route")
        identifier = self._next_pedestrian_id
        rng = self._trip_rng(trip.identifier)
        state = _Pedestrian(trip, route, rng, self._speed(rng))
        self._walk(identifier, state, graph.vertices[route.source].position, 0)
        self._next_pedestrian_id += 1
        self._pedestrian_spawns += 1
        self._add_active_pedestrian()
        self._pedestrians[identifier] = state
        self._peak_behavior = max(self._peak_behavior, len(self._pedestrians))
        self._walking_deadline(identifier, state)
        return identifier

    def _walk(
        self, identifier: int, state: _Pedestrian, position: Position2D, generation: int
    ) -> None:
        graph, _, _ = self._network(PEDESTRIAN)
        edge = state.route.edges[state.index]
        x0, y0 = graph.vertices[edge.source].position
        x1, y1 = graph.vertices[edge.destination].position
        distance = dist(position, (x1, y1))
        end = self.current_time + distance / state.speed
        if not isfinite(end) or end <= self.current_time:
            raise SimulatorIntegrityError("pedestrian waypoint duration is not representable")
        speed_factor = state.speed / edge.length
        velocity = ((x1 - x0) * speed_factor, (y1 - y0) * speed_factor)
        self._install(
            (PEDESTRIAN, identifier),
            TrajectorySegment(
                self.current_time, position, velocity, min(end, self.horizon), generation
            ),
            complete_at_horizon=end == self.horizon,
        )
        self.pedestrian_installations += 1

    def _deadline(
        self,
        identifier: int,
        state: _Pedestrian,
        transition: tuple[float, Behavior] | None,
    ) -> None:
        state.token += 1
        state.pending = None
        if transition is not None:
            delay, kind = transition
            time = self.current_time + delay
            if not isfinite(time) or time <= self.current_time:
                raise SimulatorIntegrityError("pedestrian behavioral deadline is not representable")
            state.pending = time, kind
            if time <= self.horizon:
                self._schedule(
                    time,
                    Precedence.EXOGENOUS_PHYSICAL,
                    EventKind.PEDESTRIAN_BEHAVIOR,
                    BehavioralEvent(identifier, state.token, kind),
                )

    def _walking_deadline(self, identifier: int, state: _Pedestrian) -> None:
        self._deadline(identifier, state, self._walking.walking_event(state.rng.walking))

    def _behavior(self, payload: BehavioralEvent) -> None:
        identifier = payload.entity_id
        identity = PEDESTRIAN, identifier
        state = self._pedestrians[identifier]
        preceding = self._trajectory(identity)
        position = position_at(preceding, self.current_time)
        generation = preceding.generation + 1
        self.behavior_counts[payload.kind] += 1
        if payload.kind is Behavior.PAUSE:
            state.mode = Mode.PAUSED
            delay = self._walking.pause_duration(state.rng.pause)
            self._deadline(identifier, state, None if delay is None else (delay, Behavior.RESUME))
            stop = self.horizon if state.pending is None else min(state.pending[0], self.horizon)
            self._install(
                identity,
                TrajectorySegment(self.current_time, position, (0, 0), stop, generation),
                schedule_completion=False,
            )
            self.pedestrian_installations += 1
        else:
            state.mode = Mode.WALKING
            state.speed = self._speed(state.rng)
            self._walk(identifier, state, position, generation)
            self._walking_deadline(identifier, state)

    def _waypoint(self, identifier: int, state: _Pedestrian) -> None:
        segment = self._trajectory((PEDESTRIAN, identifier))
        if segment.t_end != self.current_time or state.mode is not Mode.WALKING:
            raise SimulatorIntegrityError("invalid stochastic pedestrian waypoint")
        graph, _, _ = self._network(PEDESTRIAN)
        target = graph.vertices[state.route.edges[state.index].destination].position
        if dist(position_at(segment, self.current_time), target) > WAYPOINT_TOLERANCE:
            raise SimulatorIntegrityError("pedestrian endpoint differs from canonical waypoint")
        if state.index + 1 == len(state.route.edges):
            self._despawn(PedestrianDespawn(identifier))
            del self._pedestrians[identifier]
            self._trip_completed(identifier, state.trip)
        else:
            state.index += 1
            self._walk(identifier, state, target, segment.generation + 1)

    def _trip_completed(self, identifier: int, trip: Trip) -> None:
        if self.workforce is not None:
            if self.workforce.active.get(trip.identifier) != trip:
                raise SimulatorIntegrityError(
                    "spatial arrival does not match the active workforce trip"
                )
            self.workforce.complete(trip.identifier)
            self._workforce_observation("completion", identifier, trip)

    def _is_stale(self, event: Event) -> bool:
        if event.kind == EventKind.PEDESTRIAN_BEHAVIOR:
            payload = event.payload
            if not isinstance(payload, BehavioralEvent):
                raise SimulatorIntegrityError("invalid pedestrian behavior payload")
            state = self._pedestrians.get(payload.entity_id)
            if state is None:
                if (
                    self._first_dynamic_pedestrian <= payload.entity_id < self._next_pedestrian_id
                    and (PEDESTRIAN, payload.entity_id) not in self._entities
                ):
                    return True
                raise SimulatorIntegrityError("behavior refers to an invalid pedestrian")
            return payload.token != state.token or state.pending != (event.time, payload.kind)
        return super()._is_stale(event)

    def _dispatch(self, event: Event) -> None:
        payload = event.payload
        if event.kind == EventKind.PEDESTRIAN_CANDIDATE and isinstance(payload, Candidate):
            self._candidate(payload)
            return
        if event.kind == EventKind.PEDESTRIAN_BEHAVIOR and isinstance(payload, BehavioralEvent):
            self._behavior(payload)
            return
        if isinstance(payload, TrajectoryCompletion) and payload.entity_kind == PEDESTRIAN:
            state = self._pedestrians.get(payload.entity_id)
            if state is not None:
                self._waypoint(payload.entity_id, state)
                return
        identity: EntityIdentity | None = None
        if isinstance(payload, (ScriptedRoute, ScriptedWait)):
            identity = payload.identity
        elif isinstance(payload, ScriptedMotionChange):
            identity = payload.entity_kind, payload.entity_id
        elif isinstance(payload, PedestrianDespawn):
            identity = PEDESTRIAN, payload.entity_id
        if identity is not None and identity[0] == PEDESTRIAN and identity[1] in self._pedestrians:
            raise SimulatorIntegrityError("scripted command cannot modify a stochastic pedestrian")
        super()._dispatch(event)
