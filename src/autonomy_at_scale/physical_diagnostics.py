"""Observational separation and scripted passage diagnostics over realized motion."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum, StrEnum
from itertools import chain, combinations, product
from math import sqrt
from typing import TYPE_CHECKING

from autonomy_at_scale.collision import first_contact_time, minimum_separation
from autonomy_at_scale.trajectory import TrajectorySegment, position_at

if TYPE_CHECKING:
    from collections.abc import Mapping

    from autonomy_at_scale.des import EntityIdentity, PhysicalEntity
    from autonomy_at_scale.facility import NarrowPassage, PhysicalParameters
    from autonomy_at_scale.persistence import RunRecorder


class DiagnosticMode(StrEnum):
    OFF = "off"
    RECORD = "record"
    STRICT = "strict"


class PhysicalViolationError(RuntimeError):
    def __init__(self, category: str, onset: float, boundary: float) -> None:
        self.category = category
        self.contact_time = onset
        self.detection_boundary = boundary
        super().__init__(f"{category} onset at {onset}, detected at boundary {boundary}")


class TerminationReason(IntEnum):
    SEPARATED = 0
    EXTERNAL_REMOVAL = 1
    HORIZON = 2


@dataclass(frozen=True, slots=True)
class DiagnosticSummary:
    robot_robot_contact_episodes: int = 0
    robot_pedestrian_contact_episodes: int = 0
    total_contact_pair_seconds: float = 0
    passage_violation_episodes: int = 0
    total_passage_violation_seconds: float = 0
    maximum_observed_passage_occupancy: int = 0
    diagnostic_pair_queries: int = 0
    diagnostic_intervals_checked: int = 0
    peak_active_contact_episodes: int = 0
    episodes_with_stationary_robot: int = 0
    episodes_with_moving_robot: int = 0


@dataclass(slots=True)
class _Contact:
    onset: float
    minimum_squared: float
    stationary_robot: bool = False
    moving_robot: bool = False


@dataclass(slots=True)
class _PassageEpisode:
    onset: float
    peak: int


type Pair = tuple[EntityIdentity, EntityIdentity]


def _portion(segment: TrajectorySegment, start: float, end: float) -> TrajectorySegment:
    if not segment.t0 <= start <= end <= segment.t_end:
        raise ValueError("diagnostic interval extends outside physical validity")
    return TrajectorySegment(start, position_at(segment, start), segment.velocity, end, 0)


def _reverse(segment: TrajectorySegment, end: float, duration: float) -> TrajectorySegment:
    vx, vy = segment.velocity
    return TrajectorySegment(0, position_at(segment, end), (-vx, -vy), duration, 0)


def _contact_interval(
    a: TrajectorySegment, b: TrajectorySegment, start: float, end: float, threshold: float
) -> tuple[float, float, float, bool] | None:
    left, right = _portion(a, start, end), _portion(b, start, end)
    first = first_contact_time(left, right, threshold)
    if first is None:
        return None
    minimum = minimum_separation(left, right)
    assert minimum is not None
    squared, minimizer = minimum
    at_end_a, at_end_b = _portion(a, end, end), _portion(b, end, end)
    at_end = first_contact_time(at_end_a, at_end_b, threshold) is not None
    if at_end:
        return first, end, squared, True
    if squared == threshold * threshold:
        return minimizer, minimizer, squared, False
    reverse = first_contact_time(
        _reverse(a, end, end - start), _reverse(b, end, end - start), threshold
    )
    if reverse is not None:
        return first, max(first, min(end, end - reverse)), squared, False

    # Convex squared separation is nondecreasing after its minimizer.
    # Preserve the forward-detected episode when reversal rounds away the root.
    inside, outside = max(first, minimizer), end
    for _ in range(64):
        middle = inside + (outside - inside) / 2
        if middle in (inside, outside):
            break
        if (
            first_contact_time(_portion(a, middle, middle), _portion(b, middle, middle), threshold)
            is None
        ):
            outside = middle
        else:
            inside = middle
    return first, inside, squared, False


class PhysicalMonitor:
    """Owns active diagnostics and counters. The engine supplies each boundary."""

    def __init__(
        self,
        mode: DiagnosticMode,
        physical: PhysicalParameters,
        passage: NarrowPassage | None,
        recorder: RunRecorder | None,
    ) -> None:
        self.mode = mode
        self._physical = physical
        self._passage = passage
        self._recorder = recorder
        self._active: dict[Pair, _Contact] = {}
        self._stationary = self._moving = 0
        self._passage_episode: _PassageEpisode | None = None
        self._interrupted: set[EntityIdentity] = set()
        self._rr = self._rp = self._passages = self._peak_occupancy = 0
        self._queries = self._intervals = self._peak_active = 0
        self._contact_seconds = self._passage_seconds = 0.0

    @property
    def summary(self) -> DiagnosticSummary:
        return DiagnosticSummary(
            self._rr,
            self._rp,
            self._contact_seconds,
            self._passages,
            self._passage_seconds,
            self._peak_occupancy,
            self._queries,
            self._intervals,
            self._peak_active,
            self._stationary,
            self._moving,
        )

    def _threshold(self, pair: Pair) -> float:
        return (
            self._physical.robot_separation
            if pair[1][0] == 0
            else self._physical.pedestrian_separation
        )

    def _close(self, pair: Pair, end: float, reason: TerminationReason) -> None:
        episode = self._active.pop(pair)
        duration = end - episode.onset
        self._contact_seconds += duration
        self._stationary += int(episode.stationary_robot)
        self._moving += int(episode.moving_robot)
        if self._recorder is not None:
            a, b = pair
            self._recorder.record_contact_episode(
                dict(
                    entity_a_kind=a[0],
                    entity_a_id=a[1],
                    entity_b_kind=b[0],
                    entity_b_id=b[1],
                    t_start=episode.onset,
                    t_end=end,
                    duration=duration,
                    min_separation=sqrt(episode.minimum_squared),
                    required_separation=self._threshold(pair),
                    termination_reason=int(reason),
                )
            )

            motion = (
                "mixed"
                if episode.stationary_robot and episode.moving_robot
                else "stationary"
                if episode.stationary_robot
                else "moving"
            )
            self._recorder.record_execution(
                {
                    "time": end,
                    "outcome": "robot_robot_contact" if b[0] == 0 else "robot_pedestrian_contact",
                    "robot": a[1],
                    "commitment": None,
                    "edge": None,
                    "reason": motion,
                }
            )

    def observe_contacts(
        self, start: float, end: float, entities: Mapping[EntityIdentity, PhysicalEntity]
    ) -> None:
        if end > start:
            self._intervals += 1
        external = {
            identity: segment
            for identity, entity in entities.items()
            if (segment := entity.current_trajectory) is not None
        }
        for pair in tuple(self._active):
            if pair[0] not in external or pair[1] not in external:
                self._close(pair, start, TerminationReason.EXTERNAL_REMOVAL)
        robots = sorted(identity for identity in external if identity[0] == 0)
        pedestrians = sorted(identity for identity in external if identity[0] == 1)
        pairs = combinations(robots, 2)
        earliest = None
        for pair in chain(pairs, product(robots, pedestrians)):
            self._queries += 1
            contact = _contact_interval(
                external[pair[0]], external[pair[1]], start, end, self._threshold(pair)
            )
            if contact is None:
                if pair in self._active:
                    self._close(pair, start, TerminationReason.SEPARATED)
                continue
            first, last, squared, at_end = contact
            episode = self._active.get(pair)
            if episode is not None and first > start:
                self._close(pair, start, TerminationReason.SEPARATED)
                episode = None
            if episode is None:
                if pair[1][0] == 0:
                    self._rr += 1
                else:
                    self._rp += 1
                episode = _Contact(first, squared)
                self._active[pair] = episode
                self._peak_active = max(self._peak_active, len(self._active))
                earliest = first if earliest is None else min(earliest, first)
            else:
                episode.minimum_squared = min(episode.minimum_squared, squared)
            for identity in pair:
                if identity[0] == 0:
                    if external[identity].velocity == (0, 0):
                        episode.stationary_robot = True
                    else:
                        episode.moving_robot = True
            if not at_end:
                self._close(pair, last, TerminationReason.SEPARATED)
        if earliest is not None and self.mode is DiagnosticMode.STRICT:
            raise PhysicalViolationError("separation violation", earliest, end)

    def track_passage(self, routed: set[EntityIdentity]) -> None:
        self._interrupted.update(routed)

    def _passage_state(self, time: float, occupancy: int, boundary: float) -> None:
        assert self._passage is not None
        self._peak_occupancy = max(self._peak_occupancy, occupancy)
        if occupancy > self._passage.capacity:
            if self._passage_episode is None:
                self._passage_episode = _PassageEpisode(time, occupancy)
                self._passages += 1
                if self.mode is DiagnosticMode.STRICT:
                    raise PhysicalViolationError("passage occupancy violation", time, boundary)
            else:
                self._passage_episode.peak = max(self._passage_episode.peak, occupancy)
        else:
            self._close_passage(time, False)

    def observe_passage(
        self,
        start: float,
        end: float,
        entities: Mapping[EntityIdentity, PhysicalEntity],
        routed: set[EntityIdentity],
        other_routes: set[EntityIdentity],
    ) -> None:
        if self._passage is None:
            return
        from shapely.geometry import LineString, Point

        region = self._passage.region
        occupancy = len(routed)
        exits: dict[float, int] = {}
        for identity in self._interrupted - routed:
            segment = entities[identity].current_trajectory if identity in entities else None
            if segment is None or identity in other_routes:
                self._interrupted.remove(identity)
                continue
            position = position_at(segment, start)
            if not region.contains(Point(position)):
                self._interrupted.remove(identity)
                continue
            occupancy += 1
            target = position_at(segment, end)
            if not region.contains(Point(target)):
                line = LineString((position, target))
                intersection = region.intersection(line)
                leave = start + (end - start) * (intersection.length / line.length)
                leave = min(end, max(start, leave))
                exits[leave] = exits.get(leave, 0) + 1
                self._interrupted.remove(identity)
        self._passage_state(start, occupancy, end)
        for leave, departing in sorted(exits.items()):
            occupancy -= departing
            self._passage_state(leave, occupancy, end)

    def _close_passage(self, end: float, censored: bool) -> None:
        episode = self._passage_episode
        if episode is None:
            return
        assert self._passage is not None
        duration = end - episode.onset
        self._passage_seconds += duration
        if self._recorder is not None:
            self._recorder.record_passage_violation(
                dict(
                    resource_id=self._passage.identifier,
                    t_start=episode.onset,
                    t_end=end,
                    duration=duration,
                    peak_occupancy=episode.peak,
                    horizon_censored=censored,
                )
            )
        self._passage_episode = None

    def finish(self, horizon: float) -> None:
        for pair in tuple(self._active):
            self._close(pair, horizon, TerminationReason.HORIZON)
        self._close_passage(horizon, True)
        self._interrupted.clear()
