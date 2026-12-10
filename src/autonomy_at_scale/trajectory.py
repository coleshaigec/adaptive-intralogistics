"""Immutable planar trajectory segments with closed validity intervals."""

from dataclasses import dataclass
from math import isfinite

type Position2D = tuple[float, float]


def _finite_pair(pair: Position2D) -> Position2D:
    if not isinstance(pair, tuple) or len(pair) != 2:
        raise TypeError("position and velocity must be two-component tuples")
    x, y = pair
    if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
        raise TypeError("position and velocity components must be numeric")
    try:
        x, y = float(x), float(y)
    except OverflowError as error:
        raise ValueError("position and velocity components must be finite") from error
    if not isfinite(x) or not isfinite(y):
        raise ValueError("position and velocity components must be finite")
    return x, y


def _timestamp(time: float) -> float:
    try:
        if isfinite(time):
            value = float(time)
            if value >= 0.0:
                return value
    except OverflowError as error:
        raise ValueError("timestamps must be finite and nonnegative") from error
    raise ValueError("timestamps must be finite and nonnegative")


@dataclass(frozen=True, slots=True)
class TrajectorySegment:
    """Constant velocity in m/s from x0 in metres, valid over [t0, t_end] in seconds."""

    t0: float
    x0: Position2D
    velocity: Position2D
    t_end: float
    generation: int

    def __post_init__(self) -> None:
        t0, t_end = _timestamp(self.t0), _timestamp(self.t_end)
        if t_end < t0:
            raise ValueError("terminal time precedes reference time")
        if not isinstance(self.generation, int) or isinstance(self.generation, bool):
            raise TypeError("generation must be an integer")
        generation = int.__int__(self.generation)
        if generation < 0:
            raise ValueError("generation must be nonnegative")
        object.__setattr__(self, "t0", t0)
        object.__setattr__(self, "t_end", t_end)
        object.__setattr__(self, "x0", _finite_pair(self.x0))
        object.__setattr__(self, "velocity", _finite_pair(self.velocity))
        object.__setattr__(self, "generation", generation)


def position_at(segment: TrajectorySegment, time: float) -> Position2D:
    """Evaluate the physical position at a valid absolute timestamp."""
    if not segment.t0 <= time <= segment.t_end:
        raise ValueError("query time is outside the segment's validity interval")
    elapsed = time - segment.t0
    x, y = segment.x0
    vx, vy = segment.velocity
    return x + vx * elapsed, y + vy * elapsed


def segment_duration(segment: TrajectorySegment) -> float:
    """Return the segment duration in seconds."""
    return segment.t_end - segment.t0


def segment_end_position(segment: TrajectorySegment) -> Position2D:
    """Evaluate the segment's terminal position."""
    return position_at(segment, segment.t_end)


def successor_segment(
    previous_segment: TrajectorySegment,
    transition_time: float,
    new_velocity: Position2D,
    new_end_time: float,
) -> TrajectorySegment:
    """Construct a continuous candidate successor with the next generation."""
    return TrajectorySegment(
        transition_time,
        position_at(previous_segment, transition_time),
        new_velocity,
        new_end_time,
        previous_segment.generation + 1,
    )
