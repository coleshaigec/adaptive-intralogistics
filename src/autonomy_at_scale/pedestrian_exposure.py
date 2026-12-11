"""Offline continuous exposure to finite robot centreline segments."""

from collections.abc import Iterable
from math import hypot, sqrt

from autonomy_at_scale.trajectory import Position2D, TrajectorySegment

type Interval = tuple[float, float]


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    merged: list[Interval] = []
    for lo, hi in sorted(intervals):
        if merged and lo <= merged[-1][1]:
            start, last = merged[-1]
            merged[-1] = start, max(hi, last)
        else:
            merged.append((lo, hi))
    return merged


def _slab(value: float, rate: float, lo: float, hi: float, duration: float) -> Interval | None:
    if rate == 0:
        return (0, duration) if lo <= value <= hi else None
    a, b = sorted(((lo - value) / rate, (hi - value) / rate))
    a, b = max(0.0, a), min(duration, b)
    return (a, b) if a <= b else None


def _disk(
    x: float, y: float, vx: float, vy: float, radius: float, duration: float
) -> Interval | None:
    speed = hypot(vx, vy)
    if speed == 0:
        return (0, duration) if hypot(x, y) <= radius else None
    ux, uy = vx / speed, vy / speed
    perpendicular = abs(x * uy - y * ux)
    if perpendicular > radius:
        return None
    half = sqrt((radius - perpendicular) * (radius + perpendicular))
    along = -(x * ux + y * uy)
    lo, hi = max(0.0, (along - half) / speed), min(duration, (along + half) / speed)
    return (lo, hi) if lo <= hi else None


def segment_exposure(
    motion: TrajectorySegment,
    first: Position2D,
    last: Position2D,
    radius: float,
) -> list[Interval]:
    """Intersect realized motion with a segment capsule as a rectangle and two disks."""
    rx, ry = last[0] - first[0], last[1] - first[1]
    length = hypot(rx, ry)
    if length == 0:
        raise ValueError("crossing centreline must have positive length")
    ux, uy = rx / length, ry / length
    x, y = motion.x0[0] - first[0], motion.x0[1] - first[1]
    vx, vy = motion.velocity
    duration = motion.t_end - motion.t0
    along = _slab(x * ux + y * uy, vx * ux + vy * uy, 0, length, duration)
    across = _slab(x * uy - y * ux, vx * uy - vy * ux, -radius, radius, duration)
    intervals = []
    if along is not None and across is not None:
        lo, hi = max(along[0], across[0]), min(along[1], across[1])
        if lo <= hi:
            intervals.append((lo, hi))
    for dx, dy in ((x, y), (x - rx, y - ry)):
        overlap = _disk(dx, dy, vx, vy, radius, duration)
        if overlap is not None:
            intervals.append(overlap)
    return [
        (motion.t0 + lo, motion.t_end if hi == duration else motion.t0 + hi)
        for lo, hi in merge_intervals(intervals)
    ]
