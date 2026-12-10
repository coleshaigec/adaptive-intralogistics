"""Analytical moving-disk contact on the common validity interval."""

from math import frexp, hypot, isfinite, ldexp, sqrt

from autonomy_at_scale.trajectory import TrajectorySegment, position_at


def _relative_motion(
    segment_a: TrajectorySegment, segment_b: TrajectorySegment
) -> tuple[float, float, float, float, float, float] | None:
    start = max(segment_a.t0, segment_b.t0)
    end = min(segment_a.t_end, segment_b.t_end)
    if end < start:
        return None
    ax, ay = position_at(segment_a, start)
    bx, by = position_at(segment_b, start)
    avx, avy = segment_a.velocity
    bvx, bvy = segment_b.velocity
    return start, end, ax - bx, ay - by, avx - bvx, avy - bvy


def _velocity_scale(vx: float, vy: float) -> float:
    largest = max(abs(vx), abs(vy))
    if largest == 0.0:
        return 0.0
    # Power-of-two scaling preserves significands and avoids squaring tiny speeds.
    _, exponent = frexp(largest)
    return ldexp(1.0, exponent - 1)


def _closest(
    x: float, y: float, vx: float, vy: float, duration: float
) -> tuple[float, float, float]:
    """Return squared separation, elapsed time, and normalized dot at the minimum."""
    speed = _velocity_scale(vx, vy)
    if speed == 0.0 or duration == 0.0:
        return x * x + y * y, 0.0, 0.0
    ux, uy = vx / speed, vy / speed
    dot = x * ux + y * uy
    if dot >= 0.0:
        return x * x + y * y, 0.0, dot
    direction_squared = ux * ux + uy * uy
    elapsed = (-dot / direction_squared) / speed
    if elapsed < duration:
        # Perpendicular distance is independent of rounding the minimizer time.
        cross = x * uy - y * ux
        return (cross * cross) / direction_squared, elapsed, 0.0
    dx, dy = x + vx * duration, y + vy * duration
    return dx * dx + dy * dy, duration, dx * ux + dy * uy


def _threshold_squared(threshold: float) -> float:
    try:
        value = float(threshold)
    except OverflowError as error:
        raise ValueError("separation threshold must be finite and nonnegative") from error
    if not isfinite(value) or value < 0.0:
        raise ValueError("separation threshold must be finite and nonnegative")
    return value * value


def minimum_separation(
    segment_a: TrajectorySegment, segment_b: TrajectorySegment
) -> tuple[float, float] | None:
    """Return (minimum squared centre separation, earliest absolute minimizer)."""
    motion = _relative_motion(segment_a, segment_b)
    if motion is None:
        return None
    start, end, x, y, vx, vy = motion
    duration = end - start
    distance_squared, elapsed, _ = _closest(x, y, vx, vy, duration)
    return distance_squared, end if elapsed == duration else min(end, start + elapsed)


def has_contact(
    segment_a: TrajectorySegment, segment_b: TrajectorySegment, separation_threshold: float
) -> bool:
    """Test whether centre separation reaches the threshold on the closed interval."""
    threshold_squared = _threshold_squared(separation_threshold)
    motion = _relative_motion(segment_a, segment_b)
    if motion is None:
        return False
    start, end, x, y, vx, vy = motion
    distance_squared, _, _ = _closest(x, y, vx, vy, end - start)
    return distance_squared <= threshold_squared


def first_contact_time(
    segment_a: TrajectorySegment, segment_b: TrajectorySegment, separation_threshold: float
) -> float | None:
    """Return the earliest absolute contact time, if any."""
    threshold_squared = _threshold_squared(separation_threshold)
    motion = _relative_motion(segment_a, segment_b)
    if motion is None:
        return None
    start, end, x, y, vx, vy = motion
    initial_squared = x * x + y * y
    if initial_squared <= threshold_squared:
        return start

    duration = end - start
    minimum_squared, elapsed, min_dot = _closest(x, y, vx, vy, duration)
    if minimum_squared > threshold_squared:
        return None
    minimum_time = end if elapsed == duration else min(end, start + elapsed)
    if minimum_squared == threshold_squared:
        return minimum_time

    # Use speed-scaled time so even very small relative velocities remain distinct.
    speed = _velocity_scale(vx, vy)
    ux, uy = vx / speed, vy / speed
    half_b = x * ux + y * uy
    # The half-discriminant's square root can be evaluated at any point on the
    # line. Evaluating at the clipped minimum avoids subtracting large squares.
    root = hypot(min_dot, sqrt(threshold_squared - minimum_squared) * hypot(ux, uy))
    # Rationalize the entering root to avoid subtracting nearly equal terms.
    entry = ((initial_squared - threshold_squared) / (root - half_b)) / speed
    return min(minimum_time, start + entry)
