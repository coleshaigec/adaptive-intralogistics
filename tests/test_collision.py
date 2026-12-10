from dataclasses import replace
from math import sqrt, ulp

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from scipy.optimize import minimize_scalar

from autonomy_at_scale.collision import first_contact_time, has_contact, minimum_separation
from autonomy_at_scale.trajectory import Position2D, TrajectorySegment, position_at


def segment(
    position: Position2D, velocity: Position2D = (0, 0), *, start: float = 0, end: float = 10
) -> TrajectorySegment:
    return TrajectorySegment(start, position, velocity, end, 0)


def test_p1_2_t07_head_on() -> None:
    a, b = segment((0, 0), (1, 0)), segment((10, 0), (-1, 0))
    assert minimum_separation(a, b) == (0, 5)
    assert first_contact_time(a, b, 2) == 4
    assert has_contact(a, b, 2)


def test_p1_2_t08_perpendicular_crossing() -> None:
    a, b = segment((-5, 0), (1, 0)), segment((0, -5), (0, 1))
    assert minimum_separation(a, b) == (0, 5)
    # sqrt(2) and the evaluated quadratic involve several rounded operations.
    assert first_contact_time(a, b, sqrt(2)) == pytest.approx(4, rel=0, abs=4 * ulp(4))
    assert has_contact(a, b, sqrt(2))


@pytest.mark.parametrize(
    ("position", "velocity", "squared", "contact"),
    [
        ((3, 0), (1, 2), 9, None),
        ((1, 0), (1, 2), 1, 0),
        ((3, 4), (0, 0), 25, None),
        ((0, 0), (0, 0), 0, 0),
    ],
)
def test_p1_2_t09_constant_separation(
    position: Position2D, velocity: Position2D, squared: int, contact: int | None
) -> None:
    a, b = segment((0, 0), velocity), segment(position, velocity)
    assert minimum_separation(a, b) == (squared, 0)
    assert first_contact_time(a, b, 2) == contact
    assert has_contact(a, b, 2) is (contact is not None)


def test_p1_2_t10_moving_vs_stationary() -> None:
    a, b = segment((-5, 0), (1, 0)), segment((0, 0))
    for first, second in ((a, b), (b, a)):
        assert minimum_separation(first, second) == (0, 5)
        assert first_contact_time(first, second, 1) == 4
        assert has_contact(first, second, 1)


@pytest.mark.parametrize("initial", [0.5, 1])
def test_p1_2_t11_initial_contact_and_separating(initial: float) -> None:
    a, b = segment((0, 0)), segment((initial, 0), (1, 0))
    assert minimum_separation(a, b) == (initial * initial, 0)
    assert first_contact_time(a, b, 1) == 0
    assert has_contact(a, b, 1)


def test_p1_2_t12_tangency_and_near_miss() -> None:
    a, b = segment((-5, 1), (1, 0)), segment((0, 0))
    assert minimum_separation(a, b) == (1, 5)
    assert has_contact(a, b, 1)
    assert first_contact_time(a, b, 1) == 5
    near_miss = replace(a, x0=(-5, 1 + 1e-6))
    closest = minimum_separation(near_miss, b)
    assert closest is not None and closest[0] > 1
    assert not has_contact(near_miss, b, 1)
    assert first_contact_time(near_miss, b, 1) is None
    y = 1 - 1e-6
    near_contact = replace(a, x0=(-5, y))
    assert has_contact(near_contact, b, 1)
    expected = 5 - sqrt(1 - y * y)
    assert first_contact_time(near_contact, b, 1) == pytest.approx(expected, rel=0, abs=4 * ulp(5))


def test_p1_2_t13_terminal_endpoint() -> None:
    a, b = segment((0, 0), (1, 0), end=4), segment((5, 0))
    assert first_contact_time(a, b, 1) == 4
    assert has_contact(a, b, 1)
    assert minimum_separation(a, b) == (1, 4)
    shorter = replace(a, t_end=3.999)
    assert first_contact_time(shorter, b, 1) is None
    assert not has_contact(shorter, b, 1)


def test_p1_2_t14_disjoint_and_single_instant() -> None:
    a, b = segment((0, 0), end=2), segment((0, 0), start=3, end=5)
    assert minimum_separation(a, b) is None
    assert first_contact_time(a, b, 1) is None
    assert not has_contact(a, b, 1)
    b = replace(b, t0=2)
    assert minimum_separation(a, b) == (0, 2)
    assert first_contact_time(a, b, 1) == 2
    assert has_contact(a, b, 1)
    b = replace(b, x0=(3, 0))
    assert minimum_separation(a, b) == (9, 2)
    assert first_contact_time(a, b, 1) is None
    assert not has_contact(a, b, 1)


def test_p1_2_t15_asynchronous_reference_times() -> None:
    a = segment((0, 0), (1, 0), start=2, end=10)
    b = segment((10, 0), (-1, 0), start=5, end=12)
    assert (max(a.t0, b.t0), min(a.t_end, b.t_end)) == (5, 10)
    assert position_at(a, 5) == (3, 0)
    assert minimum_separation(a, b) == (0, 8.5)
    assert first_contact_time(a, b, 1) == 8
    assert has_contact(a, b, 1)


def test_p1_2_t16_small_velocity_long_interval() -> None:
    a = segment((0, 0), (1e-6, 0), end=2e6)
    b = segment((2, 0), end=2e6)
    closest = minimum_separation(a, b)
    assert closest is not None
    assert closest[0] == pytest.approx(0, abs=(4 * ulp(2)) ** 2)
    assert closest[1] == pytest.approx(2e6, rel=1e-15)
    assert first_contact_time(a, b, 0.5) == pytest.approx(1.5e6, rel=1e-15)
    assert has_contact(a, b, 0.5)


def test_p1_2_t17_stable_near_contact_root() -> None:
    a, b = segment((0, 0)), segment((1 + 2**-30, 0), (-1, 0))
    assert has_contact(a, b, 1)
    contact = first_contact_time(a, b, 1)
    assert contact is not None and contact > 0
    assert contact == pytest.approx(2**-30, rel=1e-6, abs=0)


@pytest.mark.parametrize(
    ("velocity", "end", "target", "target_end", "closest"),
    [((1, 0), 3, 10, 20, (49, 3)), ((-1, 0), 10, 5, 10, (25, 0))],
)
def test_p1_2_t18_roots_outside_interval(
    velocity: Position2D, end: int, target: int, target_end: int, closest: tuple[int, int]
) -> None:
    a, b = segment((0, 0), velocity, end=end), segment((target, 0), end=target_end)
    assert first_contact_time(a, b, 1) is None
    assert not has_contact(a, b, 1)
    assert minimum_separation(a, b) == closest


def test_p1_2_t19_threshold_validation_and_zero_threshold() -> None:
    a, b = segment((0, 0), (1, 0)), segment((5, 0))
    for threshold in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            has_contact(a, b, threshold)
        with pytest.raises(ValueError):
            first_contact_time(a, b, threshold)
    assert has_contact(a, b, 0)
    assert first_contact_time(a, b, 0) == 5


@settings(derandomize=True, max_examples=200)
@given(
    distance=st.floats(min_value=2, max_value=100),
    speed=st.floats(min_value=0.1, max_value=10),
    threshold=st.floats(min_value=0.1, max_value=1),
    factor=st.floats(min_value=0.25, max_value=2),
)
def test_p1_2_t20_analytical_collinear_reference(
    distance: float, speed: float, threshold: float, factor: float
) -> None:
    expected = (distance - threshold) / speed
    # Generate horizons at least 10% away from the contact boundary.
    end = expected * (0.9 * factor if factor < 1 else 1.1 * factor)
    a = segment((0, 0), (speed, 0), end=end)
    b = segment((distance, 0), end=end)
    for first, second in ((a, b), (b, a)):
        actual = first_contact_time(first, second, threshold)
        assert has_contact(first, second, threshold) is (actual is not None)
        if factor < 1:
            assert actual is None
        else:
            # Moderate collinear fixtures are well conditioned. Allow rounding
            # in the squared quantities and subsequent root calculation.
            assert actual == pytest.approx(expected, rel=2e-14, abs=0)


coordinates = st.integers(-40, 40).map(lambda value: value / 4)
velocities = st.integers(-12, 12).map(lambda value: value / 4)
times = st.integers(0, 24).map(lambda value: value / 4)
durations = st.integers(1, 24).map(lambda value: value / 4)
thresholds = st.integers(0, 48).map(lambda value: value / 4)
moderate_segments = st.builds(
    lambda start, position, velocity, duration: segment(
        position, velocity, start=start, end=start + duration
    ),
    times,
    st.tuples(coordinates, coordinates),
    st.tuples(velocities, velocities),
    durations,
)


def squared_distance(a: TrajectorySegment, b: TrajectorySegment, time: float) -> float:
    ax = a.x0[0] + a.velocity[0] * (time - a.t0)
    ay = a.x0[1] + a.velocity[1] * (time - a.t0)
    bx = b.x0[0] + b.velocity[0] * (time - b.t0)
    by = b.x0[1] + b.velocity[1] * (time - b.t0)
    return (ax - bx) ** 2 + (ay - by) ** 2


def reference_minimum(a: TrajectorySegment, b: TrajectorySegment) -> float | None:
    start, end = max(a.t0, b.t0), min(a.t_end, b.t_end)
    if start > end:
        return None
    if start == end:
        return squared_distance(a, b, start)
    result = minimize_scalar(
        lambda t: squared_distance(a, b, t),
        bounds=(start, end),
        method="bounded",
        options={"xatol": 1e-12},
    )
    assert result.success
    return min(float(result.fun), squared_distance(a, b, start), squared_distance(a, b, end))


def assert_reference_minimum(a: TrajectorySegment, b: TrajectorySegment) -> float | None:
    result = minimum_separation(a, b)
    reference = reference_minimum(a, b)
    if reference is None:
        assert result is None
        return None
    assert result is not None
    squared, time = result
    assert max(a.t0, b.t0) <= time <= min(a.t_end, b.t_end)
    # The bounded optimizer stops at a time error of order sqrt(eps) * |t|.
    # Interior distance error is quadratic in time error. Evaluate endpoints exactly.
    assert squared == pytest.approx(reference, rel=2e-13, abs=2e-11)
    assert squared == pytest.approx(squared_distance(a, b, time), rel=0, abs=2e-12)
    return reference


@settings(derandomize=True, max_examples=250)
@given(
    a=moderate_segments,
    b=moderate_segments,
    threshold=thresholds,
    offset=st.tuples(coordinates, coordinates),
    added=st.tuples(velocities, velocities),
    clock_shift=times,
)
@example(
    a=segment((0, 0), (1, 0), start=2),
    b=segment((10, 0), (-1, 0), start=5),
    threshold=1,
    offset=(3.25, -4.75),
    added=(-0.25, 1.5),
    clock_shift=1.25,
)
def test_p1_2_t21_geometric_invariance(
    a: TrajectorySegment,
    b: TrajectorySegment,
    threshold: float,
    offset: Position2D,
    added: Position2D,
    clock_shift: float,
) -> None:
    def translated(item: TrajectorySegment) -> TrajectorySegment:
        return replace(item, x0=(item.x0[0] + offset[0], item.x0[1] + offset[1]))

    def boosted(item: TrajectorySegment) -> TrajectorySegment:
        reference = 1.25
        elapsed = item.t0 - reference
        return replace(
            item,
            x0=(item.x0[0] + added[0] * elapsed, item.x0[1] + added[1] * elapsed),
            velocity=(item.velocity[0] + added[0], item.velocity[1] + added[1]),
        )

    def shifted(item: TrajectorySegment) -> TrajectorySegment:
        return replace(item, t0=item.t0 + clock_shift, t_end=item.t_end + clock_shift)

    expected = minimum_separation(a, b)
    reference = reference_minimum(a, b)
    contact = first_contact_time(a, b, threshold)
    touches = has_contact(a, b, threshold)
    for first, second, change in [
        (b, a, 0),
        (translated(a), translated(b), 0),
        (boosted(a), boosted(b), 0),
        (shifted(a), shifted(b), clock_shift),
    ]:
        actual = minimum_separation(first, second)
        if expected is None:
            assert actual is None
        else:
            assert actual is not None
            assert actual[0] == pytest.approx(expected[0], rel=0, abs=2e-12)
        # Exclude only classification and root comparisons in the optimizer's boundary band.
        if reference is not None and abs(reference - threshold**2) <= 2e-11:
            continue
        assert has_contact(first, second, threshold) is touches
        shifted_contact = first_contact_time(first, second, threshold)
        if contact is None:
            assert shifted_contact is None
        else:
            assert shifted_contact == pytest.approx(contact + change, rel=0, abs=2e-12)


@settings(derandomize=True, max_examples=250)
@given(a=moderate_segments, other=moderate_segments, same_velocity=st.booleans())
@example(a=segment((0, 0), (2, 3)), other=segment((4, 2), start=2), same_velocity=True)
def test_p1_2_t22_scipy_minimum_reference(
    a: TrajectorySegment, other: TrajectorySegment, same_velocity: bool
) -> None:
    # Construct positive overlap while exercising distinct references, end times and velocities.
    b = replace(
        other,
        t0=a.t0 + (a.t_end - a.t0) / 2,
        t_end=a.t0 + (a.t_end - a.t0) / 2 + (other.t_end - other.t0),
        velocity=a.velocity if same_velocity else other.velocity,
    )
    assert assert_reference_minimum(a, b) is not None


@settings(derandomize=True, max_examples=300)
@given(a=moderate_segments, b=moderate_segments, threshold=thresholds)
@example(a=segment((-5, 0), (1, 0)), b=segment((0, 0)), threshold=1)
@example(a=segment((-5, 1), (1, 0)), b=segment((0, 0)), threshold=1)
def test_p1_2_t23_consistency_and_earliest_contact(
    a: TrajectorySegment, b: TrajectorySegment, threshold: float
) -> None:
    contact = first_contact_time(a, b, threshold)
    assert has_contact(a, b, threshold) is (contact is not None)
    reference = assert_reference_minimum(a, b)
    result = minimum_separation(a, b)
    target = threshold * threshold
    if contact is None:
        assert result is None or result[0] > target
        assert reference is None or reference >= target - 2e-11
        return

    start, end = max(a.t0, b.t0), min(a.t_end, b.t_end)
    assert start <= contact <= end
    assert squared_distance(a, b, contact) <= target + 2e-12
    if contact == start:
        return
    assert squared_distance(a, b, contact) == pytest.approx(target, rel=0, abs=2e-12)
    assert result is not None
    # Step back by one millionth of the common duration, capped at half the
    # elapsed time to contact. Test the sign where a non-tangent crossing has
    # enough local slope to resolve a difference above the distance error budget.
    earlier = contact - min((end - start) * 1e-6, (contact - start) / 2)
    if earlier < contact and target - result[0] > 2e-11:
        vx = a.velocity[0] - b.velocity[0]
        vy = a.velocity[1] - b.velocity[1]
        slope = 2 * sqrt((vx * vx + vy * vy) * (target - result[0]))
        if slope * (contact - earlier) > 4e-12:
            assert squared_distance(a, b, earlier) > target


def test_relative_velocity_whose_square_underflows() -> None:
    # Scaling the velocity before squaring preserves a unit-sized displacement.
    a = segment((0, 0), (2.0**-550, 0), end=2.0**550)
    b = segment((1, 0), end=2.0**550)
    assert minimum_separation(a, b) == (0, 2.0**550)
    assert has_contact(a, b, 0.5)
    assert first_contact_time(a, b, 0.5) == 2.0**549


def test_zero_threshold_non_axis_aligned() -> None:
    a, b = segment((-3, -5), (9, 15)), segment((0, 0))
    assert minimum_separation(a, b) == (0, 1 / 3)
    assert has_contact(a, b, 0)
    assert first_contact_time(a, b, 0) == 1 / 3


def test_one_ulp_outside_tangency_is_separated() -> None:
    a = segment((-5, 1 + ulp(1)), (1, 0))
    b = segment((0, 0))
    assert not has_contact(a, b, 1)
    assert first_contact_time(a, b, 1) is None


@pytest.mark.parametrize(("offset", "squared"), [(0, 1), (1, 2)])
def test_p1_2_t24_contact_before_clipped_closest_approach(offset: int, squared: int) -> None:
    a = segment((0, 0), (1, 0), end=9)
    b = segment((10, offset), end=20)
    # The independent distance polynomial is (t - 10)**2 + offset**2.
    expected_contact = 10 - sqrt(4 - offset**2)
    for first, second in ((a, b), (b, a)):
        x = first.x0[0] - second.x0[0]
        vx = first.velocity[0] - second.velocity[0]
        assert -x / vx == 10 > min(first.t_end, second.t_end)
        assert minimum_separation(first, second) == (squared, 9)
        actual = first_contact_time(first, second, 2)
        if offset == 0:
            assert actual == expected_contact == 8
        else:
            # Allow rounding in the irrational root and rationalized division.
            assert actual == pytest.approx(expected_contact, rel=0, abs=2 * ulp(expected_contact))
        assert has_contact(first, second, 2)
