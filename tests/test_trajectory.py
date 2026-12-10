from dataclasses import FrozenInstanceError, replace
from typing import Any

import pytest

from autonomy_at_scale.trajectory import (
    TrajectorySegment,
    position_at,
    segment_duration,
    segment_end_position,
    successor_segment,
)


def test_p1_2_t01_lazy_position() -> None:
    segment = TrajectorySegment(2, (3, -1), (2, -3), 7, 4)
    assert position_at(segment, 2) == (3, -1)
    assert position_at(segment, 4) == (7, -7)
    assert position_at(segment, 7) == segment_end_position(segment) == (13, -16)
    assert segment_duration(segment) == 5
    assert segment.generation == 4
    assert segment == TrajectorySegment(2, (3, -1), (2, -3), 7, 4)


def test_p1_2_t02_stationary_and_zero_duration() -> None:
    stationary = TrajectorySegment(1, (4, -2), (0, 0), 10, 0)
    for time in (1, 5, 10):
        assert position_at(stationary, time) == (4, -2)
    instant = TrajectorySegment(5, (2, 3), (7, -4), 5, 0)
    assert segment_duration(instant) == 0
    assert position_at(instant, 5) == segment_end_position(instant) == (2, 3)
    for time in (4, 6):
        with pytest.raises(ValueError):
            position_at(instant, time)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("t0", -1, ValueError),
        ("t_end", 1, ValueError),
        ("t0", float("nan"), ValueError),
        ("t_end", float("inf"), ValueError),
        ("x0", (float("nan"), 0), ValueError),
        ("velocity", (0, float("inf")), ValueError),
        ("generation", -1, ValueError),
        ("generation", 0.5, TypeError),
        ("generation", True, TypeError),
        ("x0", (1, 2, 3), TypeError),
    ],
)
def test_p1_2_t03_invalid_construction(field: str, value: Any, error: type[Exception]) -> None:
    valid = TrajectorySegment(2, (3, -1), (-2, -3), 7, 4)
    with pytest.raises(error):
        replace(valid, **{field: value})
    assert valid.x0 == (3, -1) and valid.velocity == (-2, -3)


def test_p1_2_t04_query_bounds_and_immutability() -> None:
    segment = TrajectorySegment(2, (3, -1), (2, -3), 7, 4)
    times = (6, 2, 5, 7, 3)
    shuffled = {time: position_at(segment, time) for time in times}
    assert shuffled == {time: position_at(segment, time) for time in sorted(times)}
    for time in (1.999, 7.001, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            position_at(segment, time)
    with pytest.raises(FrozenInstanceError):
        segment.generation = 100  # pyright: ignore[reportAttributeAccessIssue]
    with pytest.raises(TypeError):
        segment.x0[0] = 10  # pyright: ignore[reportIndexIssue]
    with pytest.raises(TypeError):
        segment.velocity[1] = 10  # pyright: ignore[reportIndexIssue]
    assert segment == TrajectorySegment(2, (3, -1), (2, -3), 7, 4)


def test_p1_2_t05_continuous_successor() -> None:
    previous = TrajectorySegment(2, (3, -1), (2, -3), 7, 4)
    candidate = successor_segment(previous, 4, (-1, 2), 9)
    assert candidate == TrajectorySegment(4, (7, -7), (-1, 2), 9, 5)
    assert position_at(candidate, 4) == position_at(previous, 4)
    assert position_at(candidate, 9) == (2, 3)
    assert successor_segment(previous, 4, (0, 1), 10).generation == 5
    assert previous == TrajectorySegment(2, (3, -1), (2, -3), 7, 4)


def test_p1_2_t06_successor_boundaries() -> None:
    previous = TrajectorySegment(2, (3, -1), (2, -3), 7, 4)
    for time, velocity, end in [
        (1, (1, 1), 9),
        (8, (1, 1), 9),
        (4, (1, 1), 3),
        (4, (1, float("inf")), 9),
    ]:
        with pytest.raises(ValueError):
            successor_segment(previous, time, velocity, end)
        assert previous == TrajectorySegment(2, (3, -1), (2, -3), 7, 4)
    for time, end in ((2, 9), (7, 7)):
        candidate = successor_segment(previous, time, (-1, 2), end)
        assert position_at(candidate, time) == position_at(previous, time)
        assert candidate.generation == previous.generation + 1
        assert candidate.t_end == end
        assert previous == TrajectorySegment(2, (3, -1), (2, -3), 7, 4)
    assert segment_duration(candidate) == 0
