from dataclasses import FrozenInstanceError, dataclass
from weakref import ref

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from autonomy_at_scale.event_calendar import Event, EventCalendar


def drain(calendar: EventCalendar) -> list[Event]:
    return [calendar.pop() for _ in range(len(calendar))]


def fields(event: Event) -> tuple[float, int, int, int, object]:
    return event.time, event.precedence, event.sequence_id, event.kind, event.payload


def test_p1_1_t01_chronological_order() -> None:
    calendar = EventCalendar()
    for name, time in zip("ABCD", (8.0, 2.0, 5.0, 0.0), strict=True):
        calendar.schedule(time, 0, 0, name)
    events = [calendar.pop() for _ in range(4)]
    assert [event.payload for event in events] == list("DBCA")
    assert [event.time for event in events] == [0.0, 2.0, 5.0, 8.0]
    assert len(calendar) == 0


def test_p1_1_t02_precedence() -> None:
    calendar = EventCalendar()
    for name, precedence in zip("ABCD", (3, 1, 2, 0), strict=True):
        calendar.schedule(10.0, precedence, 0, name)
    events = drain(calendar)
    assert [event.payload for event in events] == list("DBCA")
    assert [event.time for event in events] == [10.0] * 4
    assert [event.precedence for event in events] == [0, 1, 2, 3]


def test_p1_1_t03_stable_insertion_order() -> None:
    calendar = EventCalendar()
    for name, kind in zip("ABCD", (7, 5, -1, 0), strict=True):
        calendar.schedule(10.0, 2, kind, name)
    events = drain(calendar)
    assert [event.payload for event in events] == list("ABCD")
    assert [event.sequence_id for event in events] == [0, 1, 2, 3]
    assert [event.kind for event in events] == [7, 5, -1, 0]


def test_p1_1_t04_exact_timestamp_dominance() -> None:
    calendar = EventCalendar()
    inputs = [(1.000000000001, -100), (1.0, 100), (2.0, -1000), (1.0, 0)]
    for name, (time, precedence) in zip("ABCD", inputs, strict=True):
        calendar.schedule(time, precedence, 0, name)
    events = drain(calendar)
    assert [event.payload for event in events] == list("DBAC")
    assert [event.time for event in events] == [1.0, 1.0, 1.000000000001, 2.0]
    assert [event.precedence for event in events] == [0, 100, -100, -1000]


class UncomparablePayload:
    def __eq__(self, other: object) -> bool:
        raise AssertionError("payload compared")

    __ne__ = __lt__ = __le__ = __gt__ = __ge__ = __eq__


def test_p1_1_t05_payload_independent_comparison() -> None:
    calendar = EventCalendar()
    payloads = [UncomparablePayload() for _ in range(4)]
    for payload, (time, precedence) in zip(
        payloads, [(2.0, 0), (1.0, 2), (1.0, 1), (1.0, 1)], strict=True
    ):
        calendar.schedule(time, precedence, 0, payload)
    events = drain(calendar)
    assert [event.sequence_id for event in events] == [2, 3, 1, 0]
    for event, index in zip(events, [2, 3, 1, 0], strict=True):
        assert event.payload is payloads[index]


def test_p1_1_t06_empty_calendar() -> None:
    calendar = EventCalendar()
    for sequence_id in range(2):
        assert len(calendar) == 0
        with pytest.raises(IndexError):
            calendar.peek()
        assert len(calendar) == 0
        with pytest.raises(IndexError):
            calendar.pop()
        assert len(calendar) == 0
        event = calendar.schedule(1.0, 0, 0, None)
        assert event.sequence_id == sequence_id
        assert calendar.pop() is event
    assert len(calendar) == 0


def test_p1_1_t07_invalid_insertion_is_atomic() -> None:
    calendar = EventCalendar()
    first = calendar.schedule(4.0, 0, 0, "first")
    for time in (-1.0, -0.001, float("inf"), float("-inf"), float("nan")):
        with pytest.raises(ValueError):
            calendar.schedule(time, 0, 0, None)
        assert len(calendar) == 1
        assert calendar.peek() is first
    for invalid in (1.5, "1", None, True, False):
        with pytest.raises(TypeError):
            calendar.schedule(1.0, invalid, 0, None)  # pyright: ignore[reportArgumentType]
        assert len(calendar) == 1
        assert calendar.peek() is first
        with pytest.raises(TypeError):
            calendar.schedule(1.0, 0, invalid, None)  # pyright: ignore[reportArgumentType]
        assert len(calendar) == 1
        assert calendar.peek() is first
    second = calendar.schedule(2.0, 0, 0, "second")
    assert (first.sequence_id, second.sequence_id) == (0, 1)
    assert calendar.pop() is second
    assert calendar.pop() is first


def test_p1_1_t08_peek_does_not_remove() -> None:
    calendar = EventCalendar()
    _, earliest, next_event = [calendar.schedule(time, 0, 0, None) for time in (5.0, 1.0, 3.0)]
    for _ in range(3):
        assert calendar.peek() is earliest
        assert len(calendar) == 3
    assert calendar.pop() is earliest
    assert len(calendar) == 2
    assert calendar.peek() is next_event


@dataclass
class Robot:
    generation: int
    collision_count: int = 0


@dataclass(frozen=True)
class Prediction:
    generations: tuple[tuple[int, int], ...]


def change_trajectory(event: Event, robots: dict[int, Robot]) -> None:
    assert isinstance(event.payload, int)
    robots[event.payload].generation += 1


def process_prediction(event: Event, robots: dict[int, Robot]) -> bool:
    prediction = event.payload
    assert isinstance(prediction, Prediction)
    if any(
        robots[robot_id].generation != generation for robot_id, generation in prediction.generations
    ):
        return False
    for robot_id, _ in prediction.generations:
        robots[robot_id].collision_count += 1
    return True


def test_p1_1_t09_obsolete_trajectory_event() -> None:
    calendar = EventCalendar()
    robots = {1: Robot(7)}
    prediction = Prediction(((1, 7),))
    collision = calendar.schedule(10.0, 0, 1, prediction)
    change = calendar.schedule(5.0, 0, 2, 1)
    event = calendar.pop()
    assert event is change
    change_trajectory(event, robots)
    assert robots[1].generation == 8
    assert len(calendar) == 1
    assert calendar.peek() is collision
    event = calendar.pop()
    assert event is collision and event.payload is prediction
    assert prediction.generations == ((1, 7),)
    assert process_prediction(event, robots) is False
    assert robots[1].collision_count == 0


def test_p1_1_t10_valid_trajectory_event() -> None:
    calendar = EventCalendar()
    robots = {1: Robot(7)}
    prediction = Prediction(((1, 7),))
    collision = calendar.schedule(10.0, 0, 1, prediction)
    event = calendar.pop()
    assert event is collision and event.payload is prediction
    assert prediction.generations == ((1, robots[1].generation),)
    assert process_prediction(event, robots) is True
    assert robots[1].collision_count == 1


@pytest.mark.parametrize("changed", [(), (1,), (2,), (1, 2)])
def test_p1_1_t11_multi_entity_invalidation(changed: tuple[int, ...]) -> None:
    calendar = EventCalendar()
    robots = {1: Robot(4), 2: Robot(9)}
    calendar.schedule(10.0, 0, 1, Prediction(((1, 4), (2, 9))))
    for robot_id in changed:
        other_id = 3 - robot_id
        other_generation = robots[other_id].generation
        robots[robot_id].generation += 1
        assert robots[other_id].generation == other_generation
    assert robots[1].generation == 4 + (1 in changed)
    assert robots[2].generation == 9 + (2 in changed)
    assert process_prediction(calendar.pop(), robots) is (not changed)
    assert [robot.collision_count for robot in robots.values()] == [int(not changed)] * 2


def test_p1_1_t12_selective_compaction() -> None:
    calendar = EventCalendar()
    inputs = [(5.0, 2), (2.0, 1), (5.0, 1), (5.0, 1), (1.0, 3), (5.0, 1)]
    for index, (time, precedence) in enumerate(inputs):
        calendar.schedule(time, precedence, 10 + index, "ABCDEF"[index])
    assert calendar.compact(lambda event: event.payload in ("A", "C", "E", "F")) == 2
    assert len(calendar) == 4
    assert [fields(event) for event in drain(calendar)] == [
        (1.0, 3, 4, 14, "E"),
        (5.0, 1, 2, 12, "C"),
        (5.0, 1, 5, 15, "F"),
        (5.0, 2, 0, 10, "A"),
    ]


def test_p1_1_t13_compaction_boundaries() -> None:
    calendar = EventCalendar()
    events = [calendar.schedule(time, 0, 0, None) for time in (3.0, 1.0, 2.0)]
    assert [event.sequence_id for event in events] == [0, 1, 2]
    assert calendar.compact(lambda event: True) == 0
    assert len(calendar) == 3
    visited: list[Event] = []

    def reject(event: Event) -> bool:
        visited.append(event)
        return False

    assert calendar.compact(reject) == 3
    assert sorted(map(id, visited)) == sorted(map(id, events))
    assert len(calendar) == 0
    assert calendar.compact(lambda event: True) == 0
    new = calendar.schedule(0.0, 0, 0, None)
    assert new.sequence_id == 3
    assert calendar.pop() is new


def test_p1_1_t14_independent_calendars() -> None:
    first, second = EventCalendar(), EventCalendar()
    a, b, c = [first.schedule(time, 0, 0, None) for time in (3.0, 2.0, 1.0)]
    assert len(second) == 0
    d, e = [second.schedule(time, 0, 0, None) for time in (8.0, 5.0)]
    assert len(first) == 3
    assert (a.sequence_id, b.sequence_id, c.sequence_id) == (0, 1, 2)
    assert (d.sequence_id, e.sequence_id) == (0, 1)
    assert first.compact(lambda event: event is not b) == 1
    assert len(second) == 2
    assert second.pop() is e
    f = first.schedule(2.0, 0, 0, None)
    assert len(second) == 1 and second.peek() is d
    g = second.schedule(9.0, 0, 0, None)
    assert len(first) == 3
    assert (f.sequence_id, g.sequence_id) == (3, 2)
    for actual, expected in zip(drain(first), [c, f, a], strict=True):
        assert actual is expected
    for actual, expected in zip(drain(second), [d, g], strict=True):
        assert actual is expected


event_inputs = st.tuples(
    st.one_of(st.sampled_from([0.0, 1.0, 2.0]), st.floats(min_value=0, allow_infinity=False)),
    st.one_of(st.integers(-3, 3), st.integers()),
    st.integers(),
)


@settings(derandomize=True)
@given(st.lists(event_inputs))
@example([])
@example([(1.0, -1, 9), (1.0, -1, -9), (1.0, 0, 0), (1.0, 1, 0)])
def test_p1_1_t15_reference_order(inputs: list[tuple[float, int, int]]) -> None:
    calendar = EventCalendar()
    reference = []
    for index, (time, precedence, kind) in enumerate(inputs):
        calendar.schedule(time, precedence, kind, index)
        reference.append((time, precedence, index, kind, index))
    assert len(calendar) == len(reference)
    assert [fields(event) for event in drain(calendar)] == sorted(
        reference, key=lambda row: row[:3]
    )
    assert len(calendar) == 0


@settings(derandomize=True)
@given(st.lists(st.tuples(event_inputs, st.booleans())))
@example([])
@example([((1.0, 0, 9), True), ((1.0, 0, 2), False), ((1.0, 0, -9), True)])
def test_p1_1_t15_reference_compaction(inputs: list[tuple[tuple[float, int, int], bool]]) -> None:
    calendar = EventCalendar()
    mask = []
    reference = []
    for index, ((time, precedence, kind), keep) in enumerate(inputs):
        calendar.schedule(time, precedence, kind, index)
        mask.append(keep)
        if keep:
            reference.append((time, precedence, index, kind, index))
    assert len(calendar) == len(inputs)
    assert calendar.compact(lambda event: mask[event.sequence_id]) == len(inputs) - len(reference)
    assert len(calendar) == len(reference)
    assert [fields(event) for event in drain(calendar)] == sorted(
        reference, key=lambda row: row[:3]
    )
    assert len(calendar) == 0


def test_event_is_immutable() -> None:
    event = EventCalendar().schedule(1.0, 0, 0, None)
    with pytest.raises(FrozenInstanceError):
        setattr(event, "time", 2.0)  # noqa: B010


def test_compaction_predicate_failure_preserves_heap() -> None:
    calendar = EventCalendar()
    later = calendar.schedule(2.0, 0, 0, None)
    earlier = calendar.schedule(1.0, 0, 0, None)

    def fail_on_later(event: Event) -> bool:
        if event is later:
            raise RuntimeError("predicate failed")
        return False

    with pytest.raises(RuntimeError, match="predicate failed"):
        calendar.compact(fail_on_later)
    assert len(calendar) == 2
    assert calendar.pop() is earlier
    assert calendar.pop() is later


def test_compaction_does_not_retain_predicate() -> None:
    calendar = EventCalendar()
    calendar.schedule(1.0, 0, 0, None)

    def retain(event: Event) -> bool:
        return event.time == 1.0

    predicate_ref = ref(retain)
    assert calendar.compact(retain) == 0
    del retain
    assert predicate_ref() is None


def test_calendar_does_not_enforce_a_clock() -> None:
    calendar = EventCalendar()
    assert calendar.schedule(10.0, 0, 0, None) is calendar.pop()
    assert calendar.schedule(5.0, 0, 0, None) is calendar.pop()
