import json
from collections.abc import Callable
from dataclasses import FrozenInstanceError, asdict, fields
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from autonomy_at_scale.des import (
    PEDESTRIAN,
    ROBOT,
    DESEngine,
    EventKind,
    PhysicalEntity,
    ScriptedMotionChange,
    SimulatorIntegrityError,
    TrajectoryCompletion,
)
from autonomy_at_scale.event_calendar import Event
from autonomy_at_scale.trajectory import Position2D, TrajectorySegment, successor_segment

PROBE = 99  # Deliberately test-local.


def evidence(test: str, **values: object) -> None:
    print("P21A_EVIDENCE " + json.dumps({"test": test, **values}, sort_keys=True))


def register(
    engine: DESEngine,
    entity_id: int = 1,
    *,
    kind: int = ROBOT,
    position: Position2D = (0, 0),
    velocity: Position2D = (1, 0),
    end: float | None = None,
) -> TrajectorySegment:
    segment = TrajectorySegment(
        engine.current_time, position, velocity, engine.horizon if end is None else end, 0
    )
    engine.register_entity(kind, entity_id, segment)
    return segment


def state(engine: DESEngine, entity_id: int = 1, kind: int = ROBOT) -> dict[str, Any]:
    entity = engine.inspect_entity(kind, entity_id)
    segment = entity.current_trajectory
    assert segment is not None
    return {
        "time": engine.current_time,
        "position": engine.position_of(kind, entity_id),
        "velocity": segment.velocity,
        "generation": segment.generation,
        "interval": (segment.t0, segment.t_end),
    }


class ProbeEngine(DESEngine):
    """Intercept test events only and trace actual dispatch before and after execution."""

    def __init__(self, horizon: float = 20, *, limit: int = 100_000) -> None:
        super().__init__(0, horizon, same_timestamp_limit=limit)
        self.trace: list[tuple[str, float, int, int, object]] = []
        self.action: Callable[[Event], None] | None = None

    def probe(self, time: float, precedence: int, label: str) -> Event:
        return self._schedule(time, precedence, PROBE, label)

    def _dispatch(self, event: Event) -> None:
        payload = event.payload
        label = (
            payload.entity_id
            if isinstance(payload, (ScriptedMotionChange, TrajectoryCompletion))
            else payload
        )
        self.trace.append(("begin", self.current_time, event.precedence, event.sequence_id, label))
        if event.kind == PROBE:
            if self.action is not None:
                self.action(event)
        else:
            super()._dispatch(event)
        self.trace.append(("end", self.current_time, event.precedence, event.sequence_id, label))

    def beginnings(self) -> list[tuple[float, int, int, object]]:
        return [item[1:] for item in self.trace if item[0] == "begin"]


def test_p2_1a_t01_initial_clock_and_registration() -> None:
    engine = DESEngine(2, 20)
    robot = register(engine, position=(3, -1), velocity=(2, 0), end=10)
    pedestrian = register(engine, kind=PEDESTRIAN, position=(0, 4), velocity=(0, -1))
    assert engine.current_time == 2 and engine.entity_count == 2
    snapshot = engine.counters
    for _ in range(3):
        assert engine.position_of(ROBOT, 1) == (3, -1)
        assert engine.position_of(PEDESTRIAN, 1) == (0, 4)
        assert engine.inspect_entity(ROBOT, 1).current_trajectory is robot
        assert engine.inspect_entity(PEDESTRIAN, 1).current_trajectory is pedestrian
        assert robot.generation == pedestrian.generation == 0
        assert engine.calendar_size == 1 and engine.counters == snapshot
    next_event = engine.peek_event()
    assert (next_event.time, next_event.kind, next_event.payload) == (
        10,
        EventKind.TRAJECTORY_COMPLETION,
        TrajectoryCompletion(ROBOT, 1, 0),
    )
    evidence(
        "T01",
        robot=state(engine),
        pedestrian=state(engine, kind=PEDESTRIAN),
        calendar=engine.calendar_size,
        completion_time=next_event.time,
    )


def test_p2_1a_t02_invalid_initialization_and_registration() -> None:
    for start, horizon in ((-1, 20), (2, 1), (0, float("inf")), (float("nan"), 20)):
        with pytest.raises(ValueError):
            DESEngine(start, horizon)
    engine = DESEngine(0, 20)
    valid = register(engine, end=10)
    original = engine.inspect_entity(ROBOT, 1)
    pending = engine.peek_event()
    initial = engine.counters
    invalid = [
        (ROBOT, 1, valid),
        (ROBOT, -1, valid),
        (ROBOT, True, valid),
        (2, 1, valid),
        (ROBOT, 2, TrajectorySegment(0, (0, 0), (1, 0), 10, 1)),
        (ROBOT, 2, TrajectorySegment(1, (0, 0), (1, 0), 10, 0)),
        (ROBOT, 2, TrajectorySegment(0, (0, 0), (1, 0), 21, 0)),
    ]
    for kind, entity, segment in invalid:
        with pytest.raises((ValueError, TypeError)):
            engine.register_entity(kind, entity, segment)
        assert engine.entity_count == engine.calendar_size == 1
        assert engine.inspect_entity(ROBOT, 1) is original and engine.peek_event() is pending
        assert engine.counters == initial and engine.current_time == 0
    evidence(
        "T02",
        invalid_initializations=4,
        invalid_registrations=7,
        resident_completion=pending.time,
        preserved=state(engine),
    )


def test_p2_1a_t03_analytical_event_driven_motion() -> None:
    engine = DESEngine(0, 20)
    register(engine, velocity=(2, 1), end=5)
    trace = [state(engine)]
    assert engine.calendar_size == 1 and engine.peek_event().time == 5
    first = engine.step()
    assert first is not None and first.time == engine.current_time == 5
    trace.append(state(engine))
    assert trace[-1] == {
        "time": 5,
        "position": (10, 5),
        "velocity": (0, 0),
        "generation": 1,
        "interval": (5, 20),
    }
    assert engine.calendar_size == 0 and engine.counters.valid_events_processed == 1
    engine.run()
    assert engine.current_time == 20 and engine.position_of(ROBOT, 1) == (10, 5)
    evidence("T03", trace=[*trace, state(engine)])


def test_p2_1a_t04_asynchronous_state() -> None:
    engine = DESEngine(0, 20)
    register(engine, end=4)
    other = register(engine, 2, position=(10, 0), velocity=(0, 2), end=7)
    engine.step()
    first = [state(engine), state(engine, 2)]
    assert engine.current_time == 4 and first[0]["position"] == (4, 0)
    assert first[0]["velocity"] == (0, 0) and first[0]["generation"] == 1
    assert first[1]["position"] == (10, 8) and first[1]["velocity"] == (0, 2)
    assert first[1]["generation"] == 0
    assert engine.inspect_entity(ROBOT, 2).current_trajectory is other
    engine.step()
    latest = [state(engine), state(engine, 2)]
    assert engine.current_time == 7 and latest[0]["position"] == (4, 0)
    assert latest[1]["position"] == (10, 14) and latest[1]["velocity"] == (0, 0)
    assert latest[1]["generation"] == 1
    evidence("T04", at_4=first, at_7=latest)


def replacement_fixture(engine: DESEngine) -> TrajectorySegment:
    preceding = register(engine, velocity=(2, 0), end=10)
    engine.schedule_motion_change(3, ROBOT, 1, (0, 1), 8)
    return preceding


def test_p2_1a_t05_continuity_and_lazy_obsolescence() -> None:
    engine = DESEngine(0, 20)
    preceding = replacement_fixture(engine)
    engine.step()
    motion = state(engine)
    assert motion == {
        "time": 3,
        "position": (6, 0),
        "generation": 1,
        "interval": (3, 8),
        "velocity": (0, 1),
    }
    installed = engine.inspect_entity(ROBOT, 1).current_trajectory
    assert installed is not None and installed.x0 == (6, 0)
    assert preceding == TrajectorySegment(0, (0, 0), (2, 0), 10, 0)
    assert engine.calendar_size == 2
    engine.step()
    assert engine.current_time == 8 and engine.position_of(ROBOT, 1) == (6, 5)
    assert engine.inspect_entity(ROBOT, 1).generation == 2
    old = engine.peek_event()
    assert old.time == 10 and old.payload == TrajectoryCompletion(ROBOT, 1, 0)
    evidence("T05", trace=[motion, state(engine)], physically_pending_old_completion=old.time)


def test_p2_1a_t06_stale_does_not_advance_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = ProbeEngine()
    replacement_fixture(engine)
    register(engine, 2)
    engine.schedule_motion_change(12, ROBOT, 2, (1, 1), 20)
    engine.step()
    engine.step()
    prior = engine.inspect_entity(ROBOT, 1)
    before = engine.counters
    observe = engine._is_stale
    advance = engine._advance_to
    trace = []

    def observe_stale(event: Event) -> bool:
        stale = observe(event)
        trace.append(
            ("validity", event.time, engine.current_time, stale, state(engine)["generation"])
        )
        return stale

    def observe_clock(time: float) -> None:
        trace.append(("advance", engine.current_time, time))
        advance(time)

    monkeypatch.setattr(engine, "_is_stale", observe_stale)
    monkeypatch.setattr(engine, "_advance_to", observe_clock)
    event = engine.step()
    assert event is not None and event.time == engine.current_time == 12
    assert trace == [
        ("validity", 10, 8, True, 2),
        ("validity", 12, 8, False, 2),
        ("advance", 8, 12),
    ]
    assert [item[0] for item in engine.beginnings()] == [3, 8, 12]
    assert engine.inspect_entity(ROBOT, 1) is prior
    assert engine.counters.stale_events_discarded == before.stale_events_discarded + 1
    assert engine.counters.valid_events_processed == before.valid_events_processed + 1
    evidence(
        "T06",
        trace=trace,
        dispatch=engine.beginnings(),
        robot=state(engine),
        counters=asdict(engine.counters),
    )


def test_p2_1a_t07_successive_invalidations() -> None:
    engine = DESEngine(0, 20)
    register(engine, end=15)
    engine.schedule_motion_change(2, ROBOT, 1, (0, 1), 12)
    engine.schedule_motion_change(4, ROBOT, 1, (-1, 0), 9)
    trace = []
    for expected_time, position, generation in ((2, (2, 0), 1), (4, (2, 2), 2), (9, (-3, 2), 3)):
        event = engine.step()
        assert event is not None and event.time == engine.current_time == expected_time
        trace.append(state(engine))
        assert trace[-1]["position"] == position and trace[-1]["generation"] == generation
    assert event is not None and event.kind == EventKind.TRAJECTORY_COMPLETION
    assert engine.calendar_size == 2 and engine.peek_event().time == 12
    last = engine.inspect_entity(ROBOT, 1)
    engine.run()
    assert engine.position_of(ROBOT, 1) == (-3, 2)
    assert engine.inspect_entity(ROBOT, 1) is last and last.generation == 3
    assert (
        engine.counters.stale_events_discarded == 2 and engine.counters.valid_events_processed == 3
    )
    evidence("T07", trace=[*trace, state(engine)], counters=asdict(engine.counters))


def test_p2_1a_t08_shared_timestamp_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = ProbeEngine()
    register(engine)
    register(engine, kind=PEDESTRIAN)
    robot = engine.schedule_motion_change(5, ROBOT, 1, (2, 0), 20)
    pedestrian = engine.schedule_motion_change(5, PEDESTRIAN, 1, (0, 2), 20)
    register(engine, 2, end=5)
    observed = []
    dispatch = engine._dispatch

    def inspect(event: Event) -> None:
        observed.append(
            (
                engine.current_time,
                event.precedence,
                [state(engine, 2)["generation"], state(engine, kind=PEDESTRIAN)["generation"]],
            )
        )
        dispatch(event)

    monkeypatch.setattr(engine, "_dispatch", inspect)
    engine.run()
    assert observed == [(5, 10, [0, 0]), (5, 20, [1, 0]), (5, 50, [1, 1])]
    assert engine.beginnings() == [
        (5, 10, 2, 2),
        (5, 20, pedestrian.sequence_id, 1),
        (5, 50, robot.sequence_id, 1),
    ]
    evidence("T08", dispatch=engine.beginnings(), visible_generations=observed)


def test_p2_1a_t09_same_phase_stability_and_noninterleaving() -> None:
    traces = []
    for _ in range(2):
        engine = ProbeEngine()
        for robot in (1, 2, 3):
            register(engine, robot, position=(robot, 0))
        for robot in (3, 1, 2):
            engine.schedule_motion_change(5, ROBOT, robot, (0, robot), 20)
        engine.run()
        trace = engine.trace
        assert [item[3] for item in engine.beginnings()] == [3, 1, 2]
        assert [item[2] for item in engine.beginnings()] == [0, 1, 2]
        for start, end in zip(trace[::2], trace[1::2], strict=True):
            assert start[0] == "begin" and end[0] == "end" and start[1:] == end[1:]
        for robot in (1, 2, 3):
            assert engine.position_of(ROBOT, robot) == (robot + 5, 15 * robot)
            assert state(engine, robot)["velocity"] == (0, robot)
        traces.append(trace)
    assert traces[0] == traces[1]
    evidence("T09", dispatch=traces[0])


def test_p2_1a_t10_independent_permutations() -> None:
    outcomes = []
    for order in ((1, 2), (2, 1)):
        engine = DESEngine(0, 12)
        register(engine)
        register(engine, 2, position=(10, 0), velocity=(0, 1))
        laws = {1: (0, 2), 2: (-1, 0)}
        for robot in order:
            engine.schedule_motion_change(5, ROBOT, robot, laws[robot], 12)
        engine.step()
        engine.step()
        batch = [state(engine, i) for i in (1, 2)]
        assert engine.current_time == 5 and [s["position"] for s in batch] == [(5, 0), (10, 5)]
        engine.run()
        final = [state(engine, i) for i in (1, 2)]
        assert [s["position"] for s in final] == [(5, 14), (3, 5)]
        for snapshots in (batch, final):
            assert [s["generation"] for s in snapshots] == [1, 1]
            assert [s["velocity"] for s in snapshots] == [laws[1], laws[2]]
        outcomes.append([batch, final])
    assert outcomes[0] == outcomes[1]
    evidence("T10", AB=outcomes[0], BA=outcomes[1])


def test_p2_1a_t11_same_entity_permutations_are_ordered() -> None:
    outcomes = []
    for order, final_position in ((((1, 0), (0, 2)), (5, 10)), (((0, 2), (1, 0)), (10, 0))):
        engine = DESEngine(0, 20)
        register(engine, end=15)
        commands = [engine.schedule_motion_change(5, ROBOT, 1, velocity, 10) for velocity in order]
        trace = []
        for generation, (command, velocity) in enumerate(zip(commands, order, strict=True), 1):
            assert engine.step() is command
            snapshot = state(engine)
            trace.append(snapshot)
            assert snapshot["generation"] == generation and snapshot["position"] == (5, 0)
            assert snapshot["velocity"] == velocity
        completion = engine.step()
        assert completion is not None and completion.time == 10
        assert completion.payload == TrajectoryCompletion(ROBOT, 1, 2)
        engine.run()
        assert engine.position_of(ROBOT, 1) == final_position
        assert engine.inspect_entity(ROBOT, 1).generation == 3
        assert engine.counters.stale_events_discarded == 2
        outcomes.append({"at_5": trace, "final": state(engine), "counts": asdict(engine.counters)})
    evidence("T11", AB=outcomes[0], BA=outcomes[1])


def test_p2_1a_t12_scheduling_causality_between_steps() -> None:
    engine = ProbeEngine()
    attempted = []

    def assess(time: float, phase: int, accepted: bool, label: str) -> None:
        size = engine.calendar_size
        if accepted:
            engine.probe(time, phase, label)
            assert engine.calendar_size == size + 1
        else:
            with pytest.raises(SimulatorIntegrityError):
                engine.probe(time, phase, label)
            assert engine.calendar_size == size
        attempted.append((time, phase, accepted))

    def action(event: Event) -> None:
        if event.payload == "initial":
            for args in (
                (4, 50, False, "past"),
                (5, 10, False, "earlier"),
                (5, 20, True, "equal-new"),
                (5, 50, True, "later"),
                (6, 10, True, "next-time"),
            ):
                assess(*args)

    engine.action = action
    engine.probe(5, 20, "initial")
    engine.probe(5, 20, "equal-resident")
    engine.step()
    assert engine.current_time == 5
    assess(5, 10, False, "between-steps")
    engine.run()
    trace = engine.beginnings()
    assert trace == [
        (5, 20, 0, "initial"),
        (5, 20, 1, "equal-resident"),
        (5, 20, 2, "equal-new"),
        (5, 50, 3, "later"),
        (6, 10, 4, "next-time"),
    ]
    evidence("T12", scheduling=attempted, dispatch=trace)


def test_p2_1a_t13_same_timestamp_watchdog() -> None:
    engine = ProbeEngine(limit=10)

    def reschedule(event: Event) -> None:
        engine.probe(event.time, event.precedence, "again")

    engine.action = reschedule
    engine.probe(5, 20, "again")
    with pytest.raises(SimulatorIntegrityError, match=r"limit 10.*time 5\.0.*after 10") as caught:
        engine.run()
    assert engine.current_time == 5 and len(engine.beginnings()) == 10
    assert engine.counters.valid_events_processed == 10
    with pytest.raises(SimulatorIntegrityError, match="failed"):
        engine.step()
    normal = ProbeEngine(limit=10)
    for time in (5, 6):
        for i in range(10):
            normal.probe(time, 20, str(i))
    normal.run()
    assert normal.counters.valid_events_processed == 20
    assert [item[0] for item in normal.beginnings()] == [5] * 10 + [6] * 10
    evidence(
        "T13",
        failure=str(caught.value),
        time=engine.current_time,
        handled=len(engine.beginnings()),
        normal_batches=[10, 10],
    )


def test_p2_1a_t14_horizon_and_empty_calendar() -> None:
    empty = DESEngine(0, 10)
    assert empty.step() is None and empty.current_time == 10 and empty.finalized
    assert empty.counters.valid_events_processed == 0
    stationary = DESEngine(0, 10)
    register(stationary, position=(2, 3), velocity=(0, 0))
    stationary.run()
    assert stationary.current_time == 10 and stationary.position_of(ROBOT, 1) == (2, 3)
    assert state(stationary)["interval"][1] == 10
    events = ProbeEngine(10)
    for time in (9, 10, 11):
        events.probe(time, 20, str(time))
    events.run()
    assert events.current_time == 10 and events.finalized
    assert [tick[0] for tick in events.beginnings()] == [9, 10]
    assert events.calendar_size == 1 and events.peek_event().time == 11
    for operation in (
        stationary.step,
        stationary.run,
        lambda: stationary.register_entity(ROBOT, 2, TrajectorySegment(10, (0, 0), (0, 0), 10, 0)),
        lambda: stationary.schedule_motion_change(10, ROBOT, 1, (0, 0), 10),
    ):
        with pytest.raises(SimulatorIntegrityError, match="finalized"):
            operation()
    assert stationary.position_of(ROBOT, 1) == (2, 3)
    instant = DESEngine(10, 10)
    register(instant, position=(1, 2))
    instant.run()
    assert instant.current_time == 10 and instant.position_of(ROBOT, 1) == (1, 2)
    evidence(
        "T14",
        empty_time=empty.current_time,
        stationary=state(stationary),
        dispatch=events.beginnings(),
        pending_time=events.peek_event().time,
        zero_horizon=state(instant),
    )


def test_p2_1a_t15_horizon_generated_events() -> None:
    engine = ProbeEngine(10)
    attempted = []

    def action(event: Event) -> None:
        if event.precedence == 20:
            engine.probe(10, 50, "same-horizon")
            engine.probe(11, 10, "after-horizon")
            with pytest.raises(SimulatorIntegrityError):
                engine.probe(10, 10, "earlier-precedence")
            attempted.extend(["10/50 accepted", "11/10 accepted", "10/10 rejected"])

    engine.action = action
    engine.probe(10, 20, "initiator")
    engine.run()
    assert engine.beginnings() == [(10, 20, 0, "initiator"), (10, 50, 1, "same-horizon")]
    assert engine.current_time == 10 and engine.finalized and engine.peek_event().time == 11
    evidence(
        "T15", scheduling=attempted, dispatch=engine.beginnings(), final_time=engine.current_time
    )


def test_p2_1a_t16_zero_duration_script() -> None:
    engine = DESEngine(0, 10)
    register(engine)
    script = engine.schedule_motion_change(4, ROBOT, 1, (5, 0), 4)
    assert engine.step() is script
    interior = state(engine)
    assert interior == {
        "time": 4,
        "position": (4, 0),
        "velocity": (0, 0),
        "generation": 2,
        "interval": (4, 10),
    }
    assert engine.calendar_size == 0 and engine.counters.trajectory_installations == 3
    engine.run()
    assert engine.counters.valid_events_processed == 1 and engine.position_of(ROBOT, 1) == (4, 0)
    boundary = DESEngine(0, 10)
    register(boundary)
    boundary.schedule_motion_change(10, ROBOT, 1, (5, 0), 10)
    boundary.run()
    final = state(boundary)
    assert final == {
        "time": 10,
        "position": (10, 0),
        "velocity": (5, 0),
        "generation": 1,
        "interval": (10, 10),
    }
    assert boundary.calendar_size == 0 and boundary.counters.trajectory_installations == 2
    evidence(
        "T16",
        interior=interior,
        horizon=final,
        interior_counts=asdict(engine.counters),
        horizon_counts=asdict(boundary.counters),
    )


def test_p2_1a_t17_invalid_installations_leave_state_unchanged() -> None:
    engine = ProbeEngine(20)
    register(engine, end=10)
    engine.probe(4, 50, "reach-validation-boundary")
    engine.step()
    prior = engine.inspect_entity(ROBOT, 1)
    pending = engine.peek_event()
    counts = engine.counters
    for velocity, end in (((float("nan"), 1), 8), ((1, 0), 3), ((1, 0), 21)):
        with pytest.raises(ValueError):
            engine._replace_motion((ROBOT, 1), velocity, end)
        assert engine.inspect_entity(ROBOT, 1) is prior and prior.generation == 0
        assert engine.calendar_size == 1 and engine.peek_event() is pending
        assert engine.counters == counts and not engine._is_stale(pending)
    preserved = state(engine)
    assert engine.step() is pending
    assert engine.position_of(ROBOT, 1) == (10, 0)
    evidence("T17", rejected=3, preserved=preserved, original_completion=state(engine))


def test_p2_1a_t18_candidate_construction_is_not_installation() -> None:
    engine = DESEngine(0, 20)
    register(engine, end=10)
    before = engine.inspect_entity(ROBOT, 1)
    counts, size = engine.counters, engine.calendar_size
    assert before.current_trajectory is not None
    first = successor_segment(before.current_trajectory, 2, (2, 3), 9)
    second = successor_segment(before.current_trajectory, 4, (0, 1), 12)
    assert first.generation == second.generation == 1 and first != second
    assert engine.inspect_entity(ROBOT, 1) is before and engine.current_time == 0
    assert engine.calendar_size == size and engine.counters == counts
    evidence("T18", candidates=[asdict(first), asdict(second)], authoritative=state(engine))


def test_p2_1a_t19_independent_instances() -> None:
    a, b = DESEngine(0, 20), DESEngine(0, 20)
    replacement_fixture(a)
    replacement_fixture(b)
    a.schedule_motion_change(12, ROBOT, 1, (-1, 0), 20)
    b.schedule_motion_change(12, ROBOT, 1, (-1, 0), 20)
    original, counters, size = state(b), b.counters, b.calendar_size
    first_a = a.step()
    a.step()
    a.run()
    assert state(b) == original and b.counters == counters and b.calendar_size == size
    assert a._entities is not b._entities and a._calendar is not b._calendar
    first_b = b.step()
    assert first_a is not None and first_b is not None
    assert first_a.sequence_id == first_b.sequence_id == 1
    b.run()
    assert state(a) == state(b) and a.counters == b.counters
    evidence("T19", untouched=original, final=state(b), sequence_id=first_b.sequence_id)


def test_p2_1a_t20_immutable_inspection() -> None:
    engine = DESEngine(0, 20)
    register(engine)
    entity = engine.inspect_entity(ROBOT, 1)
    for record, name, value in (
        (entity, "entity_id", 99),
        (entity, "entity_kind", PEDESTRIAN),
        (entity.current_trajectory, "x0", (99, 99)),
        (entity.current_trajectory, "velocity", (0, 0)),
        (entity.current_trajectory, "generation", 99),
    ):
        with pytest.raises(FrozenInstanceError):
            setattr(record, name, value)
    assert entity.current_trajectory is not None
    with pytest.raises(TypeError):
        entity.current_trajectory.x0[0] = 2  # pyright: ignore[reportIndexIssue]
    assert engine.inspect_entity(ROBOT, 1) is entity and engine.entity_count == 1
    assert engine.position_of(ROBOT, 1) == (0, 0)
    assert not hasattr(engine, "entities") and not hasattr(engine, "registry")
    evidence("T20", rejected_writes=6, installed=state(engine))


def test_p2_1a_t21_contact_does_not_terminate() -> None:
    engine = DESEngine(0, 10)
    register(engine)
    register(engine, 2, position=(10, 0), velocity=(-1, 0))
    engine.run()
    assert engine.current_time == 10 and engine.finalized
    assert engine.position_of(ROBOT, 1) == (10, 0) and engine.position_of(ROBOT, 2) == (0, 0)
    assert engine.counters.valid_events_processed == 0
    assert not any("collision" in field.name for field in fields(engine.counters))
    evidence("T21", final=[state(engine), state(engine, 2)])


moderate = st.integers(-100, 100).map(lambda value: value / 10)


@settings(derandomize=True, max_examples=200)
@given(
    initial=st.tuples(moderate, moderate),
    velocity=st.tuples(moderate, moderate),
    instructions=st.lists(
        st.tuples(st.integers(1, 10), st.tuples(moderate, moderate)), min_size=1, max_size=8
    ),
    tail=st.integers(1, 10),
)
def test_p2_1a_t22_independent_piecewise_reference(
    initial: Position2D,
    velocity: Position2D,
    instructions: list[tuple[int, Position2D]],
    tail: int,
) -> None:
    times = []
    for duration, _ in instructions:
        times.append((times[-1] if times else 0) + duration)
    horizon = times[-1] + tail
    engine = DESEngine(0, horizon)
    register(engine, position=initial, velocity=velocity, end=times[0])
    for index, (time, (_, law)) in enumerate(zip(times, instructions, strict=True)):
        next_end = times[index + 1] if index + 1 < len(times) else horizon
        engine.schedule_motion_change(time, ROBOT, 1, law, next_end)

    x, y = initial
    previous_time = 0
    previous_generation = 0
    for time, (_, new_velocity) in zip(times, instructions, strict=True):
        # Independent scalar integration over the elapsed interval.
        x += velocity[0] * (time - previous_time)
        y += velocity[1] * (time - previous_time)
        for event_kind in (EventKind.TRAJECTORY_COMPLETION, EventKind.SCRIPTED_MOTION_CHANGE):
            event = engine.step()
            assert event is not None and event.kind == event_kind
            assert previous_time <= engine.current_time == time
            # Up to nine sums of displacements bounded by 100 m per component.
            assert engine.position_of(ROBOT, 1) == pytest.approx((x, y), abs=1e-10, rel=0)
            segment = engine.inspect_entity(ROBOT, 1).current_trajectory
            assert segment is not None and segment.t0 <= engine.current_time <= segment.t_end
            assert segment.generation == previous_generation + 1
            previous_generation = segment.generation
        velocity, previous_time = new_velocity, time
    engine.run()
    x += velocity[0] * (horizon - previous_time)
    y += velocity[1] * (horizon - previous_time)
    assert engine.current_time == horizon
    assert engine.position_of(ROBOT, 1) == pytest.approx((x, y), abs=1e-10, rel=0)
    assert engine.inspect_entity(ROBOT, 1).generation == previous_generation


def test_p2_1a_t23_no_retained_trajectory_history() -> None:
    engine = DESEngine(0, 20_000)
    register(engine, velocity=(0, 0))
    for pair in range(5000):
        start = 4 * pair
        engine.schedule_motion_change(start + 1, ROBOT, 1, (1, 0), start + 3)
        engine.schedule_motion_change(start + 2, ROBOT, 1, (0, 2), start + 3)
        for seconds in (1, 2, 3):
            event = engine.step()
            assert event is not None and event.time == start + seconds
            assert engine.entity_count == 1 and len(engine._entities) == 1
            record = engine._entities[(ROBOT, 1)]
            assert isinstance(record, PhysicalEntity)
            assert record.current_trajectory is not None
            assert record._absent_generation is None
            assert engine.calendar_size <= 2
        assert engine.calendar_size == 0
    engine.run()
    counts = engine.counters
    assert engine.current_time == 20_000 and engine.position_of(ROBOT, 1) == (5000, 10000)
    assert asdict(counts) == {
        "valid_events_processed": 15000,
        "stale_events_discarded": 5000,
        "trajectory_installations": 15001,
        "peak_calendar_size": 2,
    }
    assert {
        name
        for name, value in vars(engine).items()
        if not isinstance(value, (int, float, type(None)))
    } == {
        "_calendar",
        "_entities",
        "_initial_pedestrians",
        "_routes",
        "_monitor",
        "_buffers",
    }
    assert engine._calendar._heap == [] and engine._calendar._next_sequence_id == 20_000
    evidence(
        "T23",
        final=state(engine),
        counters=asdict(counts),
        calendar=engine.calendar_size,
        registry_keys=list(engine._entities),
        entity_fields=[field.name for field in fields(engine._entities[(ROBOT, 1)])],
        engine_fields=sorted(vars(engine)),
    )


def test_nested_step_is_rejected() -> None:
    engine = ProbeEngine()

    def nested(event: Event) -> None:
        with pytest.raises(SimulatorIntegrityError, match="nested"):
            engine.step()
        assert engine.current_time == event.time

    engine.action = nested
    engine.probe(2, 20, "outer")
    engine.run()
    assert engine.counters.valid_events_processed == 1


def test_initial_zero_duration_completion_and_late_registration() -> None:
    engine = DESEngine(0, 10)
    register(engine, end=0)
    assert engine.peek_event().time == 0
    engine.step()
    assert state(engine)["generation"] == 1 and engine.calendar_size == 0
    with pytest.raises(SimulatorIntegrityError, match="registration"):
        register(engine, 2)
    assert engine.entity_count == 1
    engine.run()


def test_nonfinite_scheduling_and_cursor_unchanged() -> None:
    engine = ProbeEngine()
    pending = engine.probe(5, 20, "valid")
    for time in (float("inf"), float("-inf"), float("nan")):
        with pytest.raises(ValueError):
            engine.probe(time, 20, "invalid")
        assert engine.peek_event() is pending and engine.calendar_size == 1
    engine.run()
    assert len(engine.beginnings()) == 1


def test_stale_event_does_not_enter_phase_at_live_epoch() -> None:
    engine = ProbeEngine(limit=1)
    register(engine, end=5)
    engine.schedule_motion_change(2, ROBOT, 1, (0, 1), 20)
    engine.probe(5, 20, "live-after-stale")
    assert engine.step() is not None
    assert engine.step() is not None
    assert engine.current_time == 5 and engine.counters.stale_events_discarded == 1
    assert engine._precedence == 20
    assert engine.beginnings()[-1][:2] == (5, 20)
