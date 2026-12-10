from dataclasses import asdict
from math import dist, fsum, sqrt
from typing import Any

import pytest

from autonomy_at_scale.des import (
    PEDESTRIAN,
    ROBOT,
    BufferStatus,
    EventKind,
    PhysicalAbsenceError,
    RobotLifecycle,
)
from autonomy_at_scale.event_calendar import Event
from autonomy_at_scale.facility import Facility, build_facility
from autonomy_at_scale.facility_diagnostics import shortest_distances
from autonomy_at_scale.trajectory import Position2D, TrajectorySegment
from test_des_lifecycle import RetirementTrace, evidence, realized


class BufferTrace(RetirementTrace):
    def __init__(self, horizon: float, facility: Facility) -> None:
        super().__init__(0, horizon, facility=facility)
        self.membership: list[tuple[float, int | None, int, str, bool]] = []

    def _membership_transition(
        self, time: float, sequence_id: int | None, robot_id: int, buffer_id: str, entered: bool
    ) -> None:
        super()._membership_transition(time, sequence_id, robot_id, buffer_id, entered)
        self.membership.append((time, sequence_id, robot_id, buffer_id, entered))

    def _dispatch(self, event: Event) -> None:
        if event.kind != 99:
            super()._dispatch(event)


@pytest.fixture(scope="module")
def facility() -> Facility:
    return build_facility()


def portal(facility: Facility, buffer: str = "B1", *, exit_side: bool = False) -> Position2D:
    definition = next(item for item in facility.buffers if item.identifier == buffer)
    return facility.robot.vertices[definition.exit if exit_side else definition.entrance].position


def external(
    engine: BufferTrace,
    robot_id: int,
    position: Position2D,
    *,
    kind: int = ROBOT,
    end: float | None = None,
) -> TrajectorySegment:
    segment = TrajectorySegment(0, position, (0, 0), engine.horizon if end is None else end, 0)
    engine.register_entity(kind, robot_id, segment)
    return segment


def inspect(engine: BufferTrace, robot_id: int, buffer: str = "B1") -> dict[str, Any]:
    b = engine.inspect_buffer(buffer)
    entity = engine.inspect_entity(ROBOT, robot_id)
    outcome = engine.last_buffer_outcome
    return {
        "time": engine.current_time,
        "lifecycle": entity.lifecycle,
        "generation": entity.generation,
        "entering": b.entering,
        "parked": sorted(b.parked),
        "exiting": b.exiting,
        "used": b.used_capacity,
        "members": sorted(b.members),
        "position": engine.position_of(ROBOT, robot_id)
        if entity.current_trajectory is not None
        else None,
        "outcome": outcome.status if outcome else None,
    }


def test_p2_1b_t14_entry_lifecycle(facility: Facility) -> None:
    engine = BufferTrace(10, facility)
    entrance = portal(facility)
    external(engine, 1, entrance)
    engine.schedule_buffer_entry(2, 1, "B1", 3)
    engine.step()
    entering = inspect(engine, 1)
    assert engine.current_time == 2 and entering["lifecycle"] == RobotLifecycle.ENTERING
    assert entering["used"] == 1 and entering["members"] == [] and entering["position"] == entrance
    assert engine.calendar_size == 1 and engine.peek_event().kind == EventKind.BUFFER_COMPLETION
    engine.step()
    parked = inspect(engine, 1)
    assert engine.current_time == 5 and parked["lifecycle"] == RobotLifecycle.PARKED
    assert parked["used"] == 1 and parked["members"] == [1] and parked["entering"] is None
    assert engine.inspect_entity(ROBOT, 1).current_trajectory is None
    with pytest.raises(PhysicalAbsenceError):
        engine.position_of(ROBOT, 1)
    assert [(t, robot, b, enters) for t, _, robot, b, enters in engine.membership] == [
        (5, 1, "B1", True)
    ]
    engine.run()
    evidence("T14", stages=[entering, parked], memberships=engine.membership)


def test_p2_1b_t15_exit_lifecycle(facility: Facility) -> None:
    engine = BufferTrace(10, facility)
    engine.register_parked_robot(1, "B1")
    engine.schedule_buffer_exit(2, 1, "B1", 4)
    engine.step()
    exiting = inspect(engine, 1)
    assert engine.current_time == 2 and exiting["lifecycle"] == RobotLifecycle.EXITING
    assert exiting["used"] == 1 and exiting["members"] == [1] and exiting["position"] is None
    assert engine.peek_event().time == 6
    engine.step()
    outside = inspect(engine, 1)
    assert engine.current_time == 6 and outside["lifecycle"] == RobotLifecycle.EXTERNAL
    assert engine.position_of(ROBOT, 1) == portal(facility, exit_side=True)
    assert outside["used"] == 0 and outside["exiting"] is None and outside["members"] == []
    assert [(t, flag) for t, _, _, _, flag in engine.membership] == [(0, True), (6, False)]
    engine.run()
    evidence("T15", stages=[exiting, outside], memberships=engine.membership)


def test_p2_1b_t16_capacity_and_same_timestamp_contention(facility: Facility) -> None:
    traces = []
    for first, second in ((4, 5), (5, 4)):
        engine = BufferTrace(12, facility)
        for parked in (1, 2, 3):
            engine.register_parked_robot(parked, "B1")
        for requested in (first, second):
            external(engine, requested, portal(facility))
            engine.schedule_buffer_entry(2, requested, "B1", 5)
        engine.step()
        winner = inspect(engine, first)
        assert winner["outcome"] == BufferStatus.ADMITTED and winner["entering"] == first
        assert winner["used"] == 4
        engine.step()
        loser = inspect(engine, second)
        assert loser["outcome"] in (BufferStatus.ENTRANCE_BUSY, BufferStatus.FULL)
        assert loser["lifecycle"] == RobotLifecycle.EXTERNAL and loser["position"] is not None
        assert loser["used"] == 4 and loser["entering"] == first
        engine.step()
        assert engine.inspect_buffer("B1").used_capacity == 4
        engine.run()
        assert engine.inspect_buffer("B1").used_capacity == 4
        traces.append((winner, loser))
    evidence("T16", both_orders=traces)


def test_p2_1b_t17_simultaneous_entry_and_exit(facility: Facility) -> None:
    engine = BufferTrace(12, facility)
    engine.register_parked_robot(1, "B1")
    external(engine, 2, portal(facility))
    engine.schedule_buffer_exit(2, 1, "B1", 4)
    engine.schedule_buffer_entry(2, 2, "B1", 3)
    engine.step()
    engine.step()
    both = inspect(engine, 2)
    assert both["entering"] == 2 and both["exiting"] == 1 and both["used"] == 2
    assert both["members"] == [1] and inspect(engine, 1)["position"] is None
    engine.step()
    entry_complete = inspect(engine, 2)
    assert engine.current_time == 5 and entry_complete["used"] == 2
    assert entry_complete["entering"] is None and entry_complete["exiting"] == 1
    assert entry_complete["members"] == [1, 2] and entry_complete["position"] is None
    engine.step()
    exit_complete = inspect(engine, 1)
    assert engine.current_time == 6 and exit_complete["used"] == 1
    assert exit_complete["exiting"] is None and exit_complete["members"] == [2]
    assert exit_complete["position"] == portal(facility, exit_side=True)
    engine.run()
    evidence("T17", stages=[both, entry_complete, exit_complete], memberships=engine.membership)


@pytest.mark.parametrize("action", ["entry", "exit"])
def test_p2_1b_t18_busy_operation_denial(facility: Facility, action: str) -> None:
    engine = BufferTrace(12, facility)
    if action == "entry":
        for robot in (1, 2):
            external(engine, robot, portal(facility))
        schedule = engine.schedule_buffer_entry
        expected = BufferStatus.ENTRANCE_BUSY
    else:
        for robot in (1, 2):
            engine.register_parked_robot(robot, "B1")
        schedule = engine.schedule_buffer_exit
        expected = BufferStatus.EXIT_BUSY
    schedule(2, 1, "B1", 4)
    schedule(3, 2, "B1", 2)
    engine.step()
    prior = engine.inspect_buffer("B1")
    admitted = engine.last_buffer_outcome
    assert prior.used_capacity < prior.capacity
    engine.step()
    denied = engine.last_buffer_outcome
    assert denied is not None and denied.status == expected and denied.operation_id is None
    assert admitted is not None and admitted.status == BufferStatus.ADMITTED
    assert engine.inspect_buffer("B1") == prior
    assert engine.calendar_size == 1 and engine.peek_event().time == 6
    engine.run()
    assert engine.finalized
    evidence(
        "T18", action=action, denied=asdict(denied), preexisting_operation=admitted.operation_id
    )


def test_p2_1b_t19_blocked_emergence_then_retry(facility: Facility) -> None:
    engine = BufferTrace(12, facility)
    engine.register_parked_robot(1, "B1")
    external(engine, 2, portal(facility, exit_side=True))
    engine.schedule_buffer_exit(2, 1, "B1", 3)
    engine.schedule_motion_change(6, ROBOT, 2, (2, 0), 7)
    engine.step()
    engine.step()
    blocked = inspect(engine, 1)
    assert blocked["time"] == 5 and blocked["outcome"] == BufferStatus.BLOCKED
    assert blocked["lifecycle"] == RobotLifecycle.EXITING and blocked["position"] is None
    assert blocked["members"] == [1] and blocked["used"] == 1 and blocked["exiting"] == 1
    assert len(engine.membership) == 1
    engine.schedule_emergence_retry(8, 1, "B1")
    engine.step()
    engine.step()
    assert engine.current_time == 7 and engine.inspect_buffer("B1").used_capacity == 1
    engine.step()
    emerged = inspect(engine, 1)
    assert emerged["time"] == 8 and emerged["outcome"] == BufferStatus.EMERGED
    assert emerged["used"] == 0 and emerged["position"] == portal(facility, exit_side=True)
    assert [(time, enters) for time, _, _, _, enters in engine.membership] == [
        (0, True),
        (8, False),
    ]
    engine.run()
    evidence("T19", stages=[blocked, emerged], memberships=engine.membership)


@pytest.mark.parametrize("kind", [ROBOT, PEDESTRIAN])
@pytest.mark.parametrize("outside", [False, True])
def test_p2_1b_t19_threshold_contact(facility: Facility, kind: int, outside: bool) -> None:
    engine = BufferTrace(10, facility)
    engine.register_parked_robot(1, "B1")
    x, y = portal(facility, exit_side=True)
    physical = facility.physical
    threshold = physical.robot_separation if kind == ROBOT else physical.pedestrian_separation
    # Choose a representable point at exact binary64 Euclidean distance R.
    qx = x - threshold
    correction = sqrt(max(0.0, threshold**2 - (qx - x) ** 2))
    obstacle = (qx - 0.1, y) if outside else (qx, y + correction)
    separation = dist(obstacle, (x, y))
    if outside:
        assert separation > threshold
    else:
        assert separation == threshold
    external(engine, 2, obstacle, kind=kind)
    engine.schedule_buffer_exit(2, 1, "B1", 3)
    engine.step()
    engine.step()
    outcome = engine.last_buffer_outcome
    assert outcome is not None
    assert outcome.status == (BufferStatus.EMERGED if outside else BufferStatus.BLOCKED)
    assert engine.inspect_buffer("B1").used_capacity == int(not outside)
    engine.run()
    evidence(
        "T19", kind=kind, threshold=threshold, actual_distance=separation, outcome=outcome.status
    )


def test_p2_1b_t20_preserves_generation_across_parking(facility: Facility) -> None:
    engine = BufferTrace(20, facility)
    external(engine, 1, portal(facility), end=15)
    initial = inspect(engine, 1)
    engine.schedule_buffer_entry(2, 1, "B1", 2)
    engine.schedule_buffer_exit(5, 1, "B1", 2)
    engine._schedule(18, 50, 99, None)
    stages = [initial]
    for _ in range(4):
        engine.step()
        stages.append(inspect(engine, 1))
    assert [s["generation"] for s in stages] == [0, 1, 1, 1, 2]
    assert [s["lifecycle"] for s in stages] == [
        RobotLifecycle.EXTERNAL,
        RobotLifecycle.ENTERING,
        RobotLifecycle.PARKED,
        RobotLifecycle.EXITING,
        RobotLifecycle.EXTERNAL,
    ]
    previous = engine.inspect_entity(ROBOT, 1)
    assert engine.peek_event().time == 15
    engine.step()
    assert engine.stale_checks == [(15, 7)]
    assert engine.epochs[-1] == (7, 18) and engine.inspect_entity(ROBOT, 1) is previous
    engine.run()
    evidence("T20", stages=stages, stale=engine.stale_checks, advances=engine.epochs)


def test_p2_1b_t21_duplicate_old_completion_is_stale(facility: Facility) -> None:
    engine = BufferTrace(15, facility)
    external(engine, 1, portal(facility))
    external(engine, 2, portal(facility))
    engine.schedule_buffer_entry(1, 1, "B1", 1)
    engine.step()
    original = engine.peek_event()
    engine._schedule(7, 30, EventKind.BUFFER_COMPLETION, original.payload)
    engine.schedule_buffer_entry(6, 2, "B1", 4)
    engine.step()
    first_complete = inspect(engine, 1)
    assert first_complete["used"] == 1 and first_complete["members"] == [1]
    engine.step()
    old_membership = engine.membership.copy()
    second_admitted = engine.last_buffer_outcome
    assert second_admitted is not None and second_admitted.operation_id == 1
    assert engine.inspect_buffer("B1").used_capacity == 2
    engine.step()
    assert engine.stale_checks == [(7, 6)] and engine.epochs[-1] == (6, 10)
    assert engine.membership[:-1] == old_membership and engine.membership[-1][2] == 2
    assert engine.inspect_buffer("B1").used_capacity == 2 and engine.inspect_buffer(
        "B1"
    ).members == {1, 2}
    engine.run()
    evidence(
        "T21",
        stale=engine.stale_checks,
        memberships=engine.membership,
        admitted_operation=second_admitted.operation_id,
    )


def test_p2_1b_t22_horizon_interrupts_operations(facility: Facility) -> None:
    entering = BufferTrace(8, facility)
    external(entering, 1, portal(facility))
    entering.schedule_buffer_entry(2, 1, "B1", 10)
    entering.run()
    a = inspect(entering, 1)
    assert a["time"] == 8 and a["lifecycle"] == RobotLifecycle.ENTERING
    assert a["used"] == 1 and a["members"] == [] and a["position"] == portal(facility)
    assert realized(entering) == [(0, 0, 2), (1, 2, 8)] and entering.membership == []
    assert entering.peek_event().time == 12
    exiting = BufferTrace(8, facility)
    exiting.register_parked_robot(1, "B1")
    exiting.schedule_buffer_exit(2, 1, "B1", 10)
    exiting.run()
    b = inspect(exiting, 1)
    assert b["time"] == 8 and b["lifecycle"] == RobotLifecycle.EXITING
    assert b["used"] == 1 and b["members"] == [1] and b["position"] is None
    assert len(exiting.membership) == 1 and exiting.membership[0][4]
    assert exiting.retired == [] and exiting.peek_event().time == 12
    evidence(
        "T22",
        entry=a,
        entry_retired=realized(entering),
        exit=b,
        exit_memberships=exiting.membership,
    )


def test_p2_1b_t23_initial_parking_membership(facility: Facility) -> None:
    engine = BufferTrace(10, facility)
    for robot in range(4):
        engine.register_parked_robot(robot, "B1")
    with pytest.raises(ValueError, match="full"):
        engine.register_parked_robot(4, "B1")
    assert engine.inspect_buffer("B1").used_capacity == engine.entity_count == 4
    assert [row[:3] for row in engine.membership] == [(0, None, robot) for robot in range(4)]
    assert all(entered for _, _, _, _, entered in engine.membership)
    assert all(engine.inspect_entity(ROBOT, i).current_trajectory is None for i in range(4))
    assert engine.counters.trajectory_installations == 0
    engine.schedule_buffer_exit(2, 0, "B1", 1)
    engine.run()
    assert engine.inspect_entity(ROBOT, 0).generation == 0
    assert engine.inspect_buffer("B1").used_capacity == 3
    evidence("T23", memberships=engine.membership, first_emergence=inspect(engine, 0))


def assert_buffer_invariants(
    engine: BufferTrace, facility: Facility, robots: tuple[int, ...]
) -> None:
    seen = set()
    categories = {
        RobotLifecycle.ENTERING: lambda b: {b.entering} - {None},
        RobotLifecycle.PARKED: lambda b: set(b.parked),
        RobotLifecycle.EXITING: lambda b: {b.exiting} - {None},
    }
    for resource in facility.buffers:
        buffer = engine.inspect_buffer(resource.identifier)
        local = set()
        for lifecycle, ids in categories.items():
            for robot_id in ids(buffer):
                entity = engine.inspect_entity(ROBOT, robot_id)
                assert robot_id not in seen and robot_id not in local
                assert entity.buffer_id == resource.identifier and entity.lifecycle == lifecycle
                local.add(robot_id)
        expected = {
            i for i in robots if engine.inspect_entity(ROBOT, i).buffer_id == resource.identifier
        }
        assert local == expected and buffer.used_capacity == len(local) <= buffer.capacity
        seen.update(local)
    for robot_id in robots:
        entity = engine.inspect_entity(ROBOT, robot_id)
        segment = entity.current_trajectory
        if entity.lifecycle in (RobotLifecycle.PARKED, RobotLifecycle.EXITING):
            assert segment is None
        else:
            assert segment is not None and segment.t0 <= engine.current_time <= segment.t_end
            if entity.lifecycle == RobotLifecycle.ENTERING:
                assert entity.buffer_id is not None and segment.velocity == (0, 0)
                assert engine.position_of(ROBOT, robot_id) == portal(facility, entity.buffer_id)
            else:
                assert robot_id not in seen and entity.buffer_id is None


def test_p2_1b_t24_membership_consistency(facility: Facility) -> None:
    engine = BufferTrace(210, facility)
    robots = (1, 2, 3)
    b1, b2 = facility.buffers[:2]
    route = shortest_distances(facility.robot).route(b1.exit, b2.entrance)
    assert route is not None
    edge_ids = tuple(edge.identifier for edge in route.edges)
    travel = fsum(edge.length for edge in route.edges) / facility.physical.robot_speed
    assert travel + 2 < 60
    for i, robot in enumerate(robots):
        external(engine, robot, portal(facility))
        engine.schedule_buffer_entry(1 + 3 * i, robot, "B1", 1)
        exit_time = 10 + 60 * i
        engine.schedule_buffer_exit(exit_time, robot, "B1", 1)
        engine.schedule_route(exit_time + 1, ROBOT, robot, edge_ids)
        engine.schedule_buffer_entry(exit_time + 2 + travel, robot, "B2", 1)
    maxima = [0, 0]
    while engine.step() is not None:
        assert_buffer_invariants(engine, facility, robots)
        for i, name in enumerate(("B1", "B2")):
            maxima[i] = max(maxima[i], engine.inspect_buffer(name).used_capacity)
    assert engine.inspect_buffer("B1").used_capacity == 0
    assert engine.inspect_buffer("B2").members == set(robots)
    assert len(engine.membership) == 9
    evidence(
        "T24",
        memberships=engine.membership,
        peaks=maxima,
        counters=asdict(engine.counters),
        lifecycle=asdict(engine.lifecycle_counters),
        final_B2=sorted(engine.inspect_buffer("B2").members),
    )


def test_full_buffer_denial_without_active_entry(facility: Facility) -> None:
    engine = BufferTrace(10, facility)
    for i in range(4):
        engine.register_parked_robot(i, "B1")
    external(engine, 4, portal(facility))
    engine.schedule_buffer_entry(2, 4, "B1", 2)
    engine.step()
    assert (
        engine.last_buffer_outcome is not None
        and engine.last_buffer_outcome.status == BufferStatus.FULL
    )
    assert engine.inspect_buffer("B1").used_capacity == 4 and engine.calendar_size == 0
    engine.run()
