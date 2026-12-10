import json
from dataclasses import asdict

import pytest

from autonomy_at_scale.des import (
    PEDESTRIAN,
    ROBOT,
    DESEngine,
    EntityIdentity,
    EventKind,
    SimulatorIntegrityError,
    TrajectoryCompletion,
)
from autonomy_at_scale.event_calendar import Event
from autonomy_at_scale.facility import Facility
from autonomy_at_scale.trajectory import TrajectorySegment, position_at


def evidence(test: str, **observed: object) -> None:
    print("P21B_EVIDENCE " + json.dumps({"test": test, **observed}, sort_keys=True))


class RetirementTrace(DESEngine):
    def __init__(self, start: float, horizon: float, *, facility: Facility | None = None) -> None:
        super().__init__(start, horizon, facility=facility)
        self.retired: list[tuple[EntityIdentity, TrajectorySegment, float]] = []
        self.epochs: list[tuple[float, float]] = []
        self.stale_checks: list[tuple[float, float]] = []

    def _retire_trajectory(
        self, identity: EntityIdentity, segment: TrajectorySegment, actual_end: float
    ) -> None:
        super()._retire_trajectory(identity, segment, actual_end)
        self.retired.append((identity, segment, actual_end))

    def _advance_to(self, time: float) -> None:
        self.epochs.append((self.current_time, time))
        super()._advance_to(time)

    def _is_stale(self, event: Event) -> bool:
        stale = super()._is_stale(event)
        if stale:
            self.stale_checks.append((event.time, self.current_time))
        return stale


def realized(engine: RetirementTrace) -> list[tuple[int, float, float]]:
    return [(segment.generation, segment.t0, end) for _, segment, end in engine.retired]


def test_p2_1b_t02_pedestrian_lifecycle() -> None:
    engine = RetirementTrace(0, 20)
    engine.register_entity(ROBOT, 0, TrajectorySegment(0, (3, 4), (0, 0), 20, 0))
    engine.schedule_pedestrian_spawn(2, (0, 0), (1, 2), 15)
    engine.schedule_motion_change(18, ROBOT, 0, (0, 0), 20)
    with pytest.raises(KeyError):
        engine.inspect_entity(PEDESTRIAN, 0)
    assert engine.active_pedestrian_count == 0 and engine._next_pedestrian_id == 0
    engine.step()
    assert engine.current_time == 2 and engine.inspect_entity(PEDESTRIAN, 0).generation == 0
    engine.schedule_pedestrian_despawn(6, 0)
    engine.step()
    with pytest.raises(KeyError):
        engine.position_of(PEDESTRIAN, 0)
    assert engine.active_pedestrian_count == 0
    identity, segment, end = engine.retired[0]
    assert identity == (PEDESTRIAN, 0) and (segment.t0, end) == (2, 6)
    assert position_at(segment, end) == (4, 8)
    assert engine.peek_event().time == 15
    engine.step()
    assert engine.stale_checks == [(15, 6)]
    assert engine.epochs == [(0, 2), (2, 6), (6, 18)]
    assert engine.current_time == 18
    engine.run()
    evidence(
        "T02",
        departure_position=(4, 8),
        realized=(2, 6),
        stale_checks=engine.stale_checks,
        advances=engine.epochs,
        lifecycle=asdict(engine.lifecycle_counters),
    )


def test_p2_1b_t03_retired_and_invalid_reference() -> None:
    engine = RetirementTrace(0, 20)
    robot = TrajectorySegment(0, (3, 4), (0, 0), 20, 0)
    engine.register_entity(ROBOT, 0, robot)
    engine.schedule_pedestrian_spawn(2, (0, 0), (1, 0), 20)
    engine.step()
    engine.schedule_pedestrian_despawn(6, 0)
    engine.step()
    for identifier, time in ((0, 9), (1, 10)):
        engine._schedule(
            time,
            10,
            EventKind.TRAJECTORY_COMPLETION,
            TrajectoryCompletion(PEDESTRIAN, identifier, 0),
        )
    with pytest.raises(SimulatorIntegrityError, match="unregistered entity"):
        engine.step()
    assert engine.stale_checks == [(9, 6)] and engine.current_time == 6
    assert engine.inspect_entity(ROBOT, 0).current_trajectory is robot
    assert engine._initial_pedestrians == set() and engine._next_pedestrian_id == 1
    evidence("T03", stale=engine.stale_checks, invalid_id=1, clock=engine.current_time)


def test_p2_1b_t04_bounded_dynamic_ids() -> None:
    engine = DESEngine(0, 20_000)
    for identifier in range(10_000):
        engine.schedule_pedestrian_spawn(2 * identifier, (0, 0), (0, 0), 20_000)
        engine.step()
        assert engine.active_pedestrian_count == engine.entity_count == 1
        assert engine.inspect_entity(PEDESTRIAN, identifier).entity_id == identifier
        engine.schedule_pedestrian_despawn(2 * identifier + 1, identifier)
        engine.step()
        assert engine.active_pedestrian_count == engine.entity_count == 0
    engine.run()
    counters = engine.lifecycle_counters
    assert (
        counters.pedestrian_spawns,
        counters.pedestrian_departures,
        counters.peak_active_pedestrians,
        counters.trajectory_retirements,
    ) == (10_000, 10_000, 1, 10_000)
    assert engine._first_dynamic_pedestrian == 0 and engine._next_pedestrian_id == 10_000
    assert engine._initial_pedestrians == set() and engine._entities == {}
    assert {
        key
        for key, value in vars(engine).items()
        if not isinstance(value, (int, float, type(None)))
    } == {
        "_calendar",
        "_entities",
        "_initial_pedestrians",
        "_routes",
        "_monitor",
        "_buffers",
    }
    evidence(
        "T04",
        lifecycle=asdict(counters),
        execution=asdict(engine.counters),
        last_id=9999,
        calendar=engine.calendar_size,
        initial_ids=len(engine._initial_pedestrians),
    )


def test_p2_1b_t05_retirement_of_replacement_completion_and_horizon() -> None:
    engine = RetirementTrace(0, 12)
    engine.register_entity(ROBOT, 0, TrajectorySegment(0, (0, 0), (1, 0), 10, 0))
    engine.schedule_motion_change(3, ROBOT, 0, (0, 2), 7)
    engine.run()
    assert realized(engine) == [(0, 0, 3), (1, 3, 7), (2, 7, 12)]
    for (_, preceding, end), (_, following, _) in zip(
        engine.retired[:-1], engine.retired[1:], strict=True
    ):
        assert position_at(preceding, end) == following.x0
    assert engine.position_of(ROBOT, 0) == (3, 8)
    assert engine.stale_checks == [(10, 7)]
    evidence(
        "T05",
        retirements=realized(engine),
        stale_checks=engine.stale_checks,
        final=engine.position_of(ROBOT, 0),
    )


def test_p2_1b_t06_zero_duration_and_terminal_inspection() -> None:
    engine = RetirementTrace(0, 10)
    engine.register_entity(ROBOT, 0, TrajectorySegment(0, (0, 0), (1, 0), 10, 0))
    engine.schedule_motion_change(4, ROBOT, 0, (5, 0), 4)
    engine.run()
    assert realized(engine) == [(0, 0, 4), (1, 4, 4), (2, 4, 10)]
    for _ in range(3):
        assert engine.position_of(ROBOT, 0) == (4, 0)
        assert engine.inspect_entity(ROBOT, 0).generation == 2
    assert engine.lifecycle_counters.trajectory_retirements == 3
    assert len({id(record[1]) for record in engine.retired}) == 3
    evidence("T06", retirements=realized(engine), final=engine.position_of(ROBOT, 0))


def test_sparse_initial_ids_and_zero_duration_spawn() -> None:
    engine = RetirementTrace(0, 5)
    for initial in (2, 8):
        engine.register_entity(PEDESTRIAN, initial, TrajectorySegment(0, (0, 0), (0, 0), 5, 0))
    engine.schedule_pedestrian_spawn(1, (0, 0), (2, 3), 1)
    engine.step()
    assert engine.inspect_entity(PEDESTRIAN, 9).generation == 1
    assert engine.position_of(PEDESTRIAN, 9) == (0, 0)
    assert engine.calendar_size == 0
    engine.schedule_pedestrian_despawn(2, 2)
    engine.step()
    assert engine._is_stale(
        Event(3, 10, 99, EventKind.TRAJECTORY_COMPLETION, TrajectoryCompletion(PEDESTRIAN, 2, 0))
    )
    with pytest.raises(SimulatorIntegrityError, match="unregistered"):
        engine._is_stale(
            Event(
                3, 10, 99, EventKind.TRAJECTORY_COMPLETION, TrajectoryCompletion(PEDESTRIAN, 3, 0)
            )
        )
    engine.run()
