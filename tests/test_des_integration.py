"""Deterministic facility script reusable by subsequent integration tests."""

from dataclasses import asdict
from itertools import accumulate
from math import fsum

import pytest

from autonomy_at_scale.des import PEDESTRIAN, ROBOT, EventKind, RobotLifecycle
from autonomy_at_scale.facility import Facility, build_facility
from autonomy_at_scale.facility_diagnostics import shortest_distances
from autonomy_at_scale.trajectory import position_at
from test_des_buffers import BufferTrace, assert_buffer_invariants, external
from test_des_lifecycle import evidence


def execute_facility_scenario(facility: Facility) -> dict[str, object]:
    horizon = 90.0
    engine = BufferTrace(horizon, facility)
    graph = facility.robot
    buffer = next(item for item in facility.buffers if item.identifier == "B1")
    receiving = next(dock.vertex for dock in facility.docks if dock.terminal == "receiving")
    fabrication = next(dock.vertex for dock in facility.docks if dock.terminal == "A")
    distances = shortest_distances(graph)
    entrance_route = distances.route(receiving, buffer.entrance)
    late_route = distances.route(fabrication, receiving)
    assert entrance_route is not None and late_route is not None
    routes = [entrance_route, late_route]
    speed = facility.physical.robot_speed
    first = late_route.edges[0]
    first_source = graph.vertices[first.source].position
    first_destination = graph.vertices[first.destination].position
    late_start = horizon - first.length / speed / 2
    partial_position = tuple(
        (a + b) / 2 for a, b in zip(first_source, first_destination, strict=True)
    )
    waypoint_times = [
        10 + length / speed for length in accumulate(e.length for e in entrance_route.edges)
    ]
    arrival = 10 + fsum(e.length for e in entrance_route.edges) / speed
    entry = arrival + 1
    assert waypoint_times[0] > 10.25 and entry + 2 < late_start

    external(engine, 1, graph.vertices[receiving].position, end=10.25)
    external(engine, 2, graph.vertices[fabrication].position)
    engine.register_parked_robot(3, "B1")
    engine.schedule_buffer_exit(2, 3, "B1", 3)
    engine.schedule_wait(5, ROBOT, 3, buffer.exit, horizon - 5)
    engine.schedule_pedestrian_spawn(
        2, facility.pedestrian.vertices["p/staff_entrance"].position, (0, 0), 30
    )
    engine.schedule_route(10, ROBOT, 1, tuple(e.identifier for e in entrance_route.edges))
    engine.schedule_buffer_entry(entry, 1, "B1", 2)
    engine.schedule_route(late_start, ROBOT, 2, tuple(e.identifier for e in late_route.edges))

    expected = sorted(
        [
            (2, 20, "PEDESTRIAN_SPAWN"),
            (2, 50, "BUFFER_REQUEST"),
            (5, 30, "BUFFER_COMPLETION"),
            (5, 50, "SCRIPTED_WAIT"),
            (6, 20, "PEDESTRIAN_DESPAWN"),
            (10, 50, "SCRIPTED_ROUTE"),
            *((t, 10, "TRAJECTORY_COMPLETION") for t in waypoint_times),
            (entry, 50, "BUFFER_REQUEST"),
            (entry + 2, 30, "BUFFER_COMPLETION"),
            (late_start, 50, "SCRIPTED_ROUTE"),
        ]
    )
    observed = []
    occupancy = []
    while (event := engine.step()) is not None:
        observed.append((engine.current_time, event.precedence, EventKind(event.kind).name))
        if event.kind == EventKind.PEDESTRIAN_SPAWN:
            assert engine.inspect_entity(PEDESTRIAN, 0).generation == 0
            engine.schedule_pedestrian_despawn(6, 0)
        assert_buffer_invariants(engine, facility, (1, 2, 3))
        snapshot = engine.inspect_buffer("B1")
        occupancy.append(
            (engine.current_time, snapshot.entering, sorted(snapshot.parked), snapshot.exiting)
        )
    assert len(observed) == len(expected)
    for actual, reference in zip(observed, expected, strict=True):
        assert actual[0] == pytest.approx(reference[0], abs=1e-10, rel=0)
        assert actual[1:] == reference[1:]
    assert engine.current_time == horizon and engine.finalized
    assert engine.entity_count == 3 and engine.active_pedestrian_count == 0
    assert engine.inspect_buffer("B1").members == {1}
    assert engine.stale_checks == [(10.25, 10), (30, max(t for t, _, _ in observed if t < 30))]
    assert engine.membership == [
        (0, None, 3, "B1", True),
        (5, 9, 3, "B1", False),
        (entry + 2, len(entrance_route.edges) + 10, 1, "B1", True),
    ]
    assert engine.position_of(ROBOT, 2) == pytest.approx(partial_position, abs=1e-10, rel=0)
    assert engine.position_of(ROBOT, 3) == graph.vertices[buffer.exit].position
    expected_generations = len(entrance_route.edges) + 2, 1, 1
    terminal = [engine.inspect_entity(ROBOT, i) for i in (1, 2, 3)]
    assert tuple(entity.generation for entity in terminal) == expected_generations
    assert [entity.lifecycle for entity in terminal] == [
        RobotLifecycle.PARKED,
        RobotLifecycle.EXTERNAL,
        RobotLifecycle.EXTERNAL,
    ]
    retirements = [
        (identity, segment.generation, segment.t0, end, position_at(segment, end))
        for identity, segment, end in engine.retired
    ]
    assert (
        len(retirements)
        == engine.counters.trajectory_installations
        == len(entrance_route.edges) + 8
    )
    assert len({(identity, gen) for identity, gen, *_ in retirements}) == len(retirements)
    assert [identity for identity, _, _, end, _ in retirements if end == horizon] == [
        (ROBOT, 2),
        (ROBOT, 3),
    ]
    assert not engine._routes and not engine.calendar_size
    return {
        "routes": [[edge.identifier for edge in route.edges] for route in routes],
        "route_lengths": [fsum(edge.length for edge in route.edges) for route in routes],
        "horizon": horizon,
        "expected": expected,
        "observed": observed,
        "occupancy": occupancy,
        "stale": engine.stale_checks,
        "memberships": engine.membership,
        "terminal": [asdict(entity) for entity in terminal],
        "positions": {i: engine.position_of(ROBOT, i) for i in (2, 3)},
        "retirements": retirements,
        "counters": asdict(engine.counters),
        "lifecycle": asdict(engine.lifecycle_counters),
    }


def test_p2_1b_t25_integrated_deterministic_facility() -> None:
    facility = build_facility()
    first = execute_facility_scenario(facility)
    second = execute_facility_scenario(build_facility())
    assert first == second
    assert facility == build_facility()
    evidence("T25", **first)
