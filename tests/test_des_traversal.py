from dataclasses import asdict, replace
from math import dist, fsum, hypot
from types import MappingProxyType

import pytest

from autonomy_at_scale.des import (
    PEDESTRIAN,
    ROBOT,
    WAYPOINT_TOLERANCE,
    ScriptedRoute,
    SimulatorIntegrityError,
)
from autonomy_at_scale.event_calendar import Event
from autonomy_at_scale.facility import Edge, EmbeddedGraph, Facility, Vertex, build_facility
from autonomy_at_scale.facility_diagnostics import diagnose_od, shortest_distances
from autonomy_at_scale.trajectory import Position2D, TrajectorySegment, position_at
from test_des_lifecycle import RetirementTrace, evidence, realized

PROBE = 99


class TraversalTrace(RetirementTrace):
    def _dispatch(self, event: Event) -> None:
        if event.kind != PROBE:
            super()._dispatch(event)


@pytest.fixture(scope="module")
def actual_facility() -> Facility:
    return build_facility()


def embedded(
    points: dict[str, Position2D], directions: tuple[tuple[str, str], ...]
) -> EmbeddedGraph:
    vertices = {name: Vertex(name, point, "fixture", True) for name, point in points.items()}
    edges = tuple(
        Edge(f"{a}>{b}", a, b, dist(points[a], points[b]), None, "fixture") for a, b in directions
    )
    return EmbeddedGraph(MappingProxyType(vertices), edges)


@pytest.fixture
def analytical_facility(actual_facility: Facility) -> Facility:
    robot = embedded(
        {"U": (0, 0), "V": (3, 0), "W": (3, 4), "X": (8, 0), "Y": (9, 0)},
        (("U", "V"), ("V", "W"), ("X", "Y")),
    )
    pedestrian = embedded({"p0": (0, 0), "p1": (1, 1)}, (("p0", "p1"),))
    return replace(actual_facility, robot=robot, pedestrian=pedestrian)


def stationary(
    engine: RetirementTrace, kind: int, entity: int, position: Position2D
) -> TrajectorySegment:
    segment = TrajectorySegment(engine.current_time, position, (0, 0), engine.horizon, 0)
    engine.register_entity(kind, entity, segment)
    return segment


def test_p2_1b_t07_analytical_graph_traversal(analytical_facility: Facility) -> None:
    engine = TraversalTrace(0, 8, facility=analytical_facility)
    stationary(engine, ROBOT, 0, (0, 0))
    engine.schedule_route(0, ROBOT, 0, ("U>V", "V>W"))
    engine._schedule(4, 20, PROBE, None)
    engine.step()
    first = engine.inspect_entity(ROBOT, 0).current_trajectory
    assert first is not None and first.t_end - first.t0 == 2
    engine.step()
    second = engine.inspect_entity(ROBOT, 0).current_trajectory
    assert second is not None and second.t0 == 2 and second.generation == first.generation + 1
    assert second.velocity == (0, 1.5)
    assert second.t_end - second.t0 == pytest.approx(8 / 3)
    assert engine.current_time == 2 and engine.position_of(ROBOT, 0) == (3, 0)
    engine.step()
    halfway = engine.position_of(ROBOT, 0)
    assert engine.current_time == 4 and halfway == pytest.approx((3, 3))
    engine.step()
    arrival = engine.current_time
    assert arrival == pytest.approx(14 / 3) and engine.position_of(ROBOT, 0) == (3, 4)
    assert [segment for _, segment, _ in engine.retired[1:]] == [first, second]
    distance = fsum(
        hypot(*segment.velocity) * (end - segment.t0) for _, segment, end in engine.retired[1:]
    )
    assert distance == pytest.approx(7)
    engine.run()
    evidence(
        "T07",
        edge_durations=(2, second.t_end - second.t0),
        at_4=halfway,
        arrival=arrival,
        final=engine.position_of(ROBOT, 0),
        travel=distance,
        retirements=realized(engine),
    )


def test_p2_1b_t08_invalid_routes_and_network_isolation(analytical_facility: Facility) -> None:
    engine = TraversalTrace(0, 8, facility=analytical_facility)
    robot = stationary(engine, ROBOT, 0, (0, 0))
    pedestrian = stationary(engine, PEDESTRIAN, 0, (0, 0))
    for kind, route in (
        (ROBOT, ("absent",)),
        (ROBOT, ("U>V", "X>Y")),
        (ROBOT, ("V>U",)),
        (ROBOT, ("p0>p1",)),
        (PEDESTRIAN, ("U>V",)),
    ):
        with pytest.raises(ValueError):
            engine.schedule_route(0, kind, 0, route)
        assert engine.calendar_size == 0 and engine._routes == {}
        assert engine.inspect_entity(ROBOT, 0).current_trajectory is robot
        assert engine.inspect_entity(PEDESTRIAN, 0).current_trajectory is pedestrian
    engine.schedule_route(0, ROBOT, 0, ("V>W",))
    with pytest.raises(SimulatorIntegrityError, match="different physical waypoint"):
        engine.step()
    assert engine.inspect_entity(ROBOT, 0).current_trajectory is robot
    assert engine.inspect_entity(ROBOT, 0).generation == 0 and engine._routes == {}
    assert engine.lifecycle_counters.trajectory_retirements == 0
    evidence("T08", structure_rejected=5, waypoint_rejected=1, generation=0)


def test_p2_1b_t09_long_run_waypoint_consistency(actual_facility: Facility) -> None:
    points = {"a": (0.1, 0.2), "b": (3.7, 2.5), "c": (-1.2, 4.7)}
    graph = embedded(points, (("a", "b"), ("b", "c"), ("c", "a")))
    engine = TraversalTrace(0, 20_000, facility=replace(actual_facility, robot=graph))
    stationary(engine, ROBOT, 0, points["a"])
    engine.schedule_route(0, ROBOT, 0, ("a>b", "b>c", "c>a") * 1000)
    engine.step()
    maximum = 0.0
    for destination in ("b", "c", "a") * 1000:
        previous = engine.inspect_entity(ROBOT, 0).current_trajectory
        assert previous is not None
        engine.step()
        endpoint = position_at(previous, engine.current_time)
        discrepancy = dist(endpoint, points[destination])
        maximum = max(maximum, discrepancy)
        assert discrepancy <= WAYPOINT_TOLERANCE
        assert engine.position_of(ROBOT, 0) == points[destination]
        assert engine.retired[-1][1] is previous and engine.retired[-1][2] == engine.current_time
    expected = 1000 * (hypot(3.6, 2.3) + hypot(4.9, 2.2) + hypot(1.3, 4.5)) / 1.5
    # 3000 binary64 additions, each with absolute epoch below 20,000 s.
    arrival = engine.current_time
    assert arrival == pytest.approx(expected, rel=0, abs=1e-8)
    assert engine.position_of(ROBOT, 0) == points["a"] and not engine._routes
    engine.run()
    evidence(
        "T09",
        loops=1000,
        graph_edges=3000,
        arrival=arrival,
        expected=expected,
        max_discrepancy=maximum,
        final=engine.position_of(ROBOT, 0),
        counters=asdict(engine.counters),
        lifecycle=asdict(engine.lifecycle_counters),
    )


def test_p2_1b_t10_horizon_truncates_edge(analytical_facility: Facility) -> None:
    engine = TraversalTrace(0, 3, facility=analytical_facility)
    stationary(engine, ROBOT, 0, (0, 0))
    engine.schedule_route(0, ROBOT, 0, ("U>V", "V>W"))
    engine.step()
    first = engine.step()
    assert first is not None and first.time == 2
    assert engine.position_of(ROBOT, 0) == (3, 0)
    assert engine.step() is None and engine.current_time == 3
    assert engine.position_of(ROBOT, 0) == (3, 1.5) and not engine._routes
    assert engine.counters.valid_events_processed == 2
    assert realized(engine) == [(0, 0, 0), (1, 0, 2), (2, 2, 3)]
    evidence("T10", final=engine.position_of(ROBOT, 0), retirements=realized(engine))


def test_p2_1b_t11_interrupted_route_does_not_resume(analytical_facility: Facility) -> None:
    engine = TraversalTrace(0, 8, facility=analytical_facility)
    stationary(engine, ROBOT, 0, (0, 0))
    engine.schedule_route(0, ROBOT, 0, ("U>V", "V>W"))
    engine.schedule_motion_change(1, ROBOT, 0, (0, 0), 8)
    engine._schedule(3, 20, PROBE, None)
    engine.step()
    engine.step()
    assert engine.position_of(ROBOT, 0) == (1.5, 0) and not engine._routes
    assert engine.peek_event().time == 2
    engine.step()
    assert engine.stale_checks == [(2, 1)] and engine.position_of(ROBOT, 0) == (1.5, 0)
    with pytest.raises(SimulatorIntegrityError, match="different physical waypoint"):
        engine._start_route(ScriptedRoute((ROBOT, 0), ("V>W",)))
    engine.run()
    assert engine.position_of(ROBOT, 0) == (1.5, 0)
    assert realized(engine) == [(0, 0, 0), (1, 0, 1), (2, 1, 8)]
    evidence(
        "T11",
        final=engine.position_of(ROBOT, 0),
        stale=engine.stale_checks,
        retirements=realized(engine),
    )


def test_p2_1b_t12_actual_facility_routes(actual_facility: Facility) -> None:
    geometry = (
        actual_facility.workspace.wkb,
        actual_facility.robot_space.wkb,
        actual_facility.pedestrian_space.wkb,
    )
    robot, _ = diagnose_od(actual_facility).routes[("receiving", "A")]
    pedestrian = shortest_distances(actual_facility.pedestrian).route(
        "p/receiving", "p/staff_entrance"
    )
    assert pedestrian is not None
    for kind, graph, speed, route in (
        (ROBOT, actual_facility.robot, actual_facility.physical.robot_speed, robot),
        (
            PEDESTRIAN,
            actual_facility.pedestrian,
            actual_facility.physical.pedestrian_speed,
            pedestrian,
        ),
    ):
        engine = TraversalTrace(0, 200, facility=actual_facility)
        stationary(engine, kind, 0, graph.vertices[route.source].position)
        ids = tuple(edge.identifier for edge in route.edges)
        assert all(edge in graph.edges for edge in route.edges)
        engine.schedule_route(0, kind, 0, ids)
        engine.step()
        for edge in route.edges:
            assert engine.step() is not None
            assert engine.position_of(kind, 0) == graph.vertices[edge.destination].position
        arrival = engine.current_time
        expected = fsum(edge.length for edge in route.edges) / speed
        assert arrival == pytest.approx(expected, rel=0, abs=1e-10)
        engine.run()
        assert engine.position_of(kind, 0) == graph.vertices[route.destination].position
        evidence(
            "T12",
            kind=kind,
            edge_ids=ids,
            length=fsum(e.length for e in route.edges),
            arrival=arrival,
        )
    assert geometry == (
        actual_facility.workspace.wkb,
        actual_facility.robot_space.wkb,
        actual_facility.pedestrian_space.wkb,
    )
    assert actual_facility == build_facility()


def test_p2_1b_t13_wait_permissions(actual_facility: Facility) -> None:
    engine = TraversalTrace(0, 10, facility=actual_facility)
    robot = actual_facility.robot
    dock = robot.vertices[actual_facility.docks[0].vertex]
    checkpoint = next(v for v in robot.vertices.values() if v.role == "crossing_entry")
    stationary(engine, ROBOT, 0, dock.position)
    forbidden = stationary(engine, ROBOT, 1, checkpoint.position)
    engine.schedule_wait(0, ROBOT, 0, dock.identifier, 5)
    with pytest.raises(ValueError, match="prohibited"):
        engine.schedule_wait(0, ROBOT, 1, checkpoint.identifier, 5)
    assert engine.calendar_size == 1
    engine.step()
    segment = engine.inspect_entity(ROBOT, 0).current_trajectory
    assert segment is not None and (segment.t0, segment.t_end, segment.velocity) == (0, 5, (0, 0))
    engine.step()
    assert engine.current_time == 5 and engine.position_of(ROBOT, 0) == dock.position
    assert engine.inspect_entity(ROBOT, 1).current_trajectory is forbidden
    assert engine.calendar_size == 0
    engine.run()
    evidence("T13", dock=dock.identifier, prohibited=checkpoint.identifier, completed_at=5)


def test_full_edge_arrival_exactly_at_horizon(analytical_facility: Facility) -> None:
    engine = TraversalTrace(0, 2, facility=analytical_facility)
    stationary(engine, ROBOT, 0, (0, 0))
    engine.schedule_route(0, ROBOT, 0, ("U>V", "V>W"))
    engine.run()
    assert engine.position_of(ROBOT, 0) == (3, 0)
    assert engine.counters.valid_events_processed == 2
    assert realized(engine) == [(0, 0, 0), (1, 0, 2), (2, 2, 2)]
    assert not engine._routes
