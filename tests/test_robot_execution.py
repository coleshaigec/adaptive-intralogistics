"""Analytical execution fixtures for P3.1."""

from dataclasses import replace
from math import log

import pytest

from autonomy_at_scale import production
from autonomy_at_scale.collision import first_contact_time
from autonomy_at_scale.des import PEDESTRIAN, ROBOT
from autonomy_at_scale.production import DeadlineShock
from autonomy_at_scale.robot_execution import (
    Control,
    Fleet,
    Movement,
)
from autonomy_at_scale.trajectory import TrajectorySegment
from test_des_traversal import embedded
from test_production import Driver, job, setup

CONTROL = Control(0.5, 0.5, 30, 1, 0.5, 2, 0.5, 2)


def segment(engine, kind, identifier, position, velocity=(0, 0)):
    engine.register_entity(
        kind, identifier, TrajectorySegment(0, position, velocity, engine.horizon, 0)
    )


def line_fixture(horizon=20, control=CONTROL):
    engine = Driver(horizon)
    graph = embedded({"A": (0, 0), "B": (100, 0)}, (("A", "B"), ("B", "A")))
    graph = replace(graph, edges=tuple(replace(e, infrastructure="ordinary") for e in graph.edges))
    return engine, Fleet(engine, graph, control)


def enlist(fleet, identifier, point):
    segment(fleet.engine, ROBOT, identifier, point)
    fleet.enlist(identifier)


@pytest.mark.parametrize(("duration", "violations"), [(10, 0), (11, 1)], ids=["T01", "T02"])
def test_p3_1_deadline_boundary(monkeypatch, duration, violations):
    engine, model = setup()
    monkeypatch.setattr(production, "sample_erlang", lambda *args: duration)
    model.release(job(deadline=10))
    model.start_operation(0)
    exact = []
    engine.at(10, lambda: exact.append(model.overdue()))
    engine.run()
    expected = 20 / log(2) * (2**0.1 - 1) if violations else 0
    assert exact == [0]
    assert model.completed == 1
    assert model.violations == violations
    assert model.costs().lateness == pytest.approx(expected)


def test_p3_1_t03_prospective_revision():
    engine, model = setup(10)
    model.release(job(deadline=20))
    model.schedule_shock(8, DeadlineShock(0, absolute=5))
    engine.run()
    assert model.violations == 1
    assert model.costs().lateness == pytest.approx(20 / log(2) * (2**0.5 - 2**0.3))


def test_p3_1_t08_concurrent_sparse_edge():
    engine, fleet = line_fixture(10)
    for i, x in enumerate((10, 20, 30)):
        enlist(fleet, i, (x, 0))
        fleet.submit(i, Movement("A>B", 10))
    engine.run()
    end = [fleet.status(i).longitudinal for i in range(3)]
    assert end == [20, 30, 40]
    assert fleet.admitted == fleet.clearances == 3
    assert fleet.stops == 0


def test_p3_1_t09_t10_analytical_following():
    engine, fleet = line_fixture(9)
    enlist(fleet, 0, (5, 0))
    enlist(fleet, 1, (10, 0))
    fleet.submit(0, Movement("A>B", 12))
    trace = []

    def validate_resume(engine):
        assert engine._trajectory((ROBOT, 0)).t0 == 5

    engine.at(3.5, lambda: trace.append((engine.current_time, fleet.status(0))))
    engine.at(5, lambda: fleet.submit(1, Movement("A>B", 10)))
    engine.at(6, lambda: trace.append((engine.current_time, fleet.status(0))))
    engine.at(6, lambda: validate_resume(engine))
    engine.run()
    assert trace[0][1].position == (8.5, 0)
    assert trace[0][1].velocity == (0, 0)
    assert trace[1][1].position == (9.5, 0)
    assert trace[1][1].velocity == (1, 0)
    assert fleet.stops == fleet.resumptions == 1
    assert engine.position_of(ROBOT, 1)[0] - engine.position_of(ROBOT, 0)[0] == 1.5
    print("T09/T10", [(t, state.position, state.velocity) for t, state in trace])


@pytest.mark.parametrize("conflict", [True, False], ids=["T12", "T13"])
def test_p3_1_intersection_arbitration(conflict):
    engine = Driver(15)
    x = 0 if conflict else 12
    graph = embedded(
        {"A": (-5, 0), "B": (5, 0), "C": (x, -5), "D": (x, 5)},
        (("A", "B"), ("C", "D")),
    )
    fleet = Fleet(engine, graph, CONTROL)
    enlist(fleet, 0, (-5, 0))
    enlist(fleet, 1, (x, -5))
    fleet.submit(1, Movement("C>D"))
    fleet.submit(0, Movement("A>B"))
    trace = []
    engine.at(1, lambda: trace.append(tuple(fleet.commitments)))
    engine.run()
    assert trace == [(0,) if conflict else (0, 1)]
    assert fleet.denied == int(conflict)
    assert fleet.clearances == (1 if conflict else 2)


def test_p3_1_t14_blocked_exit_is_atomic():
    engine = Driver(15)
    graph = embedded({"A": (0, 0), "B": (5, 0)}, (("A", "B"),))
    fleet = Fleet(engine, graph, CONTROL, narrow_edges=("A>B",))
    enlist(fleet, 0, (0, 0))
    enlist(fleet, 1, (5, 0))
    fleet.submit(0, Movement("A>B"))
    engine.run()
    assert fleet.outcomes[0].blockers == (1,)
    assert not fleet.commitments and not fleet.status(0).resources


def test_p3_1_t18_exact_sensing_disk():
    engine, fleet = line_fixture(control=replace(CONTROL, sensing=10))
    enlist(fleet, 0, (0, 0))
    for identifier, x in enumerate((9, 10, 11)):
        segment(engine, PEDESTRIAN, identifier, (x, 0), (1, 0))
    assert [(s.position, s.velocity) for s in fleet.sense(0)] == [
        ((9, 0), (1, 0)),
        ((10, 0), (1, 0)),
    ]


@pytest.mark.parametrize("invalidate", [False, True], ids=["T19", "T20"])
def test_p3_1_analytical_sensing(invalidate):
    engine, fleet = line_fixture(8, replace(CONTROL, sensing=10))
    enlist(fleet, 0, (0, 0))
    segment(engine, PEDESTRIAN, 0, (15, 0), (-1, 0))
    observations = []
    engine.at(4.999, lambda: observations.append(fleet.sense(0)))
    if invalidate:
        engine.schedule_motion_change(2, PEDESTRIAN, 0, (1, 0), 8)
    engine.at(5, lambda: observations.append(fleet.sense(0)))
    assert fleet._pending[0][0] == 5
    engine.run()
    assert not observations[0]
    if invalidate:
        assert not observations[1] and not fleet.wakeups
    else:
        assert observations[1][0].position == (10, 0) and fleet.wakeups == 1


def test_p3_1_t21_first_protective_root():
    own = TrajectorySegment(0, (0, 0), (1, 0), 10, 0)
    closing = TrajectorySegment(0, (8, 0), (-1, 0), 10, 0)
    opening = TrajectorySegment(0, (8, 0), (2, 0), 10, 0)
    assert first_contact_time(own, closing, 2) == 3
    assert first_contact_time(own, opening, 2) is None


# Original T22/T23/T24/T25 robust-bound expectations are superseded.
# P3.1b-T01 through T08 verify reactive admission, prediction, sensing and progress.


def test_p3_1_t30_t31_t32_relevant_wakeups():
    engine = Driver(27)
    graph = embedded({"A": (0, 0), "B": (5, 0), "C": (5, 10)}, (("A", "B"), ("B", "C")))
    fleet = Fleet(engine, graph, CONTROL)
    enlist(fleet, 0, (0, 0))
    enlist(fleet, 1, (5, 0))
    request = Movement("A>B")
    fleet.submit(0, request)
    for _ in range(1000):
        fleet.submit(0, request)
    for index in range(1000):
        engine.at((index + 1) / 101, lambda: None)
    engine.at(10, lambda: fleet.submit(1, Movement("B>C")))
    before = []
    engine.at(9.99, lambda: before.append(fleet.reevaluations))
    engine.run()
    assert before == [0]
    assert fleet.suppressed == 1000
    assert fleet.admitted == 2 and fleet.clearances == 2
    assert fleet.reevaluations < 5
    print("T30/T31/T32", fleet.denied, fleet.reevaluations, fleet.wakeups)


def test_p3_1_t36_bounded_commitments():
    from time import perf_counter

    engine = Driver(10001)
    graph = embedded({"A": (0, 0), "B": (1, 0)}, (("A", "B"), ("B", "A")))
    fleet = Fleet(engine, graph, CONTROL, narrow_edges=("A>B", "B>A"))
    enlist(fleet, 0, (0, 0))
    start = perf_counter()
    for index in range(10000):
        fleet.submit(0, Movement("A>B" if index % 2 == 0 else "B>A"))
        engine.step()
        assert len(fleet.commitments) == len(fleet._owners) == 1
        engine.step()
        assert not fleet.commitments and not fleet._pending and not fleet._owners
    engine.run()
    assert fleet.clearances == 10000
    assert engine.position_of(ROBOT, 0) == (0, 0)
    assert engine.counters.peak_calendar_size == 1
    print("T36", engine.counters, "elapsed", perf_counter() - start)


def test_p3_1_t04_t05_t06_transport_ownership(monkeypatch):
    from autonomy_at_scale.production import Leg
    from test_production import attach

    engine, fleet = line_fixture(12)
    model = attach(engine)
    monkeypatch.setattr(production, "sample_erlang", lambda *args: 1)
    enlist(fleet, 0, (0, 0))
    enlist(fleet, 1, (20, 0))
    model.release(job(route=(Leg("A", "B"),)))
    request = model.inspect(0).request
    assert request is not None
    identifier = request.identifier
    fleet.assign(0, identifier)
    with pytest.raises(ValueError):
        fleet.assign(1, identifier)
    fleet.submit(0, Movement("A>B", 4))

    def transfer():
        fleet.reassign(identifier, 1)
        assert list(model._assigned) == [1]
        assert engine.position_of(ROBOT, 0) == (4, 0)
        assert model.distance_by_robot()[0] == (4, 0)
        model.start_pickup(identifier)
        with pytest.raises(ValueError):
            fleet.reassign(identifier, 0)

    def after_pickup():
        with pytest.raises(ValueError):
            fleet.reassign(identifier, 0)
        assert list(model._assigned) == [1]

    engine.at(4, transfer)
    engine.at(5, after_pickup)
    engine.run()
    print("T04–T06", model.distance_by_robot(), model.inspect(0).stage)


def test_p3_1_t07_t11_t13_tentative_route_and_disjoint_motion():
    engine = Driver(10)
    points = {str(i): (i * 10.0, 0.0) for i in range(6)}
    points.update(X=(0, 50), Y=(10, 50))
    edges = tuple((str(i), str(i + 1)) for i in range(5))
    graph = embedded(points, (*edges, ("X", "Y")))
    fleet = Fleet(engine, graph, CONTROL)
    enlist(fleet, 0, (0, 0))
    enlist(fleet, 1, (0, 50))
    fleet.tentative(0, tuple(f"{a}>{b}" for a, b in edges))
    fleet.submit(0, Movement("0>1"))
    fleet.submit(1, Movement("X>Y"))
    engine.step()
    assert [c.movement.edge for c in fleet.commitments.values()] == ["0>1", "X>Y"]
    assert fleet.status(0).resources == ("swept:0>1",)
    engine.run()
    assert fleet.clearances == 2 and fleet.denied == 0
    assert engine.position_of(ROBOT, 0) == (10, 0)
    assert engine.position_of(ROBOT, 1) == (10, 50)


def test_p3_1_t27_t28_t29_nonfatal_cycle_and_recovery():
    from test_production import attach

    engine = Driver(100)
    graph = embedded(
        {"A": (0, 0), "B": (6, 0), "C": (3, 6), "D": (-5, 0)},
        (("A", "B"), ("B", "C"), ("C", "A"), ("A", "D")),
    )
    fleet = Fleet(engine, graph, CONTROL)
    model = attach(engine)
    model.release(job(deadline=101))
    for robot, point in enumerate(((0, 0), (6, 0), (3, 6))):
        enlist(fleet, robot, point)
    for robot, edge in enumerate(("A>B", "B>C", "C>A")):
        fleet.submit(robot, Movement(edge))
    engine.step()
    assert fleet._cycle == {0, 1, 2}
    assert [fleet.outcomes[i].blockers for i in range(3)] == [(1,), (2,), (0,)]
    engine.step()
    assert engine.current_time == 2 and fleet.deadlocks == 1
    engine.at(3, lambda: fleet.submit(0, Movement("A>D")))
    observed = []
    engine.at(99, lambda: observed.append(fleet._cycle))
    engine.run()
    assert engine.current_time == 100 and model.costs().holding == 200
    assert observed == [frozenset()]
    assert fleet.clearances >= 1
    print("T27–T29", fleet.deadlocks, fleet.clearances, model.costs(), dict(fleet.blocked_seconds))


@pytest.mark.parametrize("exposed_transport", [False, True], ids=["P3.1", "P3.1b-T16-T17"])
def test_p3_1_t26_t38_t39_actual_facility_recording(tmp_path, exposed_transport):
    from time import perf_counter

    import pyarrow.parquet as pq

    from autonomy_at_scale.facility import build_facility
    from autonomy_at_scale.facility_diagnostics import DirectedDistances
    from autonomy_at_scale.pedestrian_execution import PedestrianEngine
    from autonomy_at_scale.pedestrian_trips import PedestrianTrips, Workforce
    from autonomy_at_scale.persistence import RunRecorder
    from autonomy_at_scale.production import Leg, Operation, Production
    from autonomy_at_scale.production_economics import TransportEstimate
    from autonomy_at_scale.visual_replay import load_run
    from test_production import CURVE, SERVICE

    facility = build_facility()
    graph = facility.robot
    road = max((e for e in graph.edges if e.infrastructure == "bypass"), key=lambda e: e.length)
    primary = max((e for e in graph.edges if e.infrastructure == "primary"), key=lambda e: e.length)
    routes = DirectedDistances(graph.vertices, graph.edges, facility.exposed_edges)
    first, last = "r/receiving/dock1", "r/A/dock1"
    horizon = 90
    crossing = next(
        e
        for e in graph.edges
        if e.identifier in facility.exposed_edges
        and "25.5,27/out/34.5,27/lower_spine" in e.identifier
    )
    conflicting = (
        "r/3,8/in/3,46>r/3,8/out/11,8",
        "r/3,8/in/11,8>r/3,8/out/3,3",
    )
    by_id = {e.identifier: e for e in graph.edges}
    if exposed_transport:
        first, last = "r/A/dock2", "r/C/dock2"
        traversal = next(
            t
            for c in facility.crossings
            for t in c.traversals
            if "21,74/out/21,60/fabrication_walk" in t.edges[1]
        )
        approach = routes.route(first, traversal.approach)
        departure = routes.route(traversal.departure, last)
        assert approach is not None and departure is not None
        selected = (*approach.edges, *(by_id[e] for e in traversal.edges), *departure.edges)
    else:
        route = routes.route(first, last)
        assert route is not None
        selected = route.edges
    distance = sum(e.length for e in selected)

    def run(name, with_robots):
        start = perf_counter()
        path = tmp_path / name
        recorder = RunRecorder(
            path,
            run_id=name,
            root_seed=570,
            facility_id="accepted-me570-p1.4b",
            configuration={
                "root_seed": 570,
                "sensing": 35,
                "persistent_wait": 10,
                "margin": 0.2,
                "clearance_margin": 0.5,
                "robot_execution": with_robots,
            },
            simulation_start=0,
            intended_end=horizon,
            facility=facility,
            enabled_tables=(
                "trajectories",
                "buffer_events",
                "workforce",
                "execution",
                "production",
                "contact_episodes",
                "passage_violations",
            ),
        )
        engine = PedestrianEngine(horizon, facility, root_seed=570, recorder=recorder)
        initial_pedestrian = (
            ((30, 27.883333333333333), (0, -1)) if exposed_transport else ((30, 26.25), (0, 1))
        )
        engine.register_entity(PEDESTRIAN, 0, TrajectorySegment(0, *initial_pedestrian, 12, 0))
        engine.attach_workforce(PedestrianTrips(facility), Workforce())
        model = Production(
            engine,
            CURVE,
            seed=570,
            pickup=SERVICE,
            dropoff=SERVICE,
            nominal=TransportEstimate(0, 0, 1.5, 1, 1, 1),
            distances=routes,
        )
        fleet = Fleet(
            engine,
            graph,
            Control.from_facility(
                facility, margin=0.2, sensing=35, clearance_margin=0.5, persistent_wait=10
            ),
        )
        if with_robots:

            def point(edge, offset):
                a, b = (
                    graph.vertices[edge.source].position,
                    graph.vertices[edge.destination].position,
                )
                return tuple(a[i] + (b[i] - a[i]) * offset / edge.length for i in range(2))

            for robot, edge, offset in [
                (0, road, 4),
                (1, road, 12),
                (2, primary, 2),
                (3, primary, 5),
            ]:
                enlist(fleet, robot, point(edge, offset))
                fleet.submit(robot, Movement(edge.identifier, 3))
            enlist(fleet, 4, graph.vertices[first].position)
            for robot, edge in enumerate((crossing, *(by_id[e] for e in conflicting)), start=5):
                enlist(fleet, robot, graph.vertices[edge.source].position)
                fleet.submit(robot, Movement(edge.identifier))

            model.release(job(route=(Leg(first, last), Operation(last, SERVICE))))
            request = model.inspect(0).request
            assert request is not None
            fleet.assign(4, request.identifier)
            model.start_pickup(request.identifier)
            index = 0
            local = fleet.planner_port("robot", robot=4)
            local.tentative(4, tuple(e.identifier for e in selected))
            dropoff = False
            processing = False
            overlap = [0, 0]
            while engine.step() is not None:
                for measure, edge in enumerate((road, primary)):
                    overlap[measure] = max(
                        overlap[measure],
                        sum(c.movement.edge == edge.identifier for c in fleet.commitments.values()),
                    )
                if model.wip == 0:
                    continue
                state = model.inspect(0)
                if state.stage == "loaded" and 4 not in fleet.commitments:
                    position = engine.position_of(ROBOT, 4)
                    if index < len(selected):
                        matching = next(
                            (
                                i
                                for i in range(index, len(selected))
                                if graph.vertices[selected[i].source].position == position
                            ),
                            None,
                        )
                        if matching is not None:
                            admission = local.submit(4, Movement(selected[matching].identifier))
                            if admission.status == "queued":
                                index = matching + 1
                    elif (
                        not dropoff
                        and engine.position_of(ROBOT, 4) == graph.vertices[last].position
                    ):
                        model.start_dropoff(request.identifier)
                        dropoff = True
                elif state.stage == "ready" and dropoff and not processing:
                    model.start_operation(0)
                    processing = True
            assert model.completed == 1 and overlap == [2, 2]
            assert fleet.clearances >= 14
            assert fleet.outcomes[5].status == "admitted"
            assert fleet.blocked_seconds[7] > 0
            assert model.distance_by_robot()[4][1] == pytest.approx(distance)
            assert engine.diagnostic_summary.robot_robot_contact_episodes == 0
            if exposed_transport:
                assert fleet.pedestrian_stops >= 1 and fleet.resumptions >= 1
            else:
                assert engine.diagnostic_summary.robot_pedestrian_contact_episodes == 0
        else:
            engine.run()
        load_run(path)
        rows = {
            table: pq.read_table(path / f"{table}.parquet").to_pylist()
            for table in (
                "trajectories",
                "workforce",
                "execution",
                "production",
                "contact_episodes",
            )
        }
        print(
            "T38",
            name,
            "wall",
            perf_counter() - start,
            "DES",
            engine.counters,
            "admitted/denied/wakeups",
            (fleet.admitted, fleet.denied, fleet.wakeups),
            "waits",
            dict(fleet.blocked_seconds),
            "diagnostics",
            engine.diagnostic_summary,
            "distances",
            model.distance_by_robot(),
            "cost",
            model.costs(),
            "rows",
            {k: len(v) for k, v in rows.items()},
        )
        if with_robots:
            print(
                "T38 route",
                [e.identifier for e in selected],
                "length",
                distance,
                "stops/resumes/wait",
                fleet.pedestrian_stops,
                fleet.resumptions,
                fleet.pedestrian_wait_seconds,
            )
        return rows

    independent = run("pedestrians", False)
    mixed = run("mixed", True)
    repeated = run("repeated", True)
    assert mixed == repeated
    assert mixed["workforce"] == independent["workforce"]
    assert [r for r in mixed["trajectories"] if r["entity_kind"] == PEDESTRIAN] == independent[
        "trajectories"
    ]


def test_p3_1_t15_t16_t17_narrow_actual_clearance():
    from autonomy_at_scale.des import EventKind
    from autonomy_at_scale.robot_execution import _ControlEvent

    engine = Driver(15)
    graph = embedded({"A": (0, 0), "B": (5, 0), "C": (5, 4), "D": (0, 4)}, (("A", "B"), ("C", "D")))
    fleet = Fleet(engine, graph, CONTROL, narrow_edges=("A>B", "C>D"))
    enlist(fleet, 0, (0, 0))
    enlist(fleet, 1, (5, 4))
    segment(engine, PEDESTRIAN, 0, (5, 0))
    fleet.submit(1, Movement("C>D"))
    fleet.submit(0, Movement("A>B"))
    engine.schedule_motion_change(6.5, PEDESTRIAN, 0, (1, 0), 15)
    engine._schedule(9, 10, EventKind.ROBOT_CONTROL, _ControlEvent("finish", 0, 1))
    trace = []
    for epoch in (6, 8, 9):
        engine.at(epoch, lambda: trace.append((engine.current_time, fleet._owners["narrow"])), 60)
    engine.run()
    assert trace == [(6, 0), (8, 1), (9, 1)]
    assert fleet.clearances == 2 and fleet.stops == fleet.resumptions == 1
    assert engine.counters.stale_events_discarded >= 2
    assert not fleet._owners
    print("T15–T17", trace, engine.counters)


@pytest.mark.parametrize("partitions", [False, True])
def test_p3_1_t34_t35_executed_distance(monkeypatch, partitions):
    from autonomy_at_scale.production import Leg
    from test_production import attach

    engine, fleet = line_fixture(15)
    model = attach(engine)
    monkeypatch.setattr(production, "sample_erlang", lambda *args: 1)
    enlist(fleet, 0, (0, 0))
    model.release(job(route=(Leg("A", "B"),)))
    request = model.inspect(0).request
    assert request is not None
    fleet.assign(0, request.identifier)
    fleet.submit(0, Movement("A>B", 4))
    engine.at(4, lambda: model.start_pickup(request.identifier))
    engine.at(6, lambda: fleet.submit(0, Movement("A>B", 6)))
    engine.at(7, lambda: fleet.tentative(0, ("B>A", "A>B")))
    engine.at(12, lambda: model.start_dropoff(request.identifier))
    if partitions:
        for i in range(100):
            engine.at((i + 0.5) * 0.14, lambda: None)
    engine.run()
    assert engine.position_of(ROBOT, 0) == (10, 0)
    assert fleet.clearances == 2 and model.completed == 1
    assert model.distance_by_robot() == {0: (4.0, 6.0)}
    assert model.costs().motion == 5.0
    assert model.costs().holding == 26.0 and model.costs().lateness == 0
    print("T34/T35", partitions, model.costs(), engine.counters)


def test_p3_1_t29_permanent_operational_blockage():
    from test_production import attach

    engine = Driver(100)
    graph = embedded({"A": (0, 0), "B": (5, 0)}, (("A", "B"),))
    fleet = Fleet(engine, graph, CONTROL)
    enlist(fleet, 0, (0, 0))
    enlist(fleet, 1, (5, 0))
    model = attach(engine)
    model.release(job(deadline=101))
    fleet.submit(0, Movement("A>B"))
    observed = []
    engine.at(90, lambda: observed.append(engine.current_time))
    engine.run()
    assert observed == [90]
    assert engine.current_time == 100 and model.costs().holding == 200
    assert fleet.blocked_seconds[0] == 100
    assert fleet.denied == 1 and fleet.reevaluations == 0


def test_p3_1_t33_observation_boundary():
    from autonomy_at_scale.information import (
        Channel,
        IdealLatency,
        InformationTransport,
        MessageKind,
    )

    def capture(hidden_velocity, duration):
        engine, fleet = line_fixture(10, replace(CONTROL, sensing=10))
        enlist(fleet, 0, (0, 0))
        segment(engine, PEDESTRIAN, 0, (15, 0))
        engine.schedule_motion_change(4, PEDESTRIAN, 0, (hidden_velocity, 0), 10)
        engine.at(duration, lambda: None)
        information = InformationTransport(
            engine,
            (Channel("robot", "coordinator", "pose", MessageKind.STATE, IdealLatency()),),
            seed=570,
        )
        information.publish("robot", "coordinator", "pose", engine.position_of(ROBOT, 0))
        engine.step()
        view = information.capture("coordinator")
        assert not any(hasattr(view, key) for key in ("engine", "calendar", "regime", "duration"))
        assert not fleet.sense(0)
        return view.latest("robot", "pose")

    assert capture(1, 8) == capture(-1, 9)


def test_p3_1_t37_integrated_deterministic_transport(tmp_path, monkeypatch):
    import pyarrow.parquet as pq

    from autonomy_at_scale.facility import PhysicalParameters
    from autonomy_at_scale.persistence import RunRecorder
    from autonomy_at_scale.physical_diagnostics import DiagnosticMode, PhysicalMonitor
    from autonomy_at_scale.production import Leg, Operation
    from test_production import SERVICE, attach

    path = tmp_path / "deterministic"
    recorder = RunRecorder(
        path,
        run_id="deterministic",
        root_seed=570,
        facility_id="synthetic-t37",
        configuration={"fixture": "P3.1-T37"},
        simulation_start=0,
        intended_end=26,
        enabled_tables=("trajectories", "production", "execution", "contact_episodes"),
    )
    engine = Driver(26, recorder)
    geometry = replace(
        PhysicalParameters(),
        robot_radius=0.5,
        robot_separation_margin=0.5,
        pedestrian_separation_margin=0.5,
    )
    engine._monitor = PhysicalMonitor(DiagnosticMode.RECORD, geometry, None, recorder)
    graph = embedded(
        {
            "A": (0, 0),
            "B": (8, 0),
            "D": (12, 0),
            "L": (100, 0),
            "R": (120, 0),
            "J": (35, 20),
            "K": (45, 20),
            "M": (40, 15),
            "N": (40, 25),
            "P": (0, 50),
            "Q": (4, 50),
        },
        (("A", "B"), ("B", "D"), ("L", "R"), ("J", "K"), ("M", "N"), ("P", "Q")),
    )
    graph = replace(
        graph,
        edges=tuple(
            replace(edge, infrastructure="ordinary") if edge.identifier == "L>R" else edge
            for edge in graph.edges
        ),
    )
    fleet = Fleet(engine, graph, CONTROL, crossing_edges=("P>Q",))
    for robot, point in enumerate(((100, 0), (0, 0), (110, 0), (35, 20), (40, 15), (0, 50))):
        enlist(fleet, robot, point)
    segment(engine, PEDESTRIAN, 0, (2, 53), (0, 1))
    model = attach(engine)
    monkeypatch.setattr(production, "sample_erlang", lambda *args: 1)
    model.release(
        job(
            route=(
                Operation("A", SERVICE),
                Leg("A", "B"),
                Operation("B", SERVICE),
                Leg("B", "dispatch"),
                Operation("dispatch", SERVICE),
            )
        )
    )
    model.start_operation(0)

    def current_request():
        request = model.inspect(0).request
        assert request is not None
        return request.identifier

    def first_leg():
        fleet.assign(0, current_request())
        fleet.submit(0, Movement("L>R", 4))
        fleet.submit(2, Movement("L>R", 4))

    def transfer():
        identifier = current_request()
        fleet.reassign(identifier, 1)
        model.start_pickup(identifier)
        with pytest.raises(ValueError):
            fleet.reassign(identifier, 0)

    def next_leg():
        identifier = current_request()
        fleet.assign(1, identifier)
        model.start_pickup(identifier)

    fleet.submit(4, Movement("M>N"))
    fleet.submit(3, Movement("J>K"))
    fleet.submit(5, Movement("P>Q"))
    engine.at(1, first_leg)
    engine.at(5, transfer)
    engine.at(6, lambda: fleet.submit(1, Movement("A>B")))
    engine.at(14, lambda: model.start_dropoff(current_request()))
    engine.at(15, lambda: model.start_operation(0))
    engine.at(16, next_leg)
    engine.at(17, lambda: fleet.submit(1, Movement("B>D")))
    engine.at(21, lambda: model.start_dropoff(current_request()))
    engine.at(22, lambda: model.start_operation(0))
    engine.run()
    assert model.completed == 1 and model.wip == 0
    assert fleet.clearances == 7 and not fleet.blocked and not fleet._owners
    assert fleet.blocked_seconds == pytest.approx({4: 10}, abs=1e-9)
    assert model.distance_by_robot()[0] == (4, 0)
    assert model.distance_by_robot()[1] == (0, 12)
    assert model.costs().holding == 46
    assert model.costs().lateness == 0
    assert model.costs().motion == 22
    ledger = pq.read_table(path / "production.parquet").to_pylist()
    assert [r["request"] for r in ledger if r["outcome"] == "request"] == [0, 1]
    assert [r["time"] for r in ledger if r["outcome"] == "completion"] == [23]
    trajectory_rows = pq.read_table(path / "trajectories.parquet").to_pylist()
    assert [
        (r["t_start"], r["t_end"])
        for r in trajectory_rows
        if r["entity_kind"] == ROBOT and r["entity_id"] == 1 and r["vx"]
    ] == [(6, 14), (17, 21)]
    assert pq.read_table(path / "contact_episodes.parquet").num_rows == 0
    print("T37", model.costs(), "ledger rows", len(ledger), "trajectories", len(trajectory_rows))
