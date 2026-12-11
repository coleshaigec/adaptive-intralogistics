"""P3.1b analytical and facility acceptance fixtures."""

from dataclasses import replace
from math import sqrt

import pytest

from autonomy_at_scale.des import PEDESTRIAN, ROBOT
from autonomy_at_scale.facility import PhysicalParameters, build_facility
from autonomy_at_scale.physical_diagnostics import DiagnosticMode, PhysicalMonitor
from autonomy_at_scale.robot_execution import Control, Fleet, Movement
from autonomy_at_scale.trajectory import TrajectorySegment
from test_des_traversal import embedded
from test_production import Driver
from test_robot_execution import enlist, segment
from test_robot_execution import (
    test_p3_1_t08_concurrent_sparse_edge as p3_1_t08_concurrent_sparse_edge,
)
from test_robot_execution import (
    test_p3_1_t29_permanent_operational_blockage as p3_1_t29_permanent_operational_blockage,
)
from test_robot_execution import (
    test_p3_1_t30_t31_t32_relevant_wakeups as p3_1_t30_t31_t32_relevant_wakeups,
)

CFG = Control(0.3, 0.4, 10, 1, 0.3, 2, 0, 2)
BOUNDARY = 4 - 1 / sqrt(2)


def fixture():
    engine = Driver(12)
    engine._monitor = PhysicalMonitor(
        DiagnosticMode.RECORD,
        replace(
            PhysicalParameters(),
            robot_radius=0.3,
            pedestrian_exclusion_radius=0.3,
            robot_separation_margin=0,
            pedestrian_separation_margin=0,
        ),
        None,
        None,
    )
    graph = embedded({"A": (0, 0), "B": (8, 0)}, (("A", "B"),))
    fleet = Fleet(engine, graph, CFG, crossing_edges=("A>B",))
    enlist(fleet, 0, (0, 0))
    fleet.submit(0, Movement("A>B"))
    return engine, fleet


def facility_fixture(facility):
    engine = Driver(40, facility=facility)
    config = Control.from_facility(
        facility, margin=0.2, sensing=12, clearance_margin=0, persistent_wait=2
    )
    return engine, Fleet(engine, facility.robot, config)


def test_p3_1b_t01_t02_t09_all_clear_edges():
    facility = build_facility()
    assert len(facility.exposed_edges) == 18
    for edge_id in sorted(facility.exposed_edges):
        engine, fleet = facility_fixture(facility)
        edge = fleet.edges[edge_id]
        enlist(fleet, 0, facility.robot.vertices[edge.source].position)
        if edge_id in fleet.narrow:
            exit_edge = next(
                e
                for e in facility.robot.edges
                if e.source == edge.destination and e.identifier not in fleet.narrow
            )
            fleet.tentative(0, (edge_id, exit_edge.identifier))
        fleet.submit(0, Movement(edge_id))
        engine.step()
        assert fleet.outcomes[0].status == "admitted"
        commitment = fleet.commitments[0]
        assert commitment.continuation
        next_edge = commitment.continuation[-1]
        engine.step()
        assert engine._trajectory((ROBOT, 0)).velocity != (0, 0)
        assert fleet.commitments[0].token == commitment.token
        engine.run()
        assert not fleet.commitments and not fleet.status(0).resources
        assert fleet.clearances == 1
        print("T02", edge_id, "admitted", next_edge, fleet.status(0).position)


def test_p3_1b_t03_nominal_boundary():
    engine, fleet = fixture()
    segment(engine, PEDESTRIAN, 0, (4, 4), (0, -1))
    engine.step()
    assert fleet._pending[0][0] == pytest.approx(BOUNDARY, abs=1e-9)
    engine.step()
    assert engine.current_time == pytest.approx(BOUNDARY, abs=1e-9)
    assert fleet.status(0).position == pytest.approx((BOUNDARY, 0), abs=1e-9)
    assert fleet.status(0).velocity == (0, 0)
    engine.run()


def test_p3_1b_t04_paths_cross_at_different_times():
    engine, fleet = fixture()
    engine.register_entity(PEDESTRIAN, 0, TrajectorySegment(0, (4, 4), (0, -2), 4, 0))
    engine.run()
    assert (fleet.admitted, fleet.stops, fleet.clearances) == (1, 0, 1)
    assert fleet.status(0).position == (8, 0)
    assert sqrt((4 - 2.4) ** 2 + (4 - 2 * 2.4) ** 2) == pytest.approx(sqrt(3.2))


@pytest.mark.parametrize("activation", [True, False], ids=["T05", "T06"])
def test_p3_1b_t05_t06_t07_reactive_stop(activation):
    engine, fleet = fixture()
    if activation:
        engine.schedule_pedestrian_spawn(1, (4, 3), (0, -1), 12)
    else:
        segment(engine, PEDESTRIAN, 0, (4, 3))
        engine.schedule_motion_change(1, PEDESTRIAN, 0, (0, -1), 12)
    report = []
    engine.at(4, lambda: report.append(fleet.status(0)))
    engine.run()
    assert report[0].position == pytest.approx((BOUNDARY, 0), abs=1e-9)
    assert report[0].resources == ("swept:A>B",)
    assert (fleet.pedestrian_stops, fleet.crossing_stops, fleet.resumptions) == (1, 1, 1)
    assert fleet.pedestrian_wait_seconds == pytest.approx(sqrt(2), abs=1e-8)
    assert fleet.clearances == 1 and not fleet.status(0).resources
    assert engine.diagnostic_summary.robot_pedestrian_contact_episodes == 0
    assert engine.position_of(PEDESTRIAN, 0) == (4, -8)
    print("T05/T06", activation, BOUNDARY, BOUNDARY + fleet.pedestrian_wait_seconds)


def test_p3_1b_t08_stationary_contact_is_nonfatal():
    engine, fleet = fixture()
    assert fleet.cancel_pending(0)
    segment(engine, PEDESTRIAN, 0, (0, 2), (0, -1))
    engine.run()
    summary = engine.diagnostic_summary
    assert summary.robot_pedestrian_contact_episodes == 1
    assert summary.episodes_with_stationary_robot == 1
    assert summary.episodes_with_moving_robot == 0
    assert engine.current_time == 12 and engine.position_of(PEDESTRIAN, 0) == (0, -10)


def test_p3_1b_t12_hidden_event_does_not_change_admission():
    observed = []
    for delay in (1, 9):
        engine, fleet = fixture()
        engine.schedule_pedestrian_spawn(delay, (4, 4), (0, -1), 12)
        engine.step()
        observed.append((fleet.outcomes[0], fleet.status(0), fleet.sense(0)))
    assert observed[0] == observed[1]


def test_p3_1b_t07_competing_sweep_waits_for_actual_clearance():
    engine = Driver(20)
    graph = embedded(
        {"A": (0, 0), "B": (8, 0), "C": (5, -5), "D": (5, 5)},
        (("A", "B"), ("C", "D")),
    )
    fleet = Fleet(engine, graph, CFG, crossing_edges=("A>B",))
    enlist(fleet, 0, (0, 0))
    enlist(fleet, 1, (5, -5))
    engine.schedule_pedestrian_spawn(1, (4, 3), (0, -1), 20)
    fleet.submit(0, Movement("A>B"))
    engine.at(4, lambda: fleet.submit(1, Movement("C>D")))
    trace = []
    engine.at(5, lambda: trace.append((fleet.status(0), fleet.outcomes[1])))
    engine.run()
    retained, denied = trace[0]
    assert retained.resources == ("swept:A>B",)
    assert denied.status == "resource"
    assert fleet.blocked_seconds[1] == pytest.approx(8 + sqrt(2) - 4, abs=1e-8)
    assert fleet.clearances == 2


def test_p3_1b_t10_accepted_buffer_connectors():
    facility = build_facility()
    engine, fleet = facility_fixture(facility)
    buffer = facility.buffers[0]
    inbound = next(e for e in facility.robot.edges if e.destination == buffer.entrance)
    outbound = next(e for e in facility.robot.edges if e.source == buffer.exit)
    enlist(fleet, 0, facility.robot.vertices[inbound.source].position)
    fleet.submit(0, Movement(inbound.identifier))
    entry = inbound.length / fleet.control.speed
    engine.schedule_buffer_entry(entry, 0, buffer.identifier, 1)
    engine.schedule_buffer_exit(entry + 2, 0, buffer.identifier, 1)
    observed = []
    engine.at(entry + 1.5, lambda: observed.append(engine.inspect_buffer(buffer.identifier)))
    engine.at(entry + 3, lambda: fleet.submit(0, Movement(outbound.identifier)))
    engine.run()
    assert observed[0].parked == {0}
    assert engine.inspect_buffer(buffer.identifier).parked == set()
    assert fleet.clearances == 2 and not fleet.status(0).resources
    assert fleet.status(0).position == facility.robot.vertices[outbound.destination].position
    print("T10", buffer.identifier, inbound.identifier, outbound.identifier, entry)


def test_p3_1b_t13_planner_ports(monkeypatch):
    from autonomy_at_scale import production
    from autonomy_at_scale.information import (
        Channel,
        IdealLatency,
        InformationTransport,
        MessageKind,
    )
    from autonomy_at_scale.production import Leg
    from test_production import attach, job

    engine, fleet = fixture()
    assert fleet.cancel_pending(0)
    enlist(fleet, 1, (8, 5))
    information = InformationTransport(
        engine,
        (Channel("ERP", "central", "request", MessageKind.STATE, IdealLatency()),),
        seed=570,
    )
    model = attach(engine)
    monkeypatch.setattr(production, "sample_erlang", lambda *args: 1)
    model.release(job(route=(Leg("A", "B"),)))
    central = fleet.planner_port("central")
    own = fleet.planner_port("local0", robot=0)
    (request,) = central.requests()
    information.publish("ERP", "central", "request", request)
    central.assign(request, 1)
    central.assign(request, 0, reassign=True)
    assert own.own_state().assignment == request
    assert not hasattr(own, "engine")
    with pytest.raises(PermissionError):
        own.submit(1, Movement("A>B"))
    with pytest.raises(PermissionError):
        central.own_state()
    own.tentative(0, ("A>B",))
    engine.schedule_pedestrian_spawn(1, (4, 3), (0, -1), 12)
    own.submit(0, Movement("A>B"))
    engine.at(11, lambda: model.start_pickup(request))
    engine.run()
    notices = {item.outcome for item in own.own_notices()}
    assert {"admitted", "stopped", "resumed", "cleared", "handling_complete"} <= notices
    assert central.capture().latest("ERP", "request").message is not None
    assert own.own_state().loaded


def test_p3_1b_t11():
    p3_1_t08_concurrent_sparse_edge()


def test_p3_1b_t14():
    p3_1_t29_permanent_operational_blockage()


def test_p3_1b_t15():
    p3_1_t30_t31_t32_relevant_wakeups()


def test_record_mode_preserves_contact_when_reverse_root_rounds_away():
    from autonomy_at_scale.physical_diagnostics import _contact_interval

    start = 2.2435035574738653
    end = 2.243503558916087
    robot = TrajectorySegment(start, (29.08474468055504, 26.25), (1.5, 0), 4.487007103770507, 7)
    pedestrian = TrajectorySegment(0, (30, 27.883333333333333), (0, -1), 12, 0)
    episode = _contact_interval(robot, pedestrian, start, end, 1.1)
    assert episode is not None
    first, last, minimum_squared, continuing = episode
    assert start <= first <= last <= end
    assert minimum_squared <= 1.1**2 and not continuing
