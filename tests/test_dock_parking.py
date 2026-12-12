"""Targeted parking, original dock cycle, and two-leg scheduling regressions."""

from dataclasses import replace

import pytest

from autonomy_at_scale.des import ROBOT, RobotLifecycle
from autonomy_at_scale.facility import build_facility
from autonomy_at_scale.parking import Parking, initial_parking
from autonomy_at_scale.planning import JointPlan, Motion, Origin, route_tasks
from autonomy_at_scale.production_economics import ErlangService
from autonomy_at_scale.robot_execution import Control, Fleet, Movement
from autonomy_at_scale.route_catalogue import build
from test_des_traversal import embedded
from test_production import Driver
from test_robot_execution import enlist


def test_d01_d02_initial_placement():
    base = build_facility()
    assert initial_parking(base, 5) == ("B1", "B2", "B3", "B4", "B5")
    small = replace(base, buffers=tuple(replace(b, capacity=2) for b in base.buffers[:2]))
    assert initial_parking(small, 4) == ("B1", "B2", "B1", "B2")
    with pytest.raises(ValueError, match="capacity"):
        initial_parking(small, 5)
    engine = Driver(40, facility=base)
    for robot, name in enumerate(initial_parking(base, 5)):
        engine.register_parked_robot(robot, name)
        entity = engine.inspect_entity(ROBOT, robot)
        assert entity.lifecycle is RobotLifecycle.PARKED and entity.current_trajectory is None
    assert sum(engine.inspect_buffer(b.identifier).used_capacity for b in base.buffers) == 5


@pytest.mark.parametrize("source", ["r/21,80/out/11,80", "r/3,80/out/11,80"])
def test_d09_d10_d11_receiving_access_prevented_before_original_wait_position(source):
    facility = build_facility()
    engine = Driver(30, facility=facility)
    fleet = Fleet(
        engine,
        facility.robot,
        Control.from_facility(
            facility, margin=0.2, sensing=12, clearance_margin=0, persistent_wait=15
        ),
    )
    dock = "r/receiving/dock2"
    incoming = next(
        e for e in facility.robot.edges if e.source == source and "r/11,80/in/" in e.destination
    )
    departure = "r/receiving/dock2>r/11,80/out/21,80"
    if source == "r/3,80/out/11,80":
        departure = "r/receiving/dock2>r/11,80/out/3,80"
    enlist(fleet, 0, facility.robot.vertices[source].position)
    enlist(fleet, 2, facility.robot.vertices[dock].position)
    fleet.tentative(2, (departure,))
    fleet.submit(0, Movement(incoming.identifier))
    engine.step()
    assert not fleet._owners
    if source == "r/3,80/out/11,80":
        # This checkpoint is compatible with the west departure, unlike the dock itself.
        assert fleet.outcomes[0].status == "admitted"
        while 0 in fleet.commitments:
            engine.step()
        final = f"{incoming.destination}>{dock}"
        fleet.submit(0, Movement(final))
        engine.step()
        expected = facility.robot.vertices[dock].position
    else:
        expected = facility.robot.vertices[incoming.destination].position
        assert fleet.status(0).position == facility.robot.vertices[source].position
    assert fleet.outcomes[0].status == "dock_egress"
    assert fleet.outcomes[0].blockers == (2,)
    fleet.submit(2, Movement(departure))
    if source == "r/3,80/out/11,80":
        engine.step()
        while 2 in fleet.commitments:
            engine.step()
        fleet.submit(2, Movement("r/11,80/out/3,80>r/3,80/in/11,80"))
    engine.run()
    assert fleet.clearances == (4 if source == "r/3,80/out/11,80" else 2)
    assert fleet.status(0).position == expected
    assert not fleet.circular_wait


def test_d05_stochastic_physical_emergence():
    facility = build_facility()
    engine = Driver(40, facility=facility)
    fleet = Fleet(
        engine,
        facility.robot,
        Control.from_facility(
            facility, margin=0.2, sensing=12, clearance_margin=0, persistent_wait=15
        ),
    )
    engine.register_parked_robot(0, "B1")
    fleet.enlist(0)
    service = ErlangService(2, 2)
    parking = Parking(
        fleet, build(facility.robot, "parking"), facility, entry=service, exit=service, seed=570
    )
    parking.leave(0)
    engine.step()
    assert engine.inspect_entity(ROBOT, 0).lifecycle is RobotLifecycle.EXITING
    assert fleet.status(0).position is None
    assert engine.inspect_buffer("B1").used_capacity == 1
    engine.step()
    assert 0 < engine.current_time < 40
    assert engine.inspect_buffer("B1").used_capacity == 0
    assert fleet.status(0).position == facility.robot.vertices[facility.buffers[0].exit].position


def test_d20_d25_two_leg_nominal_tasks_and_distance():
    graph = embedded({"A": (0, 0), "P": (20, 0), "D": (50, 0)}, (("A", "P"), ("P", "D")))
    c = build(graph, "two-leg")
    empty, loaded = c.route("A", "P"), c.route("P", "D")
    assert empty is not None and loaded is not None
    motion = Motion(0, Origin("A"), empty, 1, 0, 5, loaded, 4)
    tasks, constraints = route_tasks(JointPlan((motion,)), 0, 120, delays={})
    assert [(task.key, task.duration) for task in tasks] == [
        ("0:prefix", 0),
        ("0:A>P", 20),
        ("0:pickup", 5),
        ("0:loaded:P>D", 30),
        ("0:terminal", 4),
    ]
    assert sum(task.duration for task in tasks) == 59
    assert sum(task.distance for task in tasks) == 50
    assert len(constraints) == 4


def test_d21_d22_loaded_schedule_changes_other_job_and_is_not_truncated():
    from autonomy_at_scale.planning import (
        Completion,
        Obligation,
        Observations,
        ResourceRules,
        Status,
    )
    from autonomy_at_scale.planning_integration import Input, forecast
    from test_planning import CURVE

    graph = embedded(
        {"A": (0, 0), "P": (35, 0), "D": (45, 0), "B": (40, -5), "C": (40, 5)},
        (("A", "P"), ("P", "D"), ("B", "C")),
    )
    facility = replace(
        build_facility(), robot=graph, crossings=(), exposed_edges=frozenset(), docks=()
    )
    c = build(graph, "loaded-externality")
    empty, loaded, fixed = c.route("A", "P"), c.route("P", "D"), c.route("B", "C")
    assert empty is not None and loaded is not None and fixed is not None
    motion = Motion(0, Origin("A"), empty, 1, 0, 5, loaded, 4)
    fixed_motion = Motion(1, Origin("B"), fixed, 1, 45)
    plan = JointPlan((motion, fixed_motion))
    jobs = (
        Completion(Obligation(0, 200, 1, 0, 0), (("0:terminal", 0),)),
        Completion(Obligation(1, 200, 2, 0, 0), (("1:terminal", 0),)),
    )
    inputs = Input(0, Observations(0, (), ()), plan, jobs, (), (), (), {}, (), ())
    conflict = ResourceRules(frozenset((("B>C", "P>D"),)))
    simultaneous = forecast(inputs, plan, CURVE, facility, ResourceRules(frozenset()))
    delayed = forecast(inputs, plan, CURVE, facility, conflict, access_order=((0, 1),))
    assert simultaneous.status is delayed.status is Status.OK
    assert simultaneous.completions == ((0, 54), (1, 55))
    assert delayed.completions == ((0, 54), (1, 60))
    assert delayed.holding - simultaneous.holding == 10
    assert (0, ("P>D",), 40, 50) in delayed.occupied

    # Start the 50-second loaded leg at 100 s and retain its 30-second nominal tail.
    long_graph = embedded({"S": (0, 0), "P": (95, 0), "D": (145, 0)}, (("S", "P"), ("P", "D")))
    route_set = build(long_graph, "horizon")
    first, second = route_set.route("S", "P"), route_set.route("P", "D")
    assert first is not None and second is not None
    long_motion = Motion(0, Origin("S"), first, 1, 0, 5, second, 4)
    long_plan = JointPlan((long_motion,))
    horizon_inputs = replace(inputs, plan=long_plan, jobs=jobs[:1])
    tail = forecast(
        horizon_inputs,
        long_plan,
        CURVE,
        replace(facility, robot=long_graph),
        ResourceRules(frozenset()),
        horizon=120,
    )
    assert ("0:loaded:P>D", 100, 150) in tail.schedule
    assert tail.completions == ((0, 154),)
    assert tail.motion == pytest.approx(145 * CURVE.eta)


def test_d15_shared_actual_facility_edge():
    from math import dist

    facility = build_facility()
    engine = Driver(10, facility=facility)
    fleet = Fleet(
        engine,
        facility.robot,
        Control.from_facility(
            facility, margin=0.2, sensing=12, clearance_margin=0, persistent_wait=15
        ),
    )
    edge = next(e for e in facility.robot.edges if e.infrastructure == "bypass" and e.length >= 35)
    a = facility.robot.vertices[edge.source].position
    b = facility.robot.vertices[edge.destination].position
    unit = tuple((end - start) / edge.length for start, end in zip(a, b, strict=True))
    positions = tuple(
        tuple(start + along * direction for start, direction in zip(a, unit, strict=True))
        for along in (1, 6, 11)
    )
    for robot, point in enumerate(positions):
        enlist(fleet, robot, point)
        fleet.edge_at[robot] = edge.identifier
        fleet.submit(robot, Movement(edge.identifier, 15))
    engine.step()
    assert len(fleet.commitments) == 3 and not fleet._owners
    engine.run()
    final = [fleet.status(robot).position for robot in range(3)]
    for initial, endpoint in zip(positions, final, strict=True):
        assert endpoint is not None
        assert dist(initial, endpoint) == pytest.approx(15, abs=1e-9)
    assert all(p is not None for p in final)
    assert dist(final[0], final[1]) == pytest.approx(5, abs=1e-9)  # type: ignore[arg-type]
