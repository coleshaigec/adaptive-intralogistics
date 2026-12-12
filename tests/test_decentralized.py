"""Focused independent-policy and exact shared-kernel regressions."""

import pytest

from autonomy_at_scale.centralized import Replanning
from autonomy_at_scale.planning import JointPlan, Motion, Origin
from autonomy_at_scale.planning_conflicts import substitutions
from test_centralized import catalogue_fixture


def test_dec14_dec15_unilateral_complete_candidate_set():
    catalogue = catalogue_fixture()
    route = catalogue.route("A", "D")
    assert route
    plan = JointPlan(tuple(Motion(robot, Origin("A", 5, 5), route, 1, 0) for robot in range(3)))
    choices = substitutions(plan, catalogue, robot=0)
    assert len(set(choices)) == 3
    assert all(candidate.motions[1:] == plan.motions[1:] for candidate in choices)
    assert all(candidate.motions[0].origin == plan.motions[0].origin for candidate in choices)


def test_dec30_dec31_independent_coalescing():
    first, second = Replanning(10), Replanning(10)
    assert first.request(0, "routine") == 0
    assert second.request(5, "routine") == 5
    first.consume(0, called=True)
    second.consume(5, called=True)
    assert first.request(2, "assignment") == 10
    assert first.request(4, "deadline") is None
    assert first.request(7, "conflict") is None
    assert second.request(7, "assignment") == 15
    assert set(first.consume(10, called=True)) == {"assignment", "deadline", "conflict"}
    assert second.due == 15


def test_dec04_dec09_dec36_delayed_local_claim_and_logical_exit(monkeypatch):
    from autonomy_at_scale.centralized import CentralEngine, Configuration
    from autonomy_at_scale.decentralized import Decentralized
    from autonomy_at_scale.des import ROBOT, RobotLifecycle
    from autonomy_at_scale.facility import build_facility
    from autonomy_at_scale.information import ErlangLatency
    from autonomy_at_scale.parking import Parking
    from autonomy_at_scale.production import Job, Leg, Production
    from autonomy_at_scale.production_economics import Economics, ErlangService, TransportEstimate
    from autonomy_at_scale.robot_execution import Control, Fleet
    from autonomy_at_scale.route_catalogue import build_facility_catalogue

    facility = build_facility()
    catalogue = build_facility_catalogue(facility)
    engine = CentralEngine(40, facility, root_seed=570)
    fleet = Fleet(
        engine,
        facility.robot,
        Control.from_facility(
            facility, margin=0.2, sensing=12, clearance_margin=0, persistent_wait=15
        ),
    )
    for robot, name in enumerate(("B1", "B2")):
        engine.register_parked_robot(robot, name)
        fleet.enlist(robot)
    service = ErlangService(2, 2)
    model = Production(
        engine,
        Economics(0.01, 4, 0.5),
        seed=570,
        pickup=service,
        dropoff=service,
        nominal=TransportEstimate(0, 0, 1.5, 1, 1, 1),
        distances=catalogue,
    )
    monkeypatch.setattr(ErlangLatency, "sample", lambda *_: 3.0)
    parking = Parking(fleet, catalogue, facility, entry=service, exit=service, seed=570)
    policy = Decentralized(
        engine,
        fleet,
        model,
        catalogue,
        Configuration(),
        latency=ErlangLatency(2, 1),
        communication_seed=570,
        parking=parking,
    )
    job = Job(0, 10, 200, 1, 1, (Leg("r/receiving/dock2", "r/A/dock2"),))
    model.schedule_release(job)
    while engine.current_time < 10:
        assert engine.step() is not None
    assert engine.current_time == 10
    assert model.released == 1
    assert all(not agent.jobs for agent in policy.agents.values())
    assert not model._assigned
    while not model._assigned:
        assert engine.step() is not None
    assert engine.current_time == 13
    assert len(model._assigned) == 1
    owner = next(iter(model._assigned))
    other = 1 - owner
    with pytest.raises(ValueError):
        model.assign(0, other)
    while fleet.status(owner).position is None:
        assert engine.step() is not None
    assert engine.current_time > 13
    assert engine.inspect_entity(ROBOT, owner).lifecycle is RobotLifecycle.EXTERNAL
    assert engine.inspect_entity(ROBOT, other).lifecycle is RobotLifecycle.PARKED
