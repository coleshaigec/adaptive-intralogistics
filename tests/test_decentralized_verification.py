"""Targeted verification of decentralized decisions using actual coordination events."""

from dataclasses import asdict, replace
from math import log
from typing import cast

import pytest

from autonomy_at_scale import decentralized, production
from autonomy_at_scale.centralized import Action, CentralEngine, Configuration
from autonomy_at_scale.decentralized import Decentralized
from autonomy_at_scale.des import ROBOT
from autonomy_at_scale.facility import build_facility
from autonomy_at_scale.information import ErlangLatency
from autonomy_at_scale.production import Job, Leg, Production
from autonomy_at_scale.production_economics import Economics, ErlangService, TransportEstimate
from autonomy_at_scale.robot_execution import Control, Fleet
from autonomy_at_scale.route_catalogue import build
from autonomy_at_scale.trajectory import TrajectorySegment
from test_des_traversal import embedded


class Contention(Decentralized):
    """Stage intended routes before releasing the fixture's approach commands."""

    allowed: set[int]

    def _start_schedule(self):
        self.allowed = set()
        super()._start_schedule()

    def _drive(self, robot):
        if robot in self.allowed:
            super()._drive(robot)

    def _request(self, robot, reason):
        # Isolate the scripted decision epoch from routine or exceptional calls.
        pass

    def dispatch(self, action):
        if action.name in ("routine", "review", "fixture_tick"):
            return
        if action.name == "fixture_start":
            self.allowed.add(action.robot)
            self._drive(action.robot)
            return
        super().dispatch(action)


def fixture(monkeypatch, *, late_weight=0, start_peer=None):
    base = build_facility()
    graph = embedded(
        {"A": (-10, 0), "B": (10, 0), "C": (0, -2.5), "D": (0, 2.5)},
        (("A", "B"), ("C", "D")),
    )
    graph = replace(graph, vertices={k: replace(v, role="dock") for k, v in graph.vertices.items()})
    facility = replace(
        base,
        robot=graph,
        docks=(),
        exposed_edges=frozenset(),
        crossings=(),
        passage=replace(base.passage, edges=cast("tuple[str, str]", ())),
        physical=replace(base.physical, robot_speed=1),
    )
    c = build(graph, "voluntary-yield")
    engine = CentralEngine(60, facility, root_seed=570)
    fleet = Fleet(
        engine,
        graph,
        Control.from_facility(
            facility,
            margin=0.2,
            sensing=12,
            clearance_margin=0,
            persistent_wait=15,
        ),
    )
    endpoints = (("A", "B"), ("C", "D"))
    for i, (source, _) in enumerate(endpoints):
        engine.register_entity(
            ROBOT, i, TrajectorySegment(0, graph.vertices[source].position, (0, 0), 60, 0)
        )
        fleet.enlist(i)
    service = ErlangService(1, 1)
    model = Production(
        engine,
        Economics(log(2) / 10, 4, 0),
        seed=570,
        pickup=service,
        dropoff=service,
        nominal=TransportEstimate(0, 0, 1, 1, 1, 1),
        distances=c,
    )
    monkeypatch.setattr(production, "sample_erlang", lambda *_: 1)
    monkeypatch.setattr(ErlangLatency, "sample", lambda *_: 2)
    policy = Contention(
        engine,
        fleet,
        model,
        c,
        Configuration(),
        latency=ErlangLatency(2, 1),
        communication_seed=570,
    )
    for i, (source, target) in enumerate(endpoints):
        deadline = 43 if i == 0 and late_weight else 200
        model.release(
            Job(
                i,
                0,
                deadline,
                8 if i == 0 else 3,
                late_weight if i == 0 else 0,
                (Leg(source, target),),
            )
        )
        model.assign(i, i)
        model.start_pickup(i)
    while len(model._loaded) < 2:
        assert engine.step() is not None
    for i, (source, target) in enumerate(endpoints):
        route = c.route(source, target)
        assert route
        policy._issue(i, i, route)
        policy._job_notice(i, "ERP", "release")
    while len(policy._applied) < 2:
        assert engine.step() is not None
    for i in range(2):
        policy._report(i)
    policy.agents[0].clock.request(20, "fixture")
    policy._schedule(20, Action("optimize", 0))
    if start_peer is not None:
        policy._schedule(start_peer, Action("fixture_start", 1))
    observed = []
    original = decentralized.optimize

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        observed.append(result)
        return result

    monkeypatch.setattr(decentralized, "optimize", capture)
    while not observed:
        assert engine.step() is not None
    return engine, fleet, policy, observed[0]


@pytest.mark.parametrize("late_weight,expected", [(0, True), (15, False)])
def test_v01_v02_real_economic_selection(monkeypatch, late_weight, expected):
    engine, fleet, policy, search = fixture(monkeypatch, late_weight=late_weight, start_peer=21)
    # Drop-off service lasts one second in this forecast and the actual fixture.
    baseline = 8 * 21 + 3 * 26
    yielded = 8 * 26 + 3 * 6
    if late_weight:
        # A's absolute deadline is 43, and B-first completes A at 46.
        yielded += late_weight / (log(2) / 10) * (2**0.3 - 1)
    assert len(search.candidates) == 2
    assert search.candidates[0].value.objective == pytest.approx(baseline, abs=1e-9)
    assert search.candidates[1].value.objective == pytest.approx(yielded, abs=1e-9)
    assert search.selected.sequencing is expected
    assert bool(policy.agents[0].hold) is expected
    routes = dict(policy._applied)
    policy.allowed.add(0)
    policy._drive(0)
    entries = {}
    while engine.current_time < 50:
        assert engine.step() is not None
        for robot, c in fleet.commitments.items():
            entries.setdefault(robot, c.started_at)
    assert entries == ({1: 21, 0: 26} if expected else {0: 20, 1: 40})
    assert dict(policy._applied).get(1) in (routes[1], None)
    assert not policy.agents[0].hold
    print("V01/V02", baseline, yielded, entries, dict(policy.stats))


@pytest.mark.parametrize("supersede", [False, True])
def test_v03_v04_v05_live_hold_expiration_and_supersession(monkeypatch, supersede):
    engine, fleet, policy, search = fixture(monkeypatch)
    assert search.selected.sequencing
    original = policy.agents[0].hold
    assert original and original.expires == 30
    policy.allowed.add(0)
    policy._drive(0)
    assert 0 not in fleet.blocked
    policy._schedule(22, Action("fixture_tick", 1))
    while engine.current_time < 22:
        # Give the test an ordinary event without invoking an unknown policy action.
        if engine.step() is None:
            pytest.fail("fixture horizon reached")
    report = fleet.planning_report(1)
    payload = {
        **asdict(report),
        "intention_generation": original.remote_generation,
        "yield_edge": None,
        "yield_until": None,
    }
    policy.info.publish("robot:1", "robot:0", "pose", payload)
    if supersede:
        policy.info.publish(
            "robot:1",
            "robot:0",
            "pose",
            {
                **payload,
                "intention_generation": original.remote_generation + 1,
                "tentative": (),
            },
        )
    while policy.agents[0].hold:
        assert engine.step() is not None
    assert engine.current_time == (24 if supersede else 30)
    while 0 not in fleet.commitments:
        assert engine.step() is not None
    assert fleet.commitments[0].started_at == (24 if supersede else 30)
    assert 0 not in policy.blockages.active
    print(
        "V03/V04/V05",
        supersede,
        original.expires,
        fleet.commitments[0].started_at,
        dict(policy.stats),
    )


def test_v07_v08_v09_v10_isolation_and_permitted_delivery(monkeypatch):
    engine, fleet, policy, _ = fixture(monkeypatch)
    remote = (ROBOT, 1)
    old_entity = engine._entities[remote]
    assert old_entity.current_trajectory is not None
    far = replace(old_entity.current_trajectory, x0=(40, 40))
    engine._entities[remote] = replace(old_entity, current_trajectory=far)
    before = policy._local_input(0)
    forecast = decentralized.optimize

    def search(inputs):
        return forecast(
            inputs,
            policy.catalogue,
            policy.facility,
            policy.rules,
            policy.production.economics,
            robot=0,
        )

    first = search(before)
    engine._entities[remote] = replace(old_entity, current_trajectory=replace(far, x0=(50, 50)))
    fleet._owners["hidden-fixture-owner"] = 1
    policy.production._jobs[1].deadline -= 99
    unchanged = policy._local_input(0)
    second = search(unchanged)
    assert unchanged == before
    assert first.candidates == second.candidates and first.selected == second.selected
    assert first.candidates[0].plan.motions == first.candidates[1].plan.motions
    assert dict(policy.production._assigned).keys() == {0, 1}
    assert fleet._owners == {"hidden-fixture-owner": 1}
    # Restore a permitted sensed pose at a known vertex while old report stays cached.
    vertex = policy.facility.robot.vertices["D"].position
    engine._entities[remote] = replace(old_entity, current_trajectory=replace(far, x0=vertex))
    after = policy._local_input(0)
    assert next(m for m in after.plan.motions if m.robot == 1).origin.vertex == "D"
    assert next(r for r in after.observed.requests if r.identifier == 1).parent.deadline == 200
    assert next(m for m in after.plan.motions if m.robot == 0).origin.vertex == "A"
    policy._report(1)
    latest = policy.info.capture("robot:0").latest("robot:1", "pose").message
    assert latest and latest.generated < 20
    while True:
        assert engine.step() is not None
        delivered = policy.info.capture("robot:0").latest("robot:1", "pose").message
        if delivered and delivered.generated == 20:
            break
        assert engine.current_time <= 22
    assert delivered.available == 22
    print(
        "V07–V10",
        [c.value.objective for c in first.candidates],
        latest.generated,
        delivered.generated,
        delivered.available,
    )


def test_v12_v13_v14_stale_deferral_and_no_repeat(monkeypatch):
    engine, fleet, policy, _ = fixture(monkeypatch)
    # Use a new job while the fixture's robot positions are fixed. The remote
    # remains authoritatively busy but R0 has a delayed report saying idle.
    from autonomy_at_scale.planning import Obligation, Observations, Origin, Request, Robot

    model = policy.production
    new = Job(2, 20, 200, 2, 0, (Leg("C", "D"),))
    model.release(new)
    request = Request(2, Obligation(2, 200, 2, 0, 20), "C", "D", 10, 0, True)
    # Transfer the two restored hypotheticals through the same local claim
    # callback. The first only verifies that remote authority is not used.
    prior = dict(model._assigned)
    mine = Robot(0, Origin("A"), True)
    peer = Robot(1, Origin("C"), True)
    # Add a nominal reachable distance for the fixture's graph without a
    # directed A->C route by choosing C as both observed origins. R1 wins
    # only when R0 has a strictly positive protected prefix.
    mine = replace(mine, origin=Origin("C", 1, 1))
    inputs = Observations(20, (mine, peer), (request,))
    policy._claim(0, inputs)
    assert policy.agents[0].deferrals[2] == 30
    assert dict(model._assigned) == prior
    # At the bound R0 attempts once. Actual R0 is still loaded, so the
    # authority rejects and the observed opportunity is invalidated.
    report = model.planning_reports(2)[0]
    policy.agents[0].jobs[2] = (report, 20)
    policy._claim(0, replace(inputs, now=30))
    assert policy.agents[0].stats["claim_rejections"] == 1
    assert policy.agents[0].jobs[2][0].stage == "claim_unavailable"
    for i in range(1000):
        projected = policy._local_input(0).observed
        assert not any(r.identifier == 2 and r.available for r in projected.requests)
        policy._claim(0, replace(projected, now=30 + i / 1000))
    assert policy.agents[0].stats["claim_rejections"] == 1
    assert dict(model._assigned) == prior
    print("V12–V14", {"deferral_seconds": 10, "initial_rejections": 1, "retries": 0})


def test_v16_recipient_specific_out_of_order_delivery(monkeypatch):
    from autonomy_at_scale.information import Channel, InformationTransport, MessageKind
    from test_information import Probe

    engine = Probe()
    routes = tuple(
        Channel("R0", robot, "pose", MessageKind.STATE, ErlangLatency(2, 1))
        for robot in ("R1", "R2")
    )
    info = InformationTransport(engine, routes, seed=570)
    delays = iter([0] * 20 + [10, 11, 5, 8])
    monkeypatch.setattr(info, "_delay", lambda _route: next(delays))

    def send(value):
        for robot in ("R1", "R2"):
            info.publish("R0", robot, "pose", value)

    for i in range(10):
        engine.at(0, lambda i=i: send(i))
    engine.at(5, lambda: send(10))
    engine.at(7, lambda: send(11))
    observed = {}

    def capture(t):
        observed[t] = tuple(
            info.capture(robot).latest("R0", "pose").message for robot in ("R1", "R2")
        )

    engine.at(13, lambda: capture(13), 50)
    engine.at(17, lambda: capture(17), 50)
    engine.run()
    assert [m.sequence for m in observed[13]] == [11, 9]
    assert [m.sequence for m in observed[17]] == [11, 11]
    assert [m.available for m in observed[17]] == [12, 15]
    assert info.counters.stale_state == 2
    print("V16", [(t, [(m.sequence, m.available) for m in ss]) for t, ss in observed.items()])
