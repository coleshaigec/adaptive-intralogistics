"""P3.2b forecast integration and candidate reuse fixtures."""

from dataclasses import asdict, replace
from itertools import combinations

import pytest

from autonomy_at_scale.des import ROBOT
from autonomy_at_scale.facility import build_facility
from autonomy_at_scale.information import Channel, IdealLatency, InformationTransport, MessageKind
from autonomy_at_scale.planning import (
    JointPlan,
    Motion,
    Origin,
    ResourceRules,
    Status,
    evaluate_joint,
)
from autonomy_at_scale.planning_conflicts import ConflictIndex, ConflictPreparation, substitutions
from autonomy_at_scale.planning_integration import RobotReport, compose, forecast, project
from autonomy_at_scale.robot_execution import Control, Fleet, Movement
from autonomy_at_scale.route_catalogue import build, build_facility_catalogue
from test_des_traversal import embedded
from test_planning import CURVE
from test_production import Driver
from test_robot_execution import enlist, segment


def setup_line(leader_stationary=False):
    graph = embedded({"A": (0, 0), "B": (100, 0)}, (("A", "B"),))
    graph = replace(graph, edges=(replace(graph.edges[0], infrastructure="ordinary"),))
    facility = build_facility()
    facility = replace(
        facility,
        robot=graph,
        exposed_edges=frozenset(),
        crossings=(),
        passage=replace(facility.passage, edges=("", "")),
        physical=replace(
            facility.physical, robot_speed=1, robot_radius=0.5, robot_separation_margin=0.5
        ),
    )
    xs = (5, 10) if leader_stationary else (10, 20, 30)
    channels = tuple(
        Channel(f"robot{i}", "local", "state", MessageKind.STATE, IdealLatency())
        for i in range(1, len(xs))
    )
    return facility, channels


def ports_line(leader_stationary=False, hidden_at=19):
    facility, channels = setup_line(leader_stationary)
    engine = Driver(30)
    fleet = Fleet(engine, facility.robot, Control(0.5, 0.5, 12, 1, 0.5, 2, 0, 2))
    transport = InformationTransport(engine, channels, seed=570)
    xs = (5, 10) if leader_stationary else (10, 20, 30)
    for robot, x in enumerate(xs):
        enlist(fleet, robot, (x, 0))
        fleet.edge_at[robot] = "A>B"
        if not leader_stationary or robot == 0:
            fleet.submit(robot, Movement("A>B", 10))
    engine.schedule_pedestrian_spawn(hidden_at, (50, 15), (0, 0), 30)
    engine.step()
    for i in range(1, len(xs)):
        transport.publish(f"robot{i}", "local", "state", asdict(fleet.planning_report(i)))
        engine.step()
    streams = tuple((channel.source, channel.stream) for channel in channels)
    return facility, engine, fleet, fleet.planner_port("local", robot=0), streams


@pytest.mark.parametrize("stationary", [False, True], ids=["T25", "T26-C04"])
def test_automatic_following_from_ports(stationary):
    facility, engine, fleet, port, streams = ports_line(stationary)
    catalogue = build(facility.robot, "fixture")
    inputs = project(port, facility, catalogue, robot_streams=streams, horizon=10)
    assert not inputs.unavailable
    before = engine.counters, tuple(fleet.commitments), engine.position_of(ROBOT, 0)
    result = forecast(inputs, inputs.plan, CURVE, facility, ResourceRules(frozenset()), horizon=10)
    if stationary:
        assert result.status is Status.BLOCKED
        assert result.positions[0] == (0, 8.5, 3.5, True)
        assert result.objective is None
    else:
        assert result.status is Status.OK
        assert result.positions == ((0, 20, 10, False), (1, 30, 10, False), (2, 40, 10, False))
    assert before == (engine.counters, tuple(fleet.commitments), engine.position_of(ROBOT, 0))
    print("following", result.status, result.positions)


def test_t31_t47_projection_information_boundary():
    outputs = []
    for epoch in (19, 23):
        facility, engine, fleet, port, streams = ports_line(hidden_at=epoch)
        catalogue = build(facility.robot, "fixture")
        only_own = project(port, facility, catalogue, horizon=10)
        assert [robot.identifier for robot in only_own.observed.robots] == [0]
        richer = project(port, facility, catalogue, robot_streams=streams, horizon=10)
        assert len(richer.observed.robots) == 3
        central = project(fleet.planner_port("central"), facility, catalogue, horizon=10)
        assert not central.observed.robots
        result = forecast(
            only_own, only_own.plan, CURVE, facility, ResourceRules(frozenset()), horizon=10
        )
        outputs.append((only_own, result))
        assert engine.current_time == 0
    assert outputs[0] == outputs[1]


def test_c11_bad_commitment_unavailable():
    facility, _, _, _, _ = ports_line()
    catalogue = build(facility.robot, "fixture")
    stale = RobotReport(
        0, (10, 0), (0, 0), "A>B", 10, None, None, False, True, occupied_edges=("A>B",)
    )
    inputs = compose(catalogue, facility, 2, ((stale, 0),), (), delays={})
    assert (
        forecast(inputs, inputs.plan, CURVE, facility, ResourceRules(frozenset())).status
        is Status.UNAVAILABLE
    )


@pytest.fixture(scope="module")
def actual():
    facility = build_facility()
    return facility, build_facility_catalogue(facility)


def test_c05_c06_c07_c09_indexed_incumbent_conflict_reuse(actual):
    facility, catalogue = actual
    docks = tuple(d.vertex for d in facility.docks)
    routes = [catalogue.candidates(docks[i], docks[-i - 1]) for i in range(10)]
    plan = JointPlan(
        tuple(Motion(i, Origin(r[0].nodes[0]), r[0], 1.5, 0) for i, r in enumerate(routes))
    )
    rules = ResourceRules.for_facility(facility, facility.physical.robot_separation)
    prepared = ConflictPreparation(ConflictIndex(rules), plan)
    candidates = substitutions(plan, catalogue)
    proposed = tuple(combinations(range(10), 2))
    forward = []
    forecasts = []
    for i, candidate in enumerate(candidates):
        result, rebuilt = prepared.order(candidate, proposed)
        reference = tuple(
            (f"{a.robot}:{x}", f"{b.robot}:{y}")
            for a, b in combinations(candidate.motions, 2)
            for x in a.route.edges
            for y in b.route.edges
            if tuple(sorted((x, y))) in rules.incompatible
        )
        assert result == reference and rebuilt == (0 if i == 0 else 9)
        optimized = evaluate_joint(
            0, CURVE, candidate, (), horizon=120, delays={}, order=result, rules=rules
        )
        baseline = evaluate_joint(
            0, CURVE, candidate, (), horizon=120, delays={}, order=reference, rules=rules
        )
        assert optimized == baseline
        forecasts.append(optimized)
        forward.append(result)
    assert list(reversed(forward)) == [prepared.order(c, proposed)[0] for c in reversed(candidates)]
    for candidate, expected in zip(reversed(candidates), reversed(forecasts), strict=True):
        candidate_order, _ = prepared.order(candidate, proposed)
        assert (
            evaluate_joint(
                0, CURVE, candidate, (), horizon=120, delays={}, order=candidate_order, rules=rules
            )
            == expected
        )
    assert any(order != forward[0] for order in forward[1:])
    print("reuse", len(candidates), "incumbent pairs", 45, "rebuilt per substitution", 9)


def test_c01_c02_c03_multi_edge_clearance():
    graph = embedded(
        {"A": (0, 0), "B": (5, 0), "C": (12, 0), "D": (8, -4), "E": (8, 0), "F": (20, 0)},
        (("A", "B"), ("B", "C"), ("D", "E"), ("C", "F")),
    )
    facility = replace(build_facility(), robot=graph, crossings=(), exposed_edges=frozenset())
    facility = replace(facility, physical=replace(facility.physical, robot_speed=1))
    catalogue = build(graph, "synthetic")
    engine = Driver(30)
    fleet = Fleet(engine, graph, Control(0.5, 0.5, 12, 1, 0.5, 2, 0, 2))
    fleet.continuations["A>B"] = ("B>C",)
    enlist(fleet, 0, (0, 0))
    fleet.submit(0, Movement("A>B"))
    engine.step()
    snapshot = fleet.planning_report(0)
    neighbor = RobotReport(
        1, (8, -4), (0, 0), None, None, "D", None, False, False, tentative=("D>E",)
    )
    inputs = compose(catalogue, facility, 0, ((snapshot, 0), (neighbor, 0)), (), delays={})
    revised = JointPlan(
        tuple(replace(m, earliest=6) if m.robot == 1 else m for m in inputs.plan.motions)
    )
    rules = ResourceRules(frozenset({("B>C", "D>E")}))
    result = forecast(inputs, revised, CURVE, facility, rules)
    assert result.status is Status.OK
    assert (0, ("A>B", "B>C"), 0, 12) in result.occupied
    assert ("1:D>E", 12, 16) in result.schedule
    illegal = catalogue.route("B", "C")
    assert illegal is not None
    with pytest.raises(ValueError, match="protected prefix"):
        revised.substitute(0, illegal)
    again = forecast(inputs, revised, CURVE, facility, rules)
    assert result == again
    assert fleet.commitments[0].continuation == ("B>C",)
    assert engine.current_time == 0
    print("clearance", result.occupied)


def test_c12_pedestrian_delay_enters_cost_once(actual):
    from autonomy_at_scale.planning import CrossingDelays
    from autonomy_at_scale.planning_integration import JobReport

    facility, catalogue = actual
    crossing = next(c for c in facility.crossings if c.traversals)
    traversal = crossing.traversals[0]
    vertex = traversal.approach
    engine = Driver(80)
    fleet = Fleet(
        engine,
        facility.robot,
        Control.from_facility(
            facility, margin=0.2, sensing=12, clearance_margin=0, persistent_wait=2
        ),
        crossing_edges=facility.exposed_edges,
        narrow_edges=frozenset(facility.passage.edges),
    )
    # Reports use actual directed geometry; the synthetic released job is a fixture.
    channels = (
        Channel("robot", "central", "state", MessageKind.STATE, IdealLatency()),
        Channel("erp", "central", "job", MessageKind.STATE, IdealLatency()),
    )
    bus = InformationTransport(engine, channels, seed=570)
    pos = facility.robot.vertices[vertex].position
    robot = RobotReport(0, pos, (0, 0), None, None, vertex, 0, True, False)
    job = JobReport(0, 1000, 2, 0, "assigned", 0, vertex, traversal.departure, 20, 0, 0, 0)
    for source, stream, row in (("robot", "state", robot), ("erp", "job", job)):
        bus.publish(source, "central", stream, asdict(row))
    engine.step()
    engine.step()
    history = CrossingDelays(((c.identifier, "ordinary") for c in facility.crossings), 0)
    port = fleet.planner_port("central")
    base = project(
        port,
        facility,
        catalogue,
        robot_streams=(("robot", "state"),),
        production_streams=(("erp", "job"),),
        history=history,
        phase="ordinary",
    )
    for wait in (0, 0, 6, 10):
        history.observe(crossing.identifier, "ordinary", wait)
    delayed = project(
        port,
        facility,
        catalogue,
        robot_streams=(("robot", "state"),),
        production_streams=(("erp", "job"),),
        history=history,
        phase="ordinary",
    )
    rules = ResourceRules.for_facility(facility, facility.physical.robot_separation)
    a = forecast(base, base.plan, CURVE, facility, rules)
    b = forecast(delayed, delayed.plan, CURVE, facility, rules)
    assert a.status is b.status is Status.OK
    assert b.completions[0][1] - a.completions[0][1] == pytest.approx(4)
    assert b.holding - a.holding == pytest.approx(8)


def test_t09_full_planning_path_uses_no_shortest_path(actual, monkeypatch):
    from autonomy_at_scale import route_catalogue
    from autonomy_at_scale.facility_diagnostics import DirectedDistances
    from autonomy_at_scale.planning import allocate, reconsider

    _, catalogue = actual
    facility, _, _, port, streams = ports_line()
    local_catalogue = build(facility.robot, "fixture")

    def forbidden(*args, **kwargs):
        pytest.fail("online shortest-path construction invoked")

    monkeypatch.setattr(route_catalogue, "floyd_warshall", forbidden)
    monkeypatch.setattr(DirectedDistances, "__init__", forbidden)
    for _ in range(10_000):
        assert catalogue.distance("r/receiving/dock1", "r/D/dock1") > 0
    inputs = project(port, facility, local_catalogue, robot_streams=streams, horizon=10)
    from test_planning import request

    first = request(1, 1, "B", "B")
    second = request(2, 5, "B", "B")
    observed = replace(inputs.observed, requests=(first, second))
    assert allocate(observed, local_catalogue, CURVE, lambda *_: True)
    robot = replace(observed.robots[0], idle=False, assigned=1, before_pickup=True)
    assert reconsider(local_catalogue, CURVE, 0, robot, first, second, 1, 1, 1, 0).status == "ok"
    assert (
        forecast(
            inputs, inputs.plan, CURVE, facility, ResourceRules(frozenset()), horizon=10
        ).status
        is Status.OK
    )
    plan = inputs.plan
    prep = ConflictPreparation(ConflictIndex(ResourceRules(frozenset())), plan)
    assert prep.order(plan, ((0, 1),))[1] == 0


def test_t17_observed_live_sunk_distance():
    from autonomy_at_scale.planning import reconsider
    from autonomy_at_scale.production import Leg
    from autonomy_at_scale.trajectory import TrajectorySegment
    from test_production import attach, job

    graph = embedded(
        {"start": (-50, 0), "A": (0, 0), "B": (5, 0), "dispatch": (10, 0)},
        (("start", "A"), ("A", "B"), ("B", "dispatch"), ("dispatch", "A"), ("dispatch", "B")),
    )
    facility = replace(build_facility(), robot=graph)
    catalogue = build(graph, "fixture")
    outcomes = []
    for moved in (True, False):
        engine = Driver(80)
        model = attach(engine)
        fleet = Fleet(engine, graph, Control(0.5, 0.5, 12, 1, 0.5, 2, 0, 2))
        bus = InformationTransport(
            engine, (Channel("erp", "local", "jobs", MessageKind.STATE, IdealLatency()),), seed=570
        )
        engine.register_entity(
            ROBOT,
            0,
            TrajectorySegment(0, (-50, 0) if moved else (0, 0), (1, 0) if moved else (0, 0), 50, 0),
        )

        def release(fleet=fleet, model=model, bus=bus):
            fleet.enlist(0)
            model.release(job(0, 50, 1000, holding=1, route=(Leg("A", "B"),)))
            model.release(job(1, 50, 1000, holding=5, route=(Leg("B", "dispatch"),)))
            model.assign(0, 0)
            bus.publish("erp", "local", "jobs", tuple(asdict(r) for r in model.planning_reports()))

        engine.at(50, release)
        engine.step()
        engine.step()
        engine.step()
        inputs = project(
            fleet.planner_port("local", robot=0),
            facility,
            catalogue,
            production_streams=(("erp", "jobs"),),
        )
        requests = inputs.observed.requests
        before = model.costs(), model.distance_by_robot()
        outcomes.append(
            reconsider(
                catalogue,
                CURVE,
                50,
                inputs.observed.robots[0],
                requests[0],
                requests[1],
                1,
                1,
                1,
                0,
            )
        )
        assert before == (model.costs(), model.distance_by_robot())
        assert before[1][0][0] == (50 if moved else 0)
    assert outcomes[0] == outcomes[1] and outcomes[0].status == "ok"
    print("T17", outcomes[0])


def test_t20_t44_actual_authorized_candidate_batch(actual):
    from dataclasses import fields

    from autonomy_at_scale.pedestrian_execution import PedestrianEngine
    from autonomy_at_scale.pedestrian_trips import PedestrianTrips, Workforce
    from autonomy_at_scale.planning import CrossingDelays
    from autonomy_at_scale.planning_integration import ForecastPreparation, JobReport

    facility, catalogue = actual
    engine = PedestrianEngine(200, facility, root_seed=570)
    engine.attach_workforce(PedestrianTrips(facility), Workforce())
    fleet = Fleet(
        engine,
        facility.robot,
        Control.from_facility(
            facility,
            margin=0.2,
            sensing=12,
            clearance_margin=0,
            persistent_wait=2,
        ),
    )
    readers = (("trusted-robot-reporter", "robots"), ("ERP", "obligations"))
    bus = InformationTransport(
        engine,
        tuple(
            Channel(source, "central", stream, MessageKind.STATE, IdealLatency())
            for source, stream in readers
        ),
        seed=570,
    )
    east, west = "r/narrow/east", "r/narrow/west"
    active_edge = f"{west}>{east}"
    exit_edge = f"{east}>r/40,54/out/40,46"
    enlist(fleet, 0, facility.robot.vertices[west].position)
    fleet.tentative(0, (active_edge, exit_edge))
    fleet.submit(0, Movement(active_edge))

    bypass = catalogue.edge_by_name["r/57,3/out/57,46>r/57,46/in/57,3"]
    for robot, along in ((1, 5), (2, 15)):
        a = facility.robot.vertices[bypass.source].position
        b = facility.robot.vertices[bypass.destination].position
        point = tuple(x + (y - x) * along / bypass.length for x, y in zip(a, b, strict=True))
        enlist(fleet, robot, point)
        fleet.submit(robot, Movement(bypass.identifier, 8))
    engine.step()

    reports = [fleet.planning_report(i) for i in range(3)]
    target = "r/21,54/out/21,46"
    source = "r/40,54/in/40,74"
    position = facility.robot.vertices[source].position
    reports.append(RobotReport(3, position, (0, 0), None, None, source, 30, True, False))
    first = "r/receiving/dock1"
    reports.append(
        RobotReport(
            4, facility.robot.vertices[first].position, (0, 0), None, None, first, 40, False, False
        )
    )
    jobs = (
        JobReport(3, 20, 2, 1, "assigned", 30, source, target, 150, 130, 2, 2),
        JobReport(4, 50, 1, 2, "assigned", 40, "r/D/dock1", "r/B/dock1", 100, 40, 2, 2),
    )
    bus.publish(*("trusted-robot-reporter", "central", "robots"), tuple(asdict(r) for r in reports))
    bus.publish(*("ERP", "central", "obligations"), tuple(asdict(j) for j in jobs))
    engine.step()
    engine.step()
    delays = CrossingDelays(((c.identifier, "ordinary") for c in facility.crossings), 0)
    for c in facility.crossings:
        delays.observe(c.identifier, "ordinary", 4)
    inputs = project(
        fleet.planner_port("central"),
        facility,
        catalogue,
        robot_streams=(readers[0],),
        production_streams=(readers[1],),
        history=delays,
        phase="ordinary",
    )
    assert not inputs.unavailable and len(inputs.plan.motions) == 5
    rules = ResourceRules.for_facility(facility, facility.physical.robot_separation)
    candidates = substitutions(inputs.plan, catalogue)
    streams = engine._streams
    assert streams is not None

    def fingerprint():
        model = engine._production
        return (
            dict(engine._entities),
            tuple(engine._calendar._heap),
            engine._calendar._next_sequence_id,
            tuple(
                (i, c.token, c.target, c.continuation, c.stopped)
                for i, c in fleet.commitments.items()
            ),
            dict(fleet._owners),
            engine.counters,
            inputs.plan,
            tuple(getattr(streams, f.name).bit_generator.state for f in fields(streams)),
            (model.costs(), tuple(model._assigned), frozenset(model._loaded)) if model else None,
        )

    before = fingerprint()
    prepared = ForecastPreparation(inputs, facility, rules)
    incumbent = None
    candidate_results = []
    for i, candidate in enumerate(candidates):
        result = forecast(
            inputs,
            candidate,
            CURVE,
            facility,
            rules,
            access_order=tuple(combinations(range(5), 2)),
            prepared=prepared,
        )
        if result.status is Status.OK:
            expected = sum(
                job.job.cost(CURVE, inputs.now, dict(result.completions)[job.job.job])
                for job in inputs.jobs
            )
            expected += CURVE.eta * sum(
                m.origin.prefix_distance + m.route.distance for m in candidate.motions
            )
            assert result.objective == pytest.approx(expected, abs=1e-9)
        candidate_results.append(result)
        if i == 0:
            incumbent = result
        print(
            "actual candidate",
            i,
            [m.route.identifier for m in candidate.motions],
            result.status,
            result.completions,
            (result.holding, result.lateness, result.motion),
            result.positions,
            result.occupied,
        )
    assert incumbent is not None
    assert incumbent.status is Status.OK
    assert max(t for _, t in incumbent.completions) > 120
    assert incumbent.occupied[0][1] == (active_edge, exit_edge)
    assert candidates[1].motions[4] == candidates[0].motions[4]
    assert dict(candidate_results[1].completions)[4] < dict(incumbent.completions)[4]
    assert (
        forecast(
            inputs,
            inputs.plan,
            CURVE,
            facility,
            rules,
            access_order=tuple(combinations(range(5), 2)),
            prepared=prepared,
        )
        == incumbent
    )
    reverse = tuple((b, a) for a, b in combinations(range(5), 2))
    alternate = forecast(
        inputs, inputs.plan, CURVE, facility, rules, access_order=reverse, prepared=prepared
    )
    print("actual alternative", alternate.status, alternate.detail, alternate.completions)
    assert before == fingerprint()


def test_c08_all_thirteen_candidates():
    from test_planning import graph

    network = graph(
        (
            ("A", "D", 10, "n"),
            ("A", "B", 5, "ab"),
            ("B", "D", 9, "p"),
            ("A", "C", 11, "ac"),
            ("C", "D", 9, "cd"),
        )
    )
    catalogue = build(network, "fixture", narrow=frozenset({"n"}), crossings=frozenset({"n", "p"}))
    route = catalogue.route("A", "D")
    assert route is not None
    plan = JointPlan(tuple(Motion(i, Origin("A"), route, 1, 0) for i in range(6)))
    candidates = substitutions(plan, catalogue)
    assert len(candidates) == len(set(candidates)) == 13
    assert all(
        sum(a.route != b.route for a, b in zip(plan.motions, c.motions, strict=True)) == 1
        for c in candidates[1:]
    )


def test_t20_live_loaded_reservation_and_rng_isolation(actual, monkeypatch):
    from dataclasses import fields

    from autonomy_at_scale import production
    from autonomy_at_scale.central_optimizer import optimize
    from autonomy_at_scale.pedestrian_execution import PedestrianEngine
    from autonomy_at_scale.pedestrian_trips import PedestrianTrips, Workforce
    from autonomy_at_scale.planning_integration import ForecastPreparation
    from autonomy_at_scale.production import Leg, Production
    from autonomy_at_scale.production_economics import ErlangService, TransportEstimate
    from test_production import job

    facility, catalogue = actual
    engine = PedestrianEngine(200, facility, root_seed=570)
    engine.attach_workforce(PedestrianTrips(facility), Workforce())
    pickup = ErlangService(1, 1)
    model = Production(
        engine,
        CURVE,
        seed=570,
        pickup=pickup,
        dropoff=pickup,
        nominal=TransportEstimate(0, 0, 1.5, 1, 1, 1),
        distances=catalogue,
    )
    monkeypatch.setattr(production, "sample_erlang", lambda *_: 1)
    fleet = Fleet(
        engine,
        facility.robot,
        Control.from_facility(
            facility,
            margin=0.2,
            sensing=12,
            clearance_margin=0,
            persistent_wait=2,
        ),
    )
    source, target = "r/receiving/dock1", "r/D/dock1"
    enlist(fleet, 0, facility.robot.vertices[source].position)
    transport = InformationTransport(
        engine,
        (Channel("ERP", "local", "job", MessageKind.STATE, IdealLatency()),),
        seed=570,
    )
    model.release(job(route=(Leg(source, target),)))
    model.assign(0, 0)
    model.start_pickup(0)
    while not fleet.status(0).loaded:
        engine.step()
    direct = catalogue.route(source, target)
    assert direct is not None
    fleet.submit(0, Movement(direct.edges[0]))
    engine.step()
    transport.publish("ERP", "local", "job", asdict(model.planning_reports()[0]))
    engine.step()
    assert fleet.status(0).resources and fleet.status(0).loaded and model._assigned
    streams = engine._streams
    assert streams is not None

    def snapshot():
        return (
            dict(engine._entities),
            tuple(engine._calendar._heap),
            engine._calendar._next_sequence_id,
            dict(model._assigned),
            frozenset(model._loaded),
            model.inspect(0),
            model.costs(),
            fleet.status(0),
            fleet.commitments[0].token,
            fleet.commitments[0].continuation,
            tuple(getattr(streams, f.name).bit_generator.state for f in fields(streams)),
        )

    before = snapshot()
    inputs = project(
        fleet.planner_port("local", robot=0),
        facility,
        catalogue,
        production_streams=(("ERP", "job"),),
    )
    assert not inputs.unavailable
    rules = ResourceRules.for_facility(facility, facility.physical.robot_separation)
    prepared = ForecastPreparation(inputs, facility, rules)
    candidates = substitutions(inputs.plan, catalogue)
    assert len(candidates) >= 2
    results = tuple(
        forecast(inputs, option, CURVE, facility, rules, prepared=prepared) for option in candidates
    )
    assert all(result.status is Status.OK for result in results)
    search = optimize(inputs, catalogue, facility, rules, CURVE)
    assert len(search.candidates) >= 2
    assert all(candidate.value.objective is not None for candidate in search.candidates)
    assert before == snapshot()
    print("T20 loaded", model._loaded, "candidate objectives", [r.objective for r in results])


def test_t47_delayed_central_and_unobserved_remote_mutation():
    from autonomy_at_scale.information import ErlangLatency
    from autonomy_at_scale.planning_integration import JobReport

    facility, _ = setup_line()
    catalogue = build(facility.robot, "fixture")
    engine = Driver(20)
    fleet = Fleet(engine, facility.robot, Control(0.5, 0.5, 12, 1, 0.5, 2, 0, 2))
    enlist(fleet, 0, (0, 0))
    segment(engine, ROBOT, 1, (80, 0), (0, 0))
    bus = InformationTransport(
        engine,
        (
            Channel("remote", "central", "physical", MessageKind.STATE, ErlangLatency(2, 1)),
            Channel("ERP", "central", "jobs", MessageKind.STATE, IdealLatency()),
        ),
        seed=570,
    )
    pose = RobotReport(1, (100, 0), (0, 0), None, None, "B", None, False, False)
    remote = bus.publish("remote", "central", "physical", asdict(pose))
    job = JobReport(7, 5, 2, 1, "unassigned", 3, "A", "B", 10, 0, 1, 1)
    bus.publish("ERP", "central", "jobs", asdict(job))
    engine.step()
    central = fleet.planner_port("central")
    local = fleet.planner_port("local", robot=0)
    restricted = project(local, facility, catalogue)
    prior = project(
        central,
        facility,
        catalogue,
        robot_streams=(("remote", "physical"),),
        production_streams=(("ERP", "jobs"),),
    )
    assert not prior.observed.robots and [j.job.job for j in prior.jobs] == [7]
    from autonomy_at_scale.trajectory import TrajectorySegment

    engine.at(0, lambda: engine._install((ROBOT, 1), TrajectorySegment(0, (80, 0), (1, 0), 20, 1)))
    engine.step()
    assert engine.current_time == 0
    assert restricted == project(local, facility, catalogue)
    engine.step()
    assert engine.current_time == remote.available
    observed = project(
        central,
        facility,
        catalogue,
        robot_streams=(("remote", "physical"),),
        production_streams=(("ERP", "jobs"),),
    )
    assert observed.observed.robots[0].origin.vertex == "B"
    assert observed.estimates
    assert not project(local, facility, catalogue).jobs


def test_automatic_capacity_one_dock_includes_handling(actual):
    from autonomy_at_scale.planning_integration import JobReport

    facility, catalogue = actual
    target = "r/receiving/dock1"
    origins = ("r/A/dock1", "r/A/dock2")
    robots = tuple(
        (
            RobotReport(
                i,
                facility.robot.vertices[vertex].position,
                (0, 0),
                None,
                None,
                vertex,
                i,
                True,
                False,
            ),
            0.0,
        )
        for i, vertex in enumerate(origins)
    )
    jobs = tuple(
        (JobReport(i, 1000, 1, 0, "assigned", i, vertex, target, 100, 0, 2, 3), 0.0)
        for i, vertex in enumerate(origins)
    )
    inputs = compose(catalogue, facility, 0, robots, jobs, delays={})
    rules = ResourceRules.for_facility(facility, facility.physical.robot_separation)
    result = forecast(inputs, inputs.plan, CURVE, facility, rules, access_order=((0, 1),))
    assert result.status is Status.OK
    spans = [
        (robot, start, end)
        for robot, edges, start, end in result.occupied
        if f"dock:{target}" in edges
    ]
    assert len(spans) == 2 and spans[0][2] <= spans[1][1]
    for robot, motion in enumerate(inputs.plan.motions):
        assert motion.handling == 3
        last_edge = motion.route.edges[-1]
        edge_end = next(end for key, _, end in result.schedule if key == f"{robot}:{last_edge}")
        assert dict((i, end) for i, _, end in spans)[robot] - edge_end == pytest.approx(3)
