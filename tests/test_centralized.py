"""P3.3 centralized orchestration, economic and facility fixtures."""

from dataclasses import replace
from math import log

import pytest

from autonomy_at_scale.central_optimizer import Candidate, optimize, select, smith_ratio
from autonomy_at_scale.centralized import Blockages, Configuration, Replanning
from autonomy_at_scale.facility import build_facility
from autonomy_at_scale.planning import (
    Completion,
    Constraint,
    Forecast,
    JointPlan,
    Motion,
    Obligation,
    Origin,
    ResourceRules,
    Status,
    Task,
    evaluate,
)
from autonomy_at_scale.planning_conflicts import substitutions
from autonomy_at_scale.planning_integration import Input, Position, RobotReport, compose, forecast
from autonomy_at_scale.route_catalogue import build, build_facility_catalogue
from test_planning import CURVE, graph


def opportunities(end, exceptional=(), routine=60, minimum=10):
    instants = sorted(
        [(float(t), "routine") for t in range(0, end, routine)]
        + [(float(t), "exceptional") for t in exceptional]
    )
    replan = Replanning(minimum)
    calls = []
    for now, reason in instants:
        if replan.due is not None and replan.due < now:
            due = replan.due
            replan.consume(due, called=True)
            calls.append(due)
        replan.request(now, reason)
        if replan.due == now:
            replan.consume(now, called=True)
            calls.append(now)
    if replan.due is not None and replan.due < end:
        due = replan.due
        replan.consume(due, called=True)
        calls.append(due)
    return calls, replan


def test_m01_m02_m03_m04_replanning_schedule():
    assert opportunities(240)[0] == [0, 60, 120, 180]
    calls, coalescer = opportunities(60, (2, 4, 7))
    assert calls == [0, 10] and coalescer.coalesced == 2
    calls, coalescer = opportunities(180, (55,))
    assert calls == [0, 55, 65, 120] and coalescer.deferrals == 1
    calls, coalescer = opportunities(28_800, tuple(range(1, 28_800)))
    assert len(calls) == 2880 and all(b - a == 10 for a, b in zip(calls, calls[1:], strict=False))
    assert coalescer.due == 28_800 and len(coalescer.reasons) == 1
    print("M01–M04", calls[:4], calls[-1], len(calls), coalescer.coalesced)


def test_m06_m07_m08_blockage_episode_tracking():
    tracker = Blockages(15)
    assert tracker.observe(0, False, 0) is None
    first = tracker.observe(0, True, 10)
    assert first is not None and first.started + tracker.threshold == 25
    assert tracker.observe(0, True, 25) is None and tracker.observe(0, True, 39) is None
    tracker.observe(0, False, 40)
    second = tracker.observe(0, True, 50)
    assert second is not None and second.started + tracker.threshold == 65
    assert second.token != first.token
    assert tracker.observe(1, False, 30) is None
    assert 1 not in tracker.active


def catalogue_fixture():
    return build(
        graph(
            (
                ("A", "D", 10, "n"),
                ("A", "B", 5, "ab"),
                ("B", "D", 9, "p"),
                ("A", "C", 11, "ac"),
                ("C", "D", 9, "cd"),
                ("B", "C", 25, "bc"),
            )
        ),
        "central-test",
        narrow=frozenset({"n"}),
        crossings=frozenset({"n", "p"}),
    )


def test_m13_m14_m15_route_set_and_prefix():
    c = catalogue_fixture()
    all_routes = [c.route(a, b) for a, b in (("A", "D"), ("B", "D"), ("A", "B"), ("C", "D"))]
    assert all(r is not None for r in all_routes)
    a, b, ab, cd = all_routes
    assert a and b and ab and cd
    plan = JointPlan(tuple(Motion(i, Origin("A", 5, 5), a, 1, 0) for i in range(6)))
    choices = substitutions(plan, c)
    assert len(choices) == len(set(choices)) == 13
    assert all(m.origin.prefix_distance == 5 for candidate in choices for m in candidate.motions)
    assert all(
        sum(a.route != b.route for a, b in zip(plan.motions, p.motions, strict=True)) <= 1
        for p in choices
    )
    mixed = JointPlan(
        tuple(Motion(i, Origin(r.nodes[0]), r, 1, 0) for i, r in enumerate((ab, b, a, cd)))
    )
    assert len(substitutions(mixed, c)) == 4
    with pytest.raises(ValueError, match="protected prefix"):
        plan.substitute(0, b)


def test_m16_m17_m31_m40_exact_selection():
    c = catalogue_fixture()
    routes = c.candidates("A", "D")
    plans = tuple(JointPlan((Motion(0, Origin("A"), route, 1, 0),)) for route in routes)
    a, b, d = tuple(
        Candidate(p, Forecast(Status.OK, holding=cost), incumbent=i == 0)
        for i, (p, cost) in enumerate(zip(plans, (100, 90, 95), strict=True))
    )
    equal = replace(b, value=Forecast(Status.OK, holding=100 - 1e-10))
    for candidates in ((a, b, d), (d, b, a), (b, a, d)):
        assert select(candidates) == (b, False)
    assert a.value.holding - b.value.holding == 10
    assert select((equal, a)) == (a, False)
    invalid = replace(a, value=Forecast(Status.BLOCKED))
    assert select((invalid,)) == (invalid, True)
    with pytest.raises(ValueError):
        Configuration(cooldown=0)


def test_m18_m19_m21_nonlinear_and_fleet_selection():
    parent = Obligation(0, 0, 1, 2, 0)
    tasks = (Completion(parent, (("end", 0),)),)
    a = evaluate(0, CURVE, (Task("end", 10, distance=50),), (), tasks)
    b = evaluate(0, CURVE, (Task("end", 20),), (), tasks)
    assert a.objective == pytest.approx(60 + 20 / log(2), abs=1e-10)
    assert b.objective == pytest.approx(20 + 60 / log(2), abs=1e-10)
    assert a.objective is not None and b.objective is not None and a.objective < b.objective
    jobs = tuple(
        Completion(Obligation(i, 100, h, 0, 0), ((str(i), 0),)) for i, h in enumerate((1, 5))
    )
    incumbent = evaluate(0, CURVE, (Task("0", 20), Task("1", 20)), (), jobs)
    alternate = evaluate(0, CURVE, (Task("0", 15), Task("1", 24)), (), jobs)
    assert incumbent.objective == 120 and alternate.objective == 135
    plan = JointPlan(())
    assert select((Candidate(plan, alternate), Candidate(plan, incumbent, incumbent=True)))[
        0
    ].incumbent


def test_m20_smith_ratio():
    assert smith_ratio(8, 20) == 0.4 and smith_ratio(3, 5) == 0.6
    assert 8 * 20 + 3 * 25 == 235 and 3 * 5 + 8 * 25 == 215


def test_m29_m30_continuation_and_structural_cycle():
    facility = build_facility()
    g = graph((("A", "B", 30, "ab"),))
    facility = replace(facility, robot=g, crossings=(), exposed_edges=frozenset())
    facility = replace(
        facility, physical=replace(facility.physical, robot_radius=0.5, robot_separation_margin=0.5)
    )
    c = build(g, "blocked-fixture")
    route = c.route("B", "B")
    assert route is not None
    plan = JointPlan((Motion(0, Origin("B", 30, 33.5), route, 1, 0),))
    from autonomy_at_scale.planning import Observations

    view = Input(
        0,
        Observations(0, (), ()),
        plan,
        (Completion(Obligation(0, 1000, 2, 0, 0), (("0:terminal", 0),)),),
        (),
        (),
        (Position(0, "ab", 5, 1, 120), Position(1, "ab", 10, 0, 120)),
        {},
        (),
        (),
    )
    result = forecast(
        view, plan, CURVE, facility, ResourceRules(frozenset()), continue_blockage=True
    )
    assert result.completions == ((0, 150),) and result.holding == 300
    assert result.continuation == (0,)
    cycle = (Constraint("a", "b", 2), Constraint("b", "c", 3), Constraint("c", "a", 1))
    infeasible = evaluate(0, CURVE, (Task("a", 2), Task("b", 3), Task("c", 1)), cycle, ())
    assert infeasible.status is Status.INFEASIBLE and infeasible.objective is None


def test_m38_m39_candidate_search_pure_and_no_online_graph_search(monkeypatch):
    from autonomy_at_scale import route_catalogue
    from autonomy_at_scale.facility_diagnostics import DirectedDistances

    facility = build_facility()
    catalogue = build_facility_catalogue(facility)

    def forbidden(*args, **kwargs):
        pytest.fail("online shortest path")

    monkeypatch.setattr(route_catalogue, "floyd_warshall", forbidden)
    monkeypatch.setattr(DirectedDistances, "__init__", forbidden)
    docks = tuple(dock.vertex for dock in facility.docks)
    reports = []
    for i, dock in enumerate(docks[:5]):
        route = catalogue.route(dock, docks[-i - 1])
        assert route is not None
        reports.append(
            (
                RobotReport(
                    i,
                    facility.robot.vertices[dock].position,
                    (0, 0),
                    None,
                    None,
                    dock,
                    None,
                    False,
                    False,
                    tentative=(route.edges[-1],),
                ),
                0.0,
            )
        )
    reports = tuple(reports)
    inputs = compose(catalogue, facility, 0, reports, (), delays={})
    rules = ResourceRules.for_facility(facility, facility.physical.robot_separation)
    first = optimize(inputs, catalogue, facility, rules, CURVE)
    second = optimize(inputs, catalogue, facility, rules, CURVE)
    assert len(first.candidates) >= 5
    assert first.selected == second.selected
    assert first.candidates == second.candidates
    print("M38/M39", len(first.candidates), first.selected.value.objective)


def _line_engine(lengths, horizon, monkeypatch):
    from itertools import accumulate
    from typing import cast

    from autonomy_at_scale import production
    from autonomy_at_scale.centralized import CentralEngine, Centralized
    from autonomy_at_scale.des import ROBOT
    from autonomy_at_scale.facility import Dock
    from autonomy_at_scale.information import IdealLatency
    from autonomy_at_scale.physical_diagnostics import DiagnosticMode
    from autonomy_at_scale.production import Production
    from autonomy_at_scale.production_economics import ErlangService, TransportEstimate
    from autonomy_at_scale.robot_execution import Control, Fleet
    from autonomy_at_scale.trajectory import TrajectorySegment
    from test_des_traversal import embedded

    points = {str(i): (float(x), 0.0) for i, x in enumerate(accumulate((0, *lengths)))}
    g = embedded(points, tuple((str(i), str(i + 1)) for i in range(len(lengths))))
    g = replace(
        g,
        vertices={key: replace(vertex, role="dock") for key, vertex in g.vertices.items()},
        edges=tuple(replace(edge, infrastructure="ordinary") for edge in g.edges),
    )
    facility = build_facility()
    facility = replace(
        facility,
        robot=g,
        physical=replace(facility.physical, robot_speed=1),
        exposed_edges=frozenset(),
        crossings=(),
        passage=replace(facility.passage, edges=cast("tuple[str,str]", ())),
        docks=tuple(Dock(name, name) for name in points),
    )
    c = build(g, "controlled")
    e = CentralEngine(horizon, facility, root_seed=570, diagnostic_mode=DiagnosticMode.OFF)
    f = Fleet(
        e,
        g,
        Control.from_facility(
            facility, margin=0.2, sensing=12, clearance_margin=0, persistent_wait=15
        ),
    )
    e.register_entity(ROBOT, 0, TrajectorySegment(0, (0, 0), (0, 0), horizon, 0))
    f.enlist(0)
    service = ErlangService(1, 1)
    model = Production(
        e,
        CURVE,
        seed=570,
        pickup=service,
        dropoff=service,
        nominal=TransportEstimate(0, 0, 1, 1, 1, 1),
        distances=c,
    )
    monkeypatch.setattr(production, "sample_erlang", lambda *_: 1)
    planner = Centralized(
        e, f, model, c, Configuration(), latency=IdealLatency(), communication_seed=570
    )
    return e, f, model, planner


def test_m09_two_tasks_execute_between_epochs(monkeypatch):
    from autonomy_at_scale.production import Job, Leg

    e, _, model, planner = _line_engine((18, 13), 60, monkeypatch)
    model.schedule_release(Job(0, 0, 100, 2, 0, (Leg("0", "1"),)))
    model.schedule_release(Job(1, 0, 100, 1, 0, (Leg("1", "2"),)))
    # Suppress exceptional optimizer work only; preserve ordinary authority/execution.
    request = planner.request
    monkeypatch.setattr(
        planner, "request", lambda reason: request(reason) if reason == "routine" else None
    )
    completions = []
    previous = 0
    while e.step() is not None:
        if model.completed != previous:
            completions.append(e.current_time)
            previous = model.completed
    assert completions == [20, 35]
    assert planner.stats["routine"] == 1
    print("M09 completion epochs", completions)


def test_m10_m11_m12_motion_executes_independent_of_forecast_horizon(monkeypatch):
    from autonomy_at_scale import production
    from autonomy_at_scale.des import ROBOT
    from autonomy_at_scale.production import Job, Leg

    e, f, model, planner = _line_engine((4, 4, 4, 4, 4), 59, monkeypatch)
    model.schedule_release(Job(0, 0, 100, 1, 0, (Leg("0", "5"),)))
    first, last = None, None
    while e.step() is not None:
        state = f.status(0)
        if state.loaded and state.velocity == (1, 0) and first is None:
            first = e.current_time
        if state.position == (20, 0) and last is None:
            last = e.current_time
    assert first == 1 and last == 21 and f.clearances == 5 and model.completed == 1
    assert planner.stats["routine"] == 1
    e, f, model, _ = _line_engine((18,), 58, monkeypatch)
    draws = iter((12, 1))
    monkeypatch.setattr(production, "sample_erlang", lambda *_: next(draws))
    model.schedule_release(Job(0, 0, 100, 1, 0, (Leg("0", "1"),)))
    timing = {}
    while e.step() is not None:
        if f.status(0).loaded and f.status(0).velocity == (1, 0):
            timing.setdefault("start", e.current_time)
        if e.position_of(ROBOT, 0) == (18, 0):
            timing.setdefault("arrival", e.current_time)
    assert timing == {"start": 12, "arrival": 30}
    e, _, model, _ = _line_engine((180,), 200, monkeypatch)
    model.schedule_release(Job(0, 0, 400, 1, 0, (Leg("0", "1"),)))
    while (event := e.step()) is not None:
        if event.time >= 120:
            assert e.position_of(ROBOT, 0)[0] > 0
            break
    e.run()
    assert model.completed == 1 and e.position_of(ROBOT, 0) == (180, 0)
    print("M10/M11/M12", first, last, timing, e.position_of(ROBOT, 0))


def test_m37_stale_assignment_command_does_not_apply(monkeypatch):
    from autonomy_at_scale.centralized import RouteCommand
    from autonomy_at_scale.des import ROBOT
    from autonomy_at_scale.production import Job, Leg

    engine, fleet, model, controller = _line_engine((18, 13), 30, monkeypatch)
    # Enact the authoritative change before delivery of an earlier route command.
    model.release(Job(0, 0, 200, 1, 0, (Leg("0", "1"),)))
    model.release(Job(1, 0, 200, 1, 0, (Leg("0", "2"),)))
    model.assign(0, 0)
    model.switch_assignment(0, 0, 1)
    controller._commands[0] = RouteCommand(0, 0, 1, ("0>1",), "0", "1")
    controller._apply(0)
    assert model._assigned[0].identifier == 1 and fleet.routes[0] == ()
    assert engine.position_of(ROBOT, 0) == (0, 0) and not fleet.commitments
    assert controller.stats["stale_commands"] == 1


def test_m28_finite_nominal_follower_restart():
    from autonomy_at_scale.planning import Observations
    from autonomy_at_scale.planning_integration import predictions

    facility = build_facility()
    g = graph((("A", "B", 30, "ab"),))
    facility = replace(
        facility,
        robot=g,
        crossings=(),
        exposed_edges=frozenset(),
        physical=replace(facility.physical, robot_radius=0.5, robot_separation_margin=0.5),
    )
    route = build(g, "finite-clearance").route("B", "B")
    assert route is not None
    plan = JointPlan((Motion(0, Origin("B", 25, 25), route, 1, 0),))
    positions = (Position(0, "ab", 5, 1, 25), Position(1, "ab", 10, 0, 120))
    assert predictions(positions, 1.5, 120)[0] == (0, 8.5, 3.5, True)
    view = Input(
        0,
        Observations(0, (), ()),
        plan,
        (Completion(Obligation(0, 1000, 2, 0, 0), (("0:terminal", 0),)),),
        (),
        (),
        positions,
        {},
        (),
        (),
        following_release=((1, 8),),
    )
    result = forecast(
        view, plan, CURVE, facility, ResourceRules(frozenset()), continue_blockage=True
    )
    assert result.restarts == (0,) and not result.continuation
    assert result.completions == ((0, 29.5),) and result.holding == 59


def test_m23_m24_m25_m26_deliberate_order_uses_common_arbiter(monkeypatch):
    from typing import cast

    from autonomy_at_scale import production
    from autonomy_at_scale.central_optimizer import Gate
    from autonomy_at_scale.centralized import CentralEngine, Centralized
    from autonomy_at_scale.des import ROBOT
    from autonomy_at_scale.facility import Dock
    from autonomy_at_scale.information import IdealLatency
    from autonomy_at_scale.physical_diagnostics import DiagnosticMode
    from autonomy_at_scale.production import Job, Leg, Production
    from autonomy_at_scale.production_economics import ErlangService, TransportEstimate
    from autonomy_at_scale.robot_execution import Control, Fleet
    from autonomy_at_scale.trajectory import TrajectorySegment
    from test_des_traversal import embedded

    g = embedded({"A": (-5, 0), "B": (5, 0), "C": (0, -5), "D": (0, 5)}, (("A", "B"), ("C", "D")))
    g = replace(
        g, vertices={key: replace(vertex, role="dock") for key, vertex in g.vertices.items()}
    )
    base = build_facility()
    facility = replace(
        base,
        robot=g,
        physical=replace(base.physical, robot_speed=1),
        exposed_edges=frozenset(),
        crossings=(),
        passage=replace(base.passage, edges=cast("tuple[str,str]", ())),
        docks=tuple(Dock(key, key) for key in g.vertices),
    )
    c = build(g, "intersection")
    engine = CentralEngine(30, facility, root_seed=570, diagnostic_mode=DiagnosticMode.OFF)
    fleet = Fleet(
        engine,
        g,
        Control.from_facility(
            facility, margin=0.2, sensing=12, clearance_margin=0, persistent_wait=15
        ),
    )
    jobs = (("A", "B"), ("C", "D"))
    for i, (source, _) in enumerate(jobs):
        engine.register_entity(
            ROBOT, i, TrajectorySegment(0, g.vertices[source].position, (0, 0), 30, 0)
        )
        fleet.enlist(i)
    service = ErlangService(1, 1)
    model = Production(
        engine,
        CURVE,
        seed=570,
        pickup=service,
        dropoff=service,
        nominal=TransportEstimate(0, 0, 1, 1, 1, 1),
        distances=c,
    )
    monkeypatch.setattr(production, "sample_erlang", lambda *_: 1)
    controller = Centralized(
        engine, fleet, model, c, Configuration(), latency=IdealLatency(), communication_seed=570
    )
    for i, (source, target) in enumerate(jobs):
        model.release(Job(i, 0, 200, 1, 0, (Leg(source, target),)))
        model.assign(i, i)
        model.start_pickup(i)
    while len(model._loaded) < 2:
        assert engine.step() is not None
    controller._install_gates((Gate(1, "C>D", 0, "A>B", "1:C>D", "0:A>B"),))
    epochs = {}
    while engine.step() is not None:
        for robot in fleet.commitments:
            epochs.setdefault(robot, engine.current_time)
    assert epochs == {1: 1, 0: 11}
    assert model.completed == 2
    assert fleet.denied >= 1 and controller.stats["deliberate_gate_installs"] == 1
    print("M23–M26 admission epochs", epochs)


def test_m05_m32_telemetry_and_cooldown_do_not_idle_motion(monkeypatch):
    from dataclasses import asdict

    from autonomy_at_scale.production import Job, Leg

    engine, fleet, model, controller = _line_engine((20,), 59, monkeypatch)
    # The t=0 optimization is represented as an already completed cooldown epoch.
    controller.replan.last = 0
    for _ in range(1000):
        controller.info.publish("robot:0", "central", "pose", asdict(fleet.planning_report(0)))
    model.schedule_release(Job(0, 4, 100, 1, 0, (Leg("0", "1"),)))
    start = None
    due = None
    while engine.step() is not None:
        if engine.current_time < 4:
            assert not controller.stats["calls"]
        if model._assigned and due is None:
            due = controller.replan.due
        if fleet.status(0).velocity == (1, 0) and start is None:
            start = engine.current_time
    assert start == 5 and due == 10
    assert model.completed == 1
    assert controller.stats["calls"] == 0 and controller.stats["skipped_no_motion"] == 1
    print("M05/M32", start, due, controller.stats["skipped_no_motion"])


def test_m35_erp_deadline_revision_visible_at_delivery_epoch(monkeypatch):
    from autonomy_at_scale.production import DeadlineShock, Job, Leg

    engine, _, model, controller = _line_engine((18,), 40, monkeypatch)
    model.schedule_release(Job(0, 0, 50, 1, 1, (Leg("0", "1"),)))
    model.schedule_shock(10, DeadlineShock(0, absolute=20))
    while (event := engine.step()) is not None:
        if event.time == 10 and controller.jobs[0][0].deadline != 20:
            assert model.inspect(0).deadline == 20
            assert controller.jobs[0][0].deadline == 50
            break
    while controller.jobs[0][0].deadline != 20:
        assert engine.step() is not None
    assert engine.current_time == 10 and controller.replan.requests["deadline_revision"] == 1


def test_m41_realized_ledger_does_not_use_forecast_motion_distance(monkeypatch):
    from autonomy_at_scale.production import Job, Leg

    engine, _, model, _ = _line_engine((14,), 60, monkeypatch)
    model.economics = replace(CURVE, eta=0.5)
    model.schedule_release(Job(0, 0, 500, 1, 0, (Leg("0", "1"),)))
    initial = model.costs()
    prediction = evaluate(0, model.economics, (Task("route", 10, distance=10),), (), ())
    assert prediction.motion == 5 and model.costs() == initial
    engine.run()
    assert model.completed == 1 and model.costs().motion == 7


def test_m42_unfinished_blocked_work_retains_cost(monkeypatch):
    from autonomy_at_scale.des import ROBOT
    from autonomy_at_scale.production import Job, Leg
    from autonomy_at_scale.trajectory import TrajectorySegment

    engine, _, model, controller = _line_engine((20,), 100, monkeypatch)
    engine.register_entity(ROBOT, 10, TrajectorySegment(0, (5, 0), (0, 0), 100, 0))
    model.schedule_release(Job(0, 0, 500, 2, 0, (Leg("0", "1"),)))
    engine.run()
    assert engine.current_time == 100 and model.wip == 1 and model.costs().holding == 200
    assert controller.stats["blockage_episodes"] >= 1
