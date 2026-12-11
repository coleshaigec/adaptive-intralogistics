"""P3.2 directed catalogue, economics and forecast acceptance fixtures."""

from dataclasses import replace
from math import inf, log
from time import perf_counter

import pytest

from autonomy_at_scale.facility import Edge, build_facility
from autonomy_at_scale.facility_diagnostics import DirectedDistances
from autonomy_at_scale.planning import (
    Completion,
    Constraint,
    CrossingDelays,
    JointPlan,
    Motion,
    Obligation,
    Observations,
    Origin,
    Request,
    Robot,
    Status,
    Task,
    allocate,
    compare_orders,
    evaluate,
    following,
)
from autonomy_at_scale.production_economics import Economics
from autonomy_at_scale.route_catalogue import (
    VARIANTS,
    RouteCatalogue,
    build,
    build_facility_catalogue,
)
from test_des_traversal import embedded

CURVE = Economics(log(2) / 10, 4, 1)


def graph(records):
    vertices = sorted({i for a, b, _, _ in records for i in (a, b)})
    skeleton = embedded({v: (float(i), 0.0) for i, v in enumerate(vertices)}, ())
    return replace(
        skeleton,
        edges=tuple(Edge(name, a, b, length, None, "ordinary") for a, b, length, name in records),
    )


@pytest.fixture(scope="module")
def actual(tmp_path_factory):
    facility = build_facility()
    path = tmp_path_factory.mktemp("catalogue") / "facility.npz"
    start = perf_counter()
    built = build_facility_catalogue(facility)
    built.save(path)
    middle = perf_counter()
    loaded = RouteCatalogue.load(path, facility)
    print("T05/T06", built.statistics, path.stat().st_size, middle - start, perf_counter() - middle)
    return facility, path, loaded


def test_p3_2_t01_directed_paths():
    c = build(
        graph((("A", "B", 2, "ab"), ("B", "C", 3, "bc"), ("A", "C", 8, "ac"), ("C", "D", 4, "cd"))),
        "fixture",
    )
    assert [c.distance(a, b) for a, b in (("A", "C"), ("A", "D"), ("A", "A"), ("C", "A"))] == [
        5,
        9,
        0,
        inf,
    ]
    route = c.route("A", "D")
    assert route is not None and route.nodes == ("A", "B", "C", "D")


def test_p3_2_t02_t03_variants():
    c = build(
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
        "fixture",
        narrow=frozenset({"n"}),
        crossings=frozenset({"p"}),
    )
    assert [c.distance("A", "D", variant) for variant in VARIANTS] == [10, 14, 10]
    full, alternate = c.candidates("A", "D")
    assert full.variants == ("full", "without_crossings")
    assert alternate.variants == ("without_narrow",)
    assert c.distance("B", "D", "without_crossings") == 34
    assert c.route("A", "B", "without_crossings") is not None
    blocked = build(graph((("X", "Y", 5, "xy"),)), "fixture", crossings=frozenset({"xy"}))
    assert blocked.distance("X", "Y", "without_crossings") == inf
    assert blocked.route("X", "Y", "without_crossings") is None
    assert blocked.distance("X", "Y") == 5


def test_p3_2_t04_ties(tmp_path):
    g = graph((("A", "B", 2, "ab"), ("B", "D", 2, "bd"), ("A", "C", 2, "ac"), ("C", "D", 2, "cd")))
    first, second = build(g, "fixture"), build(replace(g, edges=g.edges[::-1]), "fixture")
    assert first.route("A", "D") == second.route("A", "D")
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    first.save(a)
    second.save(b)
    assert a.read_bytes() == b.read_bytes()


def test_p3_2_t05_stale_catalogue(actual):
    facility, path, catalogue = actual
    changed = replace(facility, physical=replace(facility.physical, robot_speed=1.4))
    with pytest.raises(ValueError, match="stale"):
        RouteCatalogue.load(path, changed)
    assert RouteCatalogue.load(path, facility).statistics == catalogue.statistics


def test_p3_2_t06_verify_actual_routes(actual):
    facility, _, catalogue = actual
    for variant, excluded in zip(
        VARIANTS,
        (frozenset(), frozenset(facility.passage.edges), facility.exposed_edges),
        strict=True,
    ):
        reference = DirectedDistances(facility.robot.vertices, facility.robot.edges, excluded)
        for source in catalogue.vertices:
            for target in catalogue.vertices:
                route = catalogue.route(source, target, variant)
                expected = reference.distance(source, target)
                if route is None:
                    assert expected == inf
                    continue
                assert route.nodes[0] == source and route.nodes[-1] == target
                edges = [catalogue.edge_by_name[e] for e in route.edges]
                assert all(
                    (edge.source, edge.destination) == end
                    for edge, end in zip(
                        edges, zip(route.nodes, route.nodes[1:], strict=False), strict=True
                    )
                )
                assert not excluded.intersection(route.edges)
                assert route.distance == pytest.approx(expected, abs=1e-9)
                assert route.distance == pytest.approx(sum(e.length for e in edges), abs=1e-9)
                assert all(
                    e.entry in route.nodes and e.clearance in route.nodes for e in route.encounters
                )


def test_p3_2_t07_t08_interior_prefix():
    c = build(graph((("A", "B", 100, "ab"), ("B", "C", 45, "bc"), ("C", "D", 8, "cd"))), "fixture")
    assert Origin.interior(c, "ab", 30).distance(c, "C") == 115
    valid, invalid = c.route("C", "D"), c.route("B", "D")
    assert valid is not None and invalid is not None
    motion = Motion(0, Origin("C", 115, 115), valid, 1, 0)
    plan = JointPlan((motion,))
    with pytest.raises(ValueError, match="prefix"):
        plan.substitute(0, invalid)
    assert plan.substitute(0, valid) == plan


def obligation(j=1, h=1, deadline=1000, w=0, observed=0):
    return Obligation(j, deadline, h, w, observed)


def request(i, holding, pickup="P", dropoff="Q"):
    return Request(i, obligation(i, holding), pickup, dropoff, 0, 0, True)


@pytest.fixture
def assignment_catalogue():
    return build(graph((("A", "P", 8, "ap"), ("B", "P", 5, "bp"), ("P", "Q", 2, "pq"))), "fixture")


def test_p3_2_t10_t11_t12_t13_t47_allocation(assignment_catalogue):
    catalogue = assignment_catalogue
    available = (Robot(0, Origin("A"), True), Robot(1, Origin("B"), True))
    requests = (request(2, 3), request(1, 10))
    view = Observations(0, available, requests)
    proposals = allocate(view, catalogue, CURVE, lambda *_: True)
    assert [(p.request, p.robot) for p in proposals] == [(1, 1), (2, 0)]
    tied = Observations(
        0, (Robot(2, Origin("B"), True), available[1]), (request(2, 3), request(1, 3))
    )
    assert [(p.request, p.robot) for p in allocate(tied, catalogue, CURVE, lambda *_: True)] == [
        (1, 1),
        (2, 2),
    ]
    local = Observations(
        0,
        (
            available[0],
            replace(available[1], idle=False, assigned=9),
            Robot(3, Origin("B"), False, 8),
        ),
        (requests[1],),
    )
    assert [p.robot for p in allocate(local, catalogue, CURVE, lambda *_: True)] == [0]

    def stale(*_):
        raise ValueError("already assigned")

    assert not allocate(local, catalogue, CURVE, stale)[0].accepted
    assert not allocate(replace(local, requests=()), catalogue, CURVE, lambda *_: True)


def test_p3_2_t14_t15_t16_t17_t18_t19_switch(assignment_catalogue):
    from autonomy_at_scale.planning import reconsider

    jobs = (obligation(1, 1), obligation(2, 5))
    result = compare_orders(CURVE, 0, jobs, (10, 30), (30, 10), (0, 0), 20)
    assert (result.retain, result.alternative, result.benefit, result.recommend) == (
        160,
        80,
        80,
        True,
    )
    extra = compare_orders(CURVE, 0, jobs, (10, 30), (30, 10), (0, 100), 20)
    assert extra.benefit == -20 and not extra.recommend
    for threshold, expected in ((20, False), (19, True)):
        boundary = compare_orders(CURVE, 0, jobs, (10, 30), (30, 10), (0, 60), threshold)
        assert boundary.benefit == 20 and boundary.recommend is expected
    # Executed distance is deliberately absent from this detached interface.
    assert result == compare_orders(CURVE, 0, jobs, (10, 30), (30, 10), (0, 0), 20)
    same = compare_orders(CURVE, 0, (jobs[0], jobs[0]), (10, 30), (30, 10), (0, 0), 20)
    assert same.status == "same_parent"
    a, b = request(1, 1), request(2, 5)
    assert (
        reconsider(
            assignment_catalogue,
            CURVE,
            0,
            Robot(0, Origin("A"), False, 1, False),
            a,
            b,
            1,
            0,
            0,
            0,
        ).status
        == "ineligible"
    )


@pytest.mark.parametrize(
    ("tasks", "constraints", "expected"),
    (
        ((Task("A", 10), Task("B", 10)), (), (("A", 0, 10), ("B", 0, 10))),
        ((Task("A", 5), Task("B", 8)), (Constraint("A", "B", 5),), (("A", 0, 5), ("B", 5, 13))),
        ((Task("A", 5), Task("B", 8)), (Constraint("B", "A", 8),), (("A", 8, 13), ("B", 0, 8))),
        ((Task("A", 3, 7),), (), (("A", 7, 10),)),
        (
            (Task("A", 12, fixed=0), Task("B", 4, 5)),
            (Constraint("A", "B", 12),),
            (("A", 0, 12), ("B", 12, 16)),
        ),
    ),
    ids=["T21", "T22-forward", "T22-reverse", "T23", "T24"],
)
def test_p3_2_schedules(tasks, constraints, expected):
    result = evaluate(0, CURVE, tasks, constraints, ())
    assert result.schedule == expected


def test_p3_2_t25_t26_following():
    assert [
        following(follower, leader, 1, 1, 1.5, 10)[0] for follower, leader in ((10, 20), (20, 30))
    ] == [20, 30]
    assert following(5, 10, 1, 0, 1.5, 10) == (8.5, 3.5)


def test_p3_2_t27_t28_t42_t43_resource_effects():
    tasks = (Task("A", 5), Task("B", 20), Task("C", 3))
    cycle = (Constraint("A", "B", 2), Constraint("B", "C", 3), Constraint("C", "A", 1))
    assert evaluate(0, CURVE, tasks, cycle, ()).status is Status.INFEASIBLE
    job = Completion(obligation(), (("B", 0),))
    independent = evaluate(0, CURVE, tasks, (), (job,))
    delayed = evaluate(0, CURVE, tasks, (Constraint("A", "B", 5),), (job,))
    assert independent.completions == ((1, 20),) and delayed.completions == ((1, 25),)
    assert delayed.objective == 25
    invalid = evaluate(0, CURVE, tasks, (Constraint("X", "B", 0),), (job,))
    assert invalid.status is Status.INVALID and invalid.objective is None
    assert delayed == evaluate(0, CURVE, tasks, (Constraint("A", "B", 5),), (job,))


def test_p3_2_t29_t30_t31_t32_t33_crossing_statistics():
    keys = (("X", "ordinary"), ("X", "break"), ("Y", "ordinary"))
    samples = CrossingDelays(keys, 3)
    assert samples.estimate("Y", "ordinary") == 3
    for t in (0, 0, 6, 10):
        samples.observe("Y", "ordinary", t)
    assert samples.statistics("Y", "ordinary") == (4, 16)
    assert samples.estimate("Y", "ordinary") == 4
    for phase, values in (("ordinary", (0, 2)), ("break", (10, 14))):
        for value in values:
            samples.observe("X", phase, value)
    assert samples.estimate("X", "ordinary") == 1
    assert samples.estimate("X", "break") == 12
    for _ in range(100_000):
        samples.observe("Y", "ordinary", 4)
    assert len(samples._statistics) == 3 and samples.statistics("Y", "ordinary") == (100004, 400016)


@pytest.mark.parametrize(
    ("job", "start", "end", "expected"),
    (
        (obligation(h=2, deadline=10), 5, 9, 8),
        (obligation(deadline=10, w=2), 0, 20, 20 + 20 / log(2)),
        (obligation(deadline=0, w=2), 10, 20, 10 + 40 / log(2)),
        (obligation(h=0, deadline=0, w=2), 0, 20, 60 / log(2)),
        (obligation(h=0, deadline=0, w=2), 0, 30, 60 / log(2) + 80),
    ),
    ids=["T34", "T35", "T36", "T37-cap", "T37-tail"],
)
def test_p3_2_economic_cost(job, start, end, expected):
    assert job.cost(CURVE, start, end) == pytest.approx(expected, rel=1e-12)


def test_p3_2_t38_t39_t40_t41_terminal_fleet_economics():
    a = Completion(obligation(1), (("move", 80),))
    result = evaluate(0, CURVE, (Task("move", 100),), (), (a,))
    assert result.completions == ((1, 180),) and result.objective == 180
    timeline = (Task("move", 40), Task("handling", 20))
    processing = Completion(obligation(1), (("handling", 30),))
    combined = evaluate(0, CURVE, timeline, (Constraint("move", "handling", 40),), (processing,))
    assert combined.completions == ((1, 90),)
    economics = replace(CURVE, eta=0.5)
    tasks = (Task("a", 100, distance=10), Task("b", 200, distance=20), Task("c", 5, distance=10))
    parent = Completion(obligation(1), (("a", 0),))
    jobs = (parent, Completion(obligation(2), (("b", 0),)))
    assert evaluate(0, economics, tasks, (), jobs).objective == 320
    assert evaluate(0, economics, tasks, (), (*jobs, parent)).objective == 320
    urgent = Completion(obligation(1, 0, 0, 2), (("a", 0),))
    competing = Completion(obligation(2, 3), (("b", 0),))
    first = evaluate(0, CURVE, (Task("a", 20), Task("b", 20)), (), (urgent, competing))
    second = evaluate(0, CURVE, (Task("a", 30), Task("b", 0)), (), (urgent, competing))
    assert first.objective == pytest.approx(60 / log(2) + 60)
    assert second.objective == pytest.approx(60 / log(2) + 80)
    assert first.objective is not None and second.objective is not None
    assert first.objective < second.objective  # A coefficient of two would prefer second.


def test_p3_2_t09_zero_online_search(actual, monkeypatch):
    from autonomy_at_scale import route_catalogue

    _, _, catalogue = actual

    def forbidden(*args):
        pytest.fail(f"online search attempted: {len(args)} arguments")

    monkeypatch.setattr(route_catalogue, "floyd_warshall", forbidden)
    start = perf_counter()
    for _ in range(10_000):
        assert catalogue.distance("r/receiving/dock1", "r/D/dock1") > 73
        assert len(catalogue.candidates("r/receiving/dock1", "r/D/dock1")) == 3
    print("T09", 20_000, perf_counter() - start)


def test_p3_2_t20_forecast_isolation(assignment_catalogue):
    from autonomy_at_scale.des import ROBOT
    from autonomy_at_scale.planning import evaluate_joint
    from test_production import Driver, attach, robot

    engine = Driver()
    model = attach(engine)
    robot(engine)
    route = assignment_catalogue.route("A", "Q")
    assert route is not None
    before = engine.counters, engine.position_of(ROBOT, 0), model.costs(), model.wip
    plan = JointPlan((Motion(0, Origin("A"), route, 1, 0),))
    results = tuple(evaluate_joint(0, CURVE, plan, (), horizon=h, delays={}) for h in (10, 120))
    assert all(result.status is Status.OK for result in results)
    assert before == (engine.counters, engine.position_of(ROBOT, 0), model.costs(), model.wip)


def test_p3_2_t44_actual_narrow_order(actual):
    from autonomy_at_scale.planning import ResourceRules, evaluate_joint

    facility, _, catalogue = actual
    rules = ResourceRules.for_facility(facility, facility.physical.robot_separation)
    first, second = sorted(catalogue.narrow)
    edge_a, edge_b = catalogue.edge_by_name[first], catalogue.edge_by_name[second]
    route_a = catalogue.route(edge_a.source, edge_a.destination)
    route_b = catalogue.route(edge_b.source, edge_b.destination)
    assert route_a is not None and route_b is not None
    plan = JointPlan(
        (
            Motion(0, Origin(edge_a.source), route_a, 1, 0),
            Motion(1, Origin(edge_b.source), route_b, 1, 0),
        )
    )
    completions = (
        Completion(obligation(0), (("0:terminal", 0),)),
        Completion(obligation(1, 2), (("1:terminal", 0),)),
    )
    assert (
        evaluate_joint(0, CURVE, plan, completions, horizon=120, delays={}, rules=rules).status
        is Status.BLOCKED
    )
    for lead in (0, 1):
        pair = (f"{lead}:{(first, second)[lead]}", f"{1 - lead}:{(second, first)[lead]}")
        result = evaluate_joint(
            0, CURVE, plan, completions, horizon=120, delays={}, order=(pair,), rules=rules
        )
        assert result.status is Status.OK
        assert dict(result.completions) == {lead: 17.5, 1 - lead: 35}
        print("T44 order", lead, result.completions, result.objective)


def test_p3_2_t13_authoritative_rejection_and_fifo(assignment_catalogue):
    from autonomy_at_scale.des import ROBOT
    from autonomy_at_scale.production import Leg, Operation
    from autonomy_at_scale.trajectory import TrajectorySegment
    from test_production import SERVICE, Driver, attach, job

    engine = Driver()
    model = attach(engine)
    for identifier in (0, 1):
        engine.register_entity(
            ROBOT, identifier, TrajectorySegment(0, (identifier, 0), (0, 0), 20, 0)
        )
    model.release(job(route=(Leg("A", "B"),)))
    outstanding = model.inspect(0).request
    assert outstanding is not None
    model.assign(outstanding.identifier, 1)
    stale = Observations(0, (Robot(0, Origin("A"), True),), (request(outstanding.identifier, 1),))
    assert not allocate(stale, assignment_catalogue, CURVE, model.assign)[0].accepted
    assert model.inspect(0).assigned_robot == 1
    model.release(job(1, route=(Operation("A", SERVICE),)))
    model.release(job(2, route=(Operation("A", SERVICE),)))
    assert model.start_next_operation("A") == 1
    assert model.start_next_operation("A") is None


def test_capacity_uses_and_half_open_clearance(assignment_catalogue):
    from autonomy_at_scale.planning import CapacityUse, evaluate_joint

    route = assignment_catalogue.route("P", "Q")
    assert route is not None
    plan = JointPlan(tuple(Motion(i, Origin("P"), route, 1, 0) for i in range(2)))
    uses = tuple(CapacityUse("dock", f"{i}:pq", f"{i}:terminal", 1) for i in range(2))
    result = evaluate_joint(0, CURVE, plan, (), horizon=120, delays={}, capacity_uses=uses)
    assert result.status is Status.BLOCKED and result.objective is None
    ordered = evaluate_joint(
        0,
        CURVE,
        plan,
        (),
        horizon=120,
        delays={},
        order=(("0:pq", "1:pq"),),
        capacity_uses=uses,
    )
    assert ordered.status is Status.OK
