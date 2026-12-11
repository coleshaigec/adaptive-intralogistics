"""P2.4 production acceptance fixtures. All numerical settings are test inputs."""

from collections.abc import Mapping
from math import isfinite, log
from time import perf_counter

import pyarrow.parquet as pq
import pytest

from autonomy_at_scale import production
from autonomy_at_scale.des import ROBOT, DESEngine
from autonomy_at_scale.facility import Edge, build_facility
from autonomy_at_scale.facility_diagnostics import DirectedDistances, shortest_distances
from autonomy_at_scale.information import Channel, ErlangLatency, InformationTransport, MessageKind
from autonomy_at_scale.persistence import RunRecorder
from autonomy_at_scale.physical_diagnostics import DiagnosticMode
from autonomy_at_scale.production import DeadlineShock, Job, Leg, Operation, Production
from autonomy_at_scale.production_economics import (
    Economics,
    ErlangService,
    ServiceObservation,
    TransportEstimate,
    TransportStage,
    generated_deadline,
    queue_workload,
    remaining_processing,
)
from autonomy_at_scale.random_streams import make_rng
from autonomy_at_scale.stochastic import IntensityVector, iter_arrivals
from autonomy_at_scale.trajectory import TrajectorySegment

SERVICE = ErlangService(1, 1)
CURVE = Economics(log(2) / 10, 4, 0.5)
NOMINAL = TransportEstimate(5, 12, 2, 1.5, 3, 4)


class Driver(DESEngine):
    def __init__(self, horizon=20, recorder=None, facility=None):
        super().__init__(
            0, horizon, diagnostic_mode=DiagnosticMode.OFF, recorder=recorder, facility=facility
        )
        self.commands = {}
        self.next_command = 0

    def at(self, time, command, phase=50):
        key = self.next_command
        self.next_command += 1
        self.commands[key] = command
        self._schedule(time, phase, 99, key)

    def _dispatch(self, event):
        if event.kind == 99:
            self.commands.pop(event.payload)()
        else:
            super()._dispatch(event)


def distances():
    return DirectedDistances(
        ("A", "B", "dispatch"),
        (Edge("AB", "A", "B", 3, None, "fixture"), Edge("BD", "B", "dispatch", 4, None, "fixture")),
    )


def recorder(path, horizon, facility=None):
    return RunRecorder(
        path,
        run_id=path.name,
        root_seed=570,
        facility_id="fixture",
        configuration={},
        simulation_start=0,
        intended_end=horizon,
        facility=facility,
        enabled_tables=("production", "communication"),
    )


def attach(engine, **kwargs):
    return Production(
        engine,
        CURVE,
        seed=570,
        pickup=SERVICE,
        dropoff=SERVICE,
        nominal=TransportEstimate(0, 0, 1, 1, 1, 1),
        distances=distances(),
        **kwargs,
    )


def setup(horizon=20, output=None):
    engine = Driver(horizon, recorder(output, horizon) if output is not None else None)
    return engine, attach(engine)


def job(identifier=0, release: float = 0, deadline=100, holding=2, weight=2, route=None):
    return Job(identifier, release, deadline, holding, weight, route or (Operation("A", SERVICE),))


def read(path):
    return pq.read_table(path / "production.parquet").to_pylist()


def robot(engine):
    engine.register_entity(ROBOT, 0, TrajectorySegment(0, (0, 0), (0, 0), engine.horizon, 0))


def start_leg(model, identifier, robot_id=0):
    status = model.inspect(identifier)
    assert status.request is not None
    req = status.request.identifier
    model.assign(req, robot_id)
    model.start_pickup(req)
    return req


def multistage(engine, model, deadline=100):
    model.release(
        job(
            deadline=deadline,
            route=(
                Operation("A", SERVICE),
                Leg("A", "B"),
                Operation("B", SERVICE),
                Leg("B", "dispatch"),
            ),
        )
    )
    robot(engine)
    engine.at(0, lambda: model.start_operation(0))
    engine.at(1, lambda: start_leg(model, 0))
    engine.schedule_motion_change(2, ROBOT, 0, (3, 0), 3)
    engine.at(3, lambda: model.start_dropoff(0))
    engine.at(4, lambda: model.start_operation(0))
    engine.at(5, lambda: start_leg(model, 0))
    engine.schedule_motion_change(6, ROBOT, 0, (4, 0), 7)
    engine.at(7, lambda: model.start_dropoff(1))


@pytest.fixture
def unit(monkeypatch):
    monkeypatch.setattr(production, "sample_erlang", lambda *args: 1.0)


def test_t01_lifecycle(unit, tmp_path):
    path = tmp_path / "run"
    engine, model = setup(10, path)
    multistage(engine, model)
    engine.run()
    rows = read(path)
    assert {r["job"] for r in rows if r["job"] is not None} == {0}
    assert [r["request"] for r in rows if r["outcome"] == "request"] == [0, 1]
    assert [(r["step"], r["time"]) for r in rows if r["outcome"] == "processing_complete"] == [
        (0, 1),
        (2, 5),
    ]
    assert [(r["job"], r["time"]) for r in rows if r["outcome"] == "completion"] == [(0, 8)]
    assert model.wip == 0 and model.completed == 1
    print("T01", [(r["outcome"], r["time"], r["job"], r["request"]) for r in rows])


def test_t02_intermediate_stays_unfinished(unit):
    engine, model = setup(10)
    multistage(engine, model)
    while engine.current_time < 5:
        engine.step()
    assert model.wip == 1 and not model.completed
    assert model.job_cost(0)[0] == 10
    print("T02", model.wip, model.job_cost(0))


def test_t03_nonpreemptive(unit):
    engine, model = setup(8)
    robot(engine)
    model.release(job(route=(Operation("A", SERVICE), Leg("A", "B"))))
    model.start_operation(0)
    with pytest.raises(ValueError):
        model.start_operation(0)
    engine.step()
    start_leg(model, 0)
    for retry in (model.start_pickup, model.cancel_assignment):
        with pytest.raises(ValueError):
            retry(0)
    engine.step()
    model.start_dropoff(0)
    for retry in (model.start_dropoff, model.cancel_assignment):
        with pytest.raises(ValueError):
            retry(0)
    engine.run()
    assert model.completed == 1 and engine.counters.valid_events_processed == 3
    print("T03", engine.counters.valid_events_processed, model.completed)


def test_t04_holding(monkeypatch, tmp_path):
    monkeypatch.setattr(production, "sample_erlang", lambda *args: 5.0)
    path = tmp_path / "run"
    engine, model = setup(10, path)
    model.release(job())
    model.start_operation(0)
    model.schedule_release(job(1, release=2, holding=3))
    engine.run()
    costs = [r["holding"] for r in read(path) if r["outcome"] in ("completion", "unfinished")]
    assert costs == [10, 24] and model.costs().holding == 34
    print("T04", costs, model.costs())


def test_t05_initial_age():
    engine, model = setup(5)
    model.release(job(release=-10))
    assert model.inspect(0).job.released == -10
    engine.run()
    assert model.costs().holding == 10
    print("T05", -10, model.costs())


def test_t06_primitive():
    assert CURVE.cap == pytest.approx(20, rel=1e-10)
    values = [CURVE.lateness(2, t) for t in (0, 10, 20, 30)]
    assert values == pytest.approx(
        [0, 20 / log(2), 60 / log(2), 60 / log(2) + 80], rel=1e-10, abs=1e-10
    )
    assert [CURVE.realized_marginal(0, 2, t, 0) for t in (10, 20, 30)] == pytest.approx(
        [4, 8, 8], rel=1e-10
    )
    assert CURVE.lateness(2, 20 - 1e-11) == pytest.approx(CURVE.lateness(2, 20 + 1e-11), rel=1e-10)
    assert CURVE.realized_marginal(0, 2, 20 - 1e-11, 0) == pytest.approx(8, rel=1e-10)
    print("T06", values)


def test_t07_crossing():
    engine, model = setup(15)
    model.schedule_release(job(release=5, deadline=10))
    engine.at(9, lambda: assert_no_lateness(model))
    engine.run()
    assert model.costs().lateness == pytest.approx(CURVE.lateness(2, 5))
    print("T07", model.costs().lateness)


def assert_no_lateness(model):
    assert model.costs().lateness == 0


def test_t08_initial_overdue():
    engine, model = setup(5)
    model.release(job(release=-12, deadline=-10))
    engine.run()
    assert model.costs().lateness == pytest.approx(CURVE.lateness(2, 15) - CURVE.lateness(2, 10))
    print("T08", model.costs().lateness)


def test_t09_prospective():
    engine, model = setup(20)
    model.release(job(deadline=10))
    model.schedule_shock(15, DeadlineShock(0, absolute=5))
    engine.step()
    assert model.job_cost(0)[1] == pytest.approx(CURVE.lateness(2, 5))
    engine.run()
    expected = CURVE.lateness(2, 5) + CURVE.lateness(2, 15) - CURVE.lateness(2, 10)
    assert model.costs().lateness == pytest.approx(expected)
    print("T09", expected, model.costs().lateness)


def test_t10_deadline_generation(monkeypatch):
    engine, model = setup(300)
    monkeypatch.setattr(production, "sample_erlang", lambda *args: pytest.fail("deadline used RNG"))
    generated = model.synthetic_job(0, 50, 2, 2, (Operation("A", ErlangService(2, 0.02)),), 1.5)
    assert generated_deadline(50, 100, 1.5) == generated.original_deadline == 200
    model.schedule_release(generated)
    engine.step()
    assert model.inspect(0).deadline == 200
    print("T10", generated.original_deadline)


def test_t11_shock_workload_invariance(tmp_path):
    def run(path, shock):
        engine, model = setup(20, path)
        model.release(job(deadline=12, route=(Operation("A", ErlangService(3, 1)), Leg("A", "B"))))
        robot(engine)
        engine.at(2, lambda: model.start_operation(0))
        if shock:
            model.schedule_shock(1, DeadlineShock(0, allowance=0.5))
        engine.at(10, lambda: start_leg(model, 0))
        engine.at(16, lambda: model.start_dropoff(0))
        engine.run()
        return read(path)

    control, shock = run(tmp_path / "control", False), run(tmp_path / "shock", True)
    keys = ("job", "step", "outcome", "time")
    expected = [
        tuple(r[k] for k in keys) for r in control if r["outcome"].endswith(("_start", "_complete"))
    ]
    actual = [
        tuple(r[k] for k in keys) for r in shock if r["outcome"].endswith(("_start", "_complete"))
    ]
    assert expected == actual and any(
        r["deadline"] == 5 for r in shock if r["outcome"] == "deadline_revised"
    )
    print("T11", actual, [r["deadline"] for r in shock if r["outcome"] == "deadline_revised"])


def test_t12_ineligible_shock(unit, tmp_path):
    path = tmp_path / "run"
    engine, model = setup(12, path)
    model.release(job())
    model.start_operation(0)
    model.schedule_shock(5, DeadlineShock(0, absolute=0))
    engine.run()
    assert model.completed == 1 and model.skipped == 1 and model.wip == 0
    assert [(r["job"], r["time"]) for r in read(path) if r["outcome"] == "shock_skipped"] == [
        (0, 5)
    ]
    print("T12", model.completed, model.skipped)


def observed_deadline(monkeypatch):
    engine = Driver(30)
    channel = Channel("erp", "robot", "deadline", MessageKind.STATE, ErlangLatency(4, 2))
    info = InformationTransport(engine, (channel,), seed=570)
    delay = iter((0, 3))
    monkeypatch.setattr(info, "_delay", lambda _: next(delay))
    model = attach(engine, information=info, deadline_channels=(channel,))
    model.release(job(deadline=30))
    info.publish(*channel.key, {"job_id": 0, "deadline": 30})
    return engine, model, info


def deadline_at(info):
    obs = info.capture("robot").latest("erp", "deadline")
    assert obs.message is not None and isinstance(obs.message.payload, Mapping)
    value = obs.message.payload["deadline"]
    assert isinstance(value, (float, int))
    return float(value)


def test_t13_deadline_information(monkeypatch):
    engine, model, info = observed_deadline(monkeypatch)
    model.schedule_shock(10, DeadlineShock(0, absolute=5))
    values = []
    for t in (10, 12, 13):
        engine.at(t, lambda: values.append((model.inspect(0).deadline, deadline_at(info))))
    engine.run()
    assert values == [(5, 30), (5, 30), (5, 5)]
    print("T13", values)


def test_t14_residual():
    obs = ServiceObservation(ErlangService(3, 0.1), 0, 10)
    assert obs.remaining(10, confirmed_active=True) == pytest.approx(22)
    assert remaining_processing(
        obs.remaining(10), (ErlangService(2, 0.1), ErlangService(3, 0.1))
    ) == pytest.approx(72)
    assert obs.remaining(15) == pytest.approx(17)
    with pytest.raises(ValueError):
        obs.remaining(15, confirmed_active=True)
    # Distinct hidden finish times are deliberately outside the observation type.
    assert [obs.remaining(10) for hidden_finish in (25, 60) if hidden_finish > 10] == pytest.approx(
        [22, 22]
    )
    print("T14", obs.remaining(10), 72, obs.remaining(15))


def test_t15_queue():
    queue = [10.0, 20.0, 5.0, 99.0]
    assert queue_workload(7, tuple(queue[:2])) == 37
    queue[-1] = 500
    assert queue_workload(7, tuple(queue[:2])) == 37
    print("T15", 37)


def test_t16_nominal():
    assert NOMINAL.nominal(40) == 48
    print("T16", NOMINAL.nominal(40))


def test_t17_stage_estimates():
    values = (
        NOMINAL.remaining(TransportStage.ASSIGNED, distance=40, to_pickup=8),
        NOMINAL.remaining(TransportStage.LOADED, distance=20),
        NOMINAL.remaining(TransportStage.COMPLETED),
    )
    assert values == (41, 19, 0)
    assert NOMINAL.remaining(TransportStage.PICKUP, distance=40, handling_residual=2) == 36
    assert NOMINAL.remaining(TransportStage.DROPOFF, handling_residual=1.5) == 1.5
    print("T17", values)


def test_t18_network_distance():
    # Endpoints A=(0,0) and dispatch=(3,0). The directed bent path has length 7.
    from test_des_traversal import embedded

    points = {"A": (0.0, 0.0), "X": (0.0, 2.0), "Y": (3.0, 2.0), "dispatch": (3.0, 0.0)}
    graph = shortest_distances(embedded(points, (("A", "X"), ("X", "Y"), ("Y", "dispatch"))))
    engine, model = setup()
    model.distances = graph
    unit = TransportEstimate(0, 0, 1, 1, 0, 0)
    assert unit.nominal(model.distance("A", "dispatch")) == 7
    with pytest.raises(ValueError, match="unreachable"):
        model.distance("dispatch", "A")
    print("T18", graph.distance("A", "dispatch"), "reverse unreachable")


def test_t19_priority():
    assert CURVE.realized_marginal(1, 2, 20, 30) == 1
    assert CURVE.projected_priority(1, 2, 20, 30, 20) == pytest.approx((40, -10, 5))
    print("T19", CURVE.projected_priority(1, 2, 20, 30, 20))


def test_t20_observed_priority(monkeypatch):
    engine, model, info = observed_deadline(monkeypatch)
    model.schedule_shock(20, DeadlineShock(0, absolute=20))
    values = []
    for epoch in (20, 23):
        engine.at(
            epoch,
            lambda: values.append(CURVE.projected_priority(1, 2, 20, deadline_at(info), 20)[-1]),
        )
    engine.run()
    assert values == pytest.approx([5, 9])
    print("T20", values)


def test_t21_cap():
    assert CURVE.realized_marginal(1, 2, 1e9, 0) == 9
    assert isfinite(CURVE.lateness(2, 1e9))
    print("T21", CURVE.lateness(2, 1e9))


def test_t22_distance(unit):
    engine, model = setup(20)
    robot(engine)
    model.release(job(route=(Leg("A", "B"),)))
    start_leg(model, 0)
    engine.schedule_motion_change(1, ROBOT, 0, (1, 0), 4)
    engine.at(4, lambda: model.start_dropoff(0))
    engine.schedule_motion_change(5, ROBOT, 0, (1, 0), 15)
    engine.schedule_motion_change(9, ROBOT, 0, (0, 0), 20)
    engine.run()
    assert model.distance_by_robot() == {0: (4, 3)}
    assert model.costs().motion == 3.5
    print("T22", model.distance_by_robot(), model.costs().motion)


def test_t23_partition():
    def run(partitions):
        engine, model = setup(10)
        robot(engine)
        model.release(job(deadline=1))
        engine.schedule_motion_change(0, ROBOT, 0, (2, 0), 10)
        for t in partitions:
            engine.at(t, lambda: model.costs())
        engine.run()
        return model.costs()

    a, b = run(()), run((0.1, 1.0, 2.0, 5.0, 9.0))
    assert a == b
    pieces = [0.0, 0.1, 1.0, 2.0, 5.0, 9.0, 10.0]
    assert sum(
        CURVE.lateness_between(2, max(x - 1, 0), max(y - 1, 0))
        for x, y in zip(pieces, pieces[1:], strict=False)
    ) == pytest.approx(a.lateness)
    print("T23", a, b)


def test_t24_stream_independence(tmp_path):
    def run(path, communicate):
        engine = Driver(60, recorder(path, 60))
        if communicate:
            transport = InformationTransport(
                engine,
                (Channel("source", "sink", "fixture", MessageKind.STATE, ErlangLatency(4, 2)),),
                seed=571,
            )
            for tick in range(20):
                engine.at(tick, lambda: transport.publish("source", "sink", "fixture", 1))
        model = attach(engine)
        times = list(
            iter_arrivals(
                [(0.0, 20.0, 0)],
                IntensityVector([0.25]),
                make_rng(570, "production.arrivals.fixture"),
            )
        )
        for i, time in enumerate(times):
            model.schedule_release(
                model.synthetic_job(i, time, 2, 2, (Operation(str(i), SERVICE),), 2)
            )
            engine.at(time, lambda j=i: model.start_operation(j))
        engine.run()
        return times, read(path)

    a, b = run(tmp_path / "base", False), run(tmp_path / "with", True)
    assert a == b and a[0]
    print("T24", len(a[0]), a[0], len(a[1]))


def test_t25_bounded(unit):
    engine, model = setup(20001)
    robot(engine)
    start = perf_counter()
    for i in range(10000):
        time = engine.current_time
        model.release(job(i, release=time, route=(Leg("A", "B"),)))
        identifier = start_leg(model, i)
        engine.step()
        model.start_dropoff(identifier)
        engine.step()
        assert not model._jobs and not model._requests and not model._stations
        assert not model._assigned and not model._loaded
        assert engine.calendar_size == 0
    engine.run()
    assert model.completed == model._next_request == 10000
    assert model.peak_wip == model.peak_requests == 1
    print(
        "T25",
        model.completed,
        model.peak_wip,
        engine.counters.peak_calendar_size,
        perf_counter() - start,
    )


def test_t26_integrated(unit, monkeypatch, tmp_path):
    scripted = tmp_path / "scripted"
    engine, model = setup(10, scripted)
    multistage(engine, model)
    engine.run()
    assert model.costs().total == 19.5
    stochastic = tmp_path / "stochastic"
    monkeypatch.undo()
    facility = build_facility()
    engine = Driver(300, recorder(stochastic, 300, facility), facility)
    graph = shortest_distances(facility.robot)
    model = Production(
        engine,
        CURVE,
        seed=570,
        pickup=SERVICE,
        dropoff=SERVICE,
        nominal=TransportEstimate(0, 0, facility.physical.robot_speed, 1, 1, 1),
        distances=graph,
    )
    a, b, dispatch = ("r/A/dock1", "r/B/dock1", "r/dispatch/dock1")
    workload = (Operation(a, SERVICE), Leg(a, b), Operation(b, SERVICE), Leg(b, dispatch))
    model.release(job(deadline=30, route=workload))
    engine.register_entity(
        ROBOT,
        0,
        TrajectorySegment(0, facility.robot.vertices[a].position, (0, 0), engine.horizon, 0),
    )
    model.start_operation(0)
    routed = set()
    start = perf_counter()
    while model.wip:
        assert engine.step() is not None
        if not model.wip:
            break
        s = model.inspect(0)
        if s.stage == "unassigned":
            start_leg(model, 0)
        elif s.stage == "loaded":
            assert s.request is not None
            request = s.request
            if request.identifier not in routed:
                route = graph.route(request.leg.origin, request.leg.destination)
                assert route is not None
                engine.schedule_route(
                    engine.current_time, ROBOT, 0, tuple(edge.identifier for edge in route.edges)
                )
                routed.add(request.identifier)
            elif (
                engine.position_of(ROBOT, 0)
                == facility.robot.vertices[request.leg.destination].position
            ):
                model.start_dropoff(request.identifier)
        elif s.stage == "ready":
            model.start_operation(0)
    engine.run()
    rows = read(stochastic)
    travelled = graph.distance(a, b) + graph.distance(b, dispatch)
    assert model.released == model.completed == 1
    assert model.distance_by_robot()[0] == pytest.approx((0, travelled), abs=1e-9)
    assert len([row for row in rows if row["outcome"] == "completion"]) == 1
    assert isfinite(model.costs().total) and isfinite(model.baseline(workload))
    assert model.costs().holding == pytest.approx(
        2 * next(r["time"] for r in rows if r["outcome"] == "completion")
    )
    print(
        "T26",
        model.costs(),
        [(r["outcome"], r["time"]) for r in rows],
        model.distance_by_robot(),
        engine.counters,
        perf_counter() - start,
    )
