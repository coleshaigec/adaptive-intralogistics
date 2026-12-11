from dataclasses import replace
from math import dist
from statistics import mean, variance
from typing import cast

import pytest
from numpy.random import Generator

from autonomy_at_scale.des import PEDESTRIAN, ROBOT, EventKind, Precedence
from autonomy_at_scale.facility import build_facility
from autonomy_at_scale.facility_diagnostics import Route
from autonomy_at_scale.pedestrian_execution import (
    Behavior,
    BehavioralEvent,
    Mode,
    PedestrianEngine,
    TripRandomness,
    WalkingParameters,
)
from autonomy_at_scale.pedestrian_trips import Trip
from autonomy_at_scale.physical_diagnostics import DiagnosticMode
from autonomy_at_scale.trajectory import TrajectorySegment, position_at
from test_des_traversal import embedded


class Trace(PedestrianEngine):
    def __init__(self, horizon, facility, **kwargs):
        kwargs.setdefault("diagnostic_mode", DiagnosticMode.OFF)
        super().__init__(horizon, facility, root_seed=570, **kwargs)
        self.retired = []
        self.transitions = []
        self.arrivals = []
        self.clock = []
        self.speed_draws = []
        self.rngs = []

    def _advance_to(self, time):
        self.clock.append(time)
        super()._advance_to(time)

    def _retire_trajectory(self, identity, segment, actual_end):
        super()._retire_trajectory(identity, segment, actual_end)
        self.retired.append((identity, segment, actual_end))

    def _behavior(self, payload):
        self.transitions.append((self.current_time, payload.kind))
        super()._behavior(payload)

    def _trip_completed(self, identifier, trip):
        super()._trip_completed(identifier, trip)
        self.arrivals.append((identifier, trip, self.current_time))

    def _speed(self, rng):
        speed = super()._speed(rng)
        self.speed_draws.append((self.current_time, speed))
        return speed

    def _trip_rng(self, trip):
        self.rngs.append(trip)
        return super()._trip_rng(trip)


class Draws:
    def __init__(self, values):
        self.values = iter(values)
        self.count = 0

    def draw(self, *args):
        self.count += 1
        return next(self.values)

    triangular = exponential = random = integers = draw


def controlled(monkeypatch, engine, speeds, walking, pause=()):
    draws = Draws(speeds), Draws(walking), Draws(pause)
    monkeypatch.setattr(
        engine, "_trip_rng", lambda trip: TripRandomness(*(cast(Generator, draw) for draw in draws))
    )
    return draws


def fixture_route(points, horizon=30, trace=Trace):
    vertices = dict(points)
    graph = embedded(vertices, tuple(zip(vertices, tuple(vertices)[1:], strict=False)))
    facility = replace(build_facility(), pedestrian=graph)
    route = Route(points[0][0], points[-1][0], sum(e.length for e in graph.edges), graph.edges)
    return trace(horizon, facility), route


def probe(engine, time):
    engine.register_entity(ROBOT, 0, TrajectorySegment(0, (0, 20), (0, 0), engine.horizon, 0))
    engine.schedule_motion_change(time, ROBOT, 0, (0, 0), engine.horizon)


def start(engine, route):
    engine._begin_trip(Trip(0, route.source, route.destination, 0), route)


def track(engine):
    return [
        (segment.t0, end, segment.x0, segment.velocity)
        for (kind, _), segment, end in engine.retired
        if kind == PEDESTRIAN
    ]


def test_p2_3b_t02_speed_distribution():
    params = WalkingParameters()
    rng = TripRandomness.from_trip(570, (), 0).speed
    data = [params.speed(rng) for _ in range(100_000)]
    n, var, mu4 = len(data), 0.7**2 / 6, 0.7**4 / 15
    tolerance = 6 * (var / n) ** 0.5, 6 * ((mu4 - (n - 3) / (n - 1) * var**2) / n) ** 0.5
    assert min(data) >= 0.6 and max(data) <= 2
    assert mean(data) == pytest.approx(1.3, abs=tolerance[0], rel=0)
    assert variance(data) == pytest.approx(var, abs=tolerance[1], rel=0)
    print("T02", mean(data), variance(data), min(data), max(data), tolerance)


def test_p2_3b_t03_behavior_distribution():
    params = WalkingParameters()
    rng = TripRandomness.from_trip(570, (), 0)
    data = [params.walking_event(rng.walking) for _ in range(100_000)]
    assert all(value is not None for value in data)
    pairs = [value for value in data if value is not None]
    assert len(pairs) == 100000
    pause_probability = sum(kind is Behavior.PAUSE for _, kind in pairs) / len(pairs)
    duration = mean(t for t, _ in pairs)
    resumed = [params.pause_duration(rng.pause) for _ in pairs]
    assert all(t is not None for t in resumed)
    resume = mean(t for t in resumed if t is not None)
    eps = tuple(6 * val / len(pairs) ** 0.5 for val in (1 / 0.075, (8 / 81) ** 0.5, 4))
    assert duration == pytest.approx(1 / 0.075, abs=eps[0], rel=0)
    assert pause_probability == pytest.approx(1 / 9, abs=eps[1], rel=0)
    assert 1 - pause_probability == pytest.approx(8 / 9, abs=eps[1], rel=0)
    assert resume == pytest.approx(4, abs=eps[2], rel=0)
    print("T03", duration, pause_probability, 1 - pause_probability, resume, eps)


def test_p2_3b_t04_uninterrupted(monkeypatch):
    engine, route = fixture_route([("U", (0, 0)), ("V", (13, 0))])
    controlled(monkeypatch, engine, [1.3], [20, 0])
    probe(engine, 4)
    start(engine, route)
    engine.step()
    assert engine.position_of(PEDESTRIAN, 0) == (5.2, 0)
    engine.step()
    assert engine.current_time == 10 and not engine.active_pedestrian_count
    _, segment, end = next(row for row in engine.retired if row[0][0] == PEDESTRIAN)
    assert position_at(segment, end) == (13, 0) and len(track(engine)) == 1
    print("T04", track(engine), engine.arrivals)


def test_p2_3b_t05_refresh(monkeypatch):
    engine, route = fixture_route([("U", (0, 0)), ("V", (10, 0))])
    controlled(monkeypatch, engine, [1, 2], [4, 0, 18, 0])
    probe(engine, 12)
    start(engine, route)
    engine.step()
    assert engine.position_of(PEDESTRIAN, 0) == (4, 0)
    assert engine._trajectory((PEDESTRIAN, 0)).t_end == 7
    engine.run()
    assert track(engine) == [(0, 4, (0, 0), (1, 0)), (4, 7, (4, 0), (2, 0))]
    assert 10 not in engine.clock and engine.arrivals[-1][-1] == 7
    print("T05", track(engine), engine.clock, engine.counters.stale_events_discarded)


def test_p2_3b_t06_pause_resume(monkeypatch):
    engine, route = fixture_route([("U", (0, 0)), ("V", (10, 0))])
    controlled(monkeypatch, engine, [1, 2], [3, 0.99, 18, 0], [4])
    probe(engine, 5)
    start(engine, route)
    engine.step()
    assert engine.position_of(PEDESTRIAN, 0) == (3, 0)
    engine.step()
    assert engine.position_of(PEDESTRIAN, 0) == (3, 0)
    engine.run()
    assert track(engine) == [
        (0, 3, (0, 0), (1, 0)),
        (3, 7, (3, 0), (0, 0)),
        (7, 10.5, (3, 0), (2, 0)),
    ]
    print("T06", track(engine))


def test_p2_3b_t07_waypoint_preserves_deadline(monkeypatch):
    engine, route = fixture_route([("U", (0, 0)), ("V", (3, 0)), ("W", (3, 4))])
    speed, walking, _ = controlled(monkeypatch, engine, [1, 2], [5, 0, 18, 0])
    start(engine, route)
    engine.step()
    state = engine._pedestrians[0]
    assert engine.current_time == 3 and state.speed == 1 and state.pending == (5, Behavior.REFRESH)
    assert (speed.count, walking.count) == (1, 2)
    engine.step()
    assert engine.position_of(PEDESTRIAN, 0) == (3, 2)
    engine.run()
    assert engine.arrivals[-1][-1] == 6
    print("T07", track(engine), engine.transitions, (speed.count, walking.count))


def test_p2_3b_t08_subdivision_invariance():
    a, one = fixture_route([("U", (0, 0)), ("V", (20, 0))])
    b, many = fixture_route([(str(x), (x, 0)) for x in (0, 5, 10, 15, 20)])
    for engine, route in ((a, one), (b, many)):
        start(engine, route)
        engine.run()
    assert a.transitions == b.transitions and a.speed_draws == b.speed_draws
    end = a.arrivals[0][-1]
    assert end == pytest.approx(b.arrivals[0][-1], abs=1e-9, rel=0)
    for time in (0, 2, 4, 8, 12):
        positions = [
            position_at(next(s for _, s, e in engine.retired if s.t0 <= time <= e), time)
            for engine in (a, b)
        ]
        assert dist(*positions) <= 1e-9
    print("T08", a.transitions, a.speed_draws, end, b.arrivals[0][-1])


@pytest.mark.parametrize("intermediate", [True, False])
def test_p2_3b_t09_exact_waypoint_tie(monkeypatch, intermediate):
    points = [("U", (0, 0)), ("V", (3, 0))]
    if intermediate:
        points.append(("W", (3, 4)))
    engine, route = fixture_route(points)
    speed, walking, _ = controlled(monkeypatch, engine, [1, 2], [3, 0, 18, 0])
    start(engine, route)
    first = engine.step()
    assert first is not None and first.time == 3 and first.kind == EventKind.TRAJECTORY_COMPLETION
    if intermediate:
        second = engine.step()
        assert (
            second is not None and second.time == 3 and second.kind == EventKind.PEDESTRIAN_BEHAVIOR
        )
        assert engine.position_of(PEDESTRIAN, 0) == (3, 0)
        assert engine._trajectory((PEDESTRIAN, 0)).velocity == (0, 2)
    engine.run()
    assert engine.transitions == ([(3, Behavior.REFRESH)] if intermediate else [])
    assert (speed.count, walking.count) == ((2, 4) if intermediate else (1, 2))
    assert engine.arrivals[-1][-1] == (5 if intermediate else 3)
    print(
        "T09",
        intermediate,
        track(engine),
        engine.transitions,
        engine.counters.stale_events_discarded,
    )


def test_p2_3b_t10_obsolete_token_and_identity(monkeypatch):
    engine, route = fixture_route([("U", (0, 0)), ("V", (3, 0)), ("W", (3, 4))])
    speed, walking, _ = controlled(monkeypatch, engine, [1, 2], [5, 0, 16, 0])
    probe(engine, 24)
    start(engine, route)
    state = engine._pedestrians[0]
    for time, token in ((2, 0), (8, 1)):
        engine._schedule(
            time,
            Precedence.EXOGENOUS_PHYSICAL,
            EventKind.PEDESTRIAN_BEHAVIOR,
            BehavioralEvent(0, token, Behavior.REFRESH),
        )
    engine.run()
    assert engine.clock == [3, 5, 6, 24, 30]
    assert engine.transitions == [(5, Behavior.REFRESH)]
    assert (speed.count, walking.count) == (2, 4)
    assert state.mode is Mode.WALKING
    assert engine.counters.stale_events_discarded == 4
    print("T10", engine.clock, engine.transitions, engine.counters.stale_events_discarded)


def candidate_fixture(
    monkeypatch, *, horizon=20, headcount=3, candidates=(0,), arrivals=("A", "B")
):
    from autonomy_at_scale.pedestrian_trips import Candidate, PedestrianTrips, Regime, Workforce

    original = build_facility()
    points = {
        destination.pedestrian_vertex: (float(i * 10), 0.0)
        for i, destination in enumerate(original.destinations)
    }
    lookup = {d.identifier: d.pedestrian_vertex for d in original.destinations}
    points[lookup[arrivals[0]]] = (0, 0)
    points[lookup[arrivals[1]]] = (5, 0)
    for i, location in enumerate((v for v in points if v not in {lookup[a] for a in arrivals}), 1):
        points[location] = (10 + i * 10, 0)
    graph = embedded(points, tuple((a, b) for a in points for b in points if a != b))
    facility = replace(original, pedestrian=graph)
    engine = Trace(horizon, facility, walking=WalkingParameters(minimum=1, mode=1, maximum=1))
    model = PedestrianTrips(facility, timetable=((0, horizon + 1, Regime.ORDINARY),))
    workforce = Workforce(headcount, {arrivals[0]: headcount})
    monkeypatch.setattr(
        model, "iter_candidates", lambda *args: iter(Candidate(t, 0) for t in candidates)
    )
    return engine, model, workforce


def fix_marks(engine, acceptance, destination):
    assert engine._streams is not None
    draws = Draws(acceptance)
    marks = Draws(destination)
    engine._streams = replace(
        engine._streams, acceptance=cast(Generator, draws), destination=cast(Generator, marks)
    )


def test_p2_3b_t11_actual_arrival_accounting(monkeypatch):
    engine, model, state = candidate_fixture(monkeypatch)
    controlled(monkeypatch, engine, [1], [100, 0])
    engine.attach_workforce(model, state)
    fix_marks(engine, [0], [1])  # B is second in A's ordinary support.
    engine.step()
    assert (state.counts["A"], state.counts["B"], len(state.active), len(engine._pedestrians)) == (
        2,
        0,
        1,
        1,
    )
    engine.step()
    assert engine.current_time == 5
    assert (state.counts["A"], state.counts["B"], len(state.active), len(engine._pedestrians)) == (
        2,
        1,
        0,
        0,
    )
    assert sum(state.counts.values()) == 3
    print("T11", engine.arrivals, dict(state.counts))


def test_p2_3b_t12_same_time_completion_credits_first(monkeypatch):
    engine, model, state = candidate_fixture(monkeypatch, headcount=1, candidates=(0, 5))
    controlled(monkeypatch, engine, [1, 1], [100, 0, 100, 0])
    engine.attach_workforce(model, state)
    fix_marks(engine, [0, 0], [1, 1])
    engine.step()
    arrival = engine.step()
    assert (
        arrival is not None
        and arrival.time == 5
        and arrival.kind == EventKind.TRAJECTORY_COMPLETION
    )
    assert state.counts["B"] == 1 and not state.active
    candidate = engine.step()
    assert (
        candidate is not None
        and candidate.time == 5
        and candidate.kind == EventKind.PEDESTRIAN_CANDIDATE
    )
    (trip,) = state.active.values()
    assert trip.origin == "B" and trip.destination == "A"
    assert sum(state.counts.values()) + len(state.active) == 1
    print("T12", arrival.time, candidate.time, trip)


def test_p2_3b_t13_rejected_candidate(monkeypatch):
    engine, model, state = candidate_fixture(monkeypatch, candidates=(0, 2))
    engine.attach_workforce(model, state)
    fix_marks(engine, [0.999], [])
    engine.step()
    assert engine.candidates_rejected == 1 and engine.entity_count == 0
    assert state.counts["A"] == 3 and not state.active and state._next == 0
    assert not engine.rngs and engine.counters.trajectory_installations == 0
    assert engine.calendar_size == 1 and engine.peek_event().time == 2
    print("T13", engine.candidates_rejected, state._next, engine.peek_event().time)


@pytest.mark.parametrize("case", ["walking", "paused", "exact"])
def test_p2_3b_t14_horizon(monkeypatch, case):
    horizon = 5 if case == "exact" else 4
    engine, model, state = candidate_fixture(monkeypatch, horizon=horizon, headcount=1)
    controlled(monkeypatch, engine, [1], [2, 0.999] if case == "paused" else [100, 0], [8])
    engine.attach_workforce(model, state)
    fix_marks(engine, [0], [1])
    engine.run()
    assert engine.current_time == horizon and track(engine)[-1][1] == horizon
    assert len(state.active) == (case != "exact")
    assert state.counts["B"] == (case == "exact")
    assert sum(state.counts.values()) + len(state.active) == 1
    assert engine.transitions == ([(2, Behavior.PAUSE)] if case == "paused" else [])
    if case == "paused":
        assert engine._pedestrians[0].mode is Mode.PAUSED
    print("T14", case, track(engine), dict(state.counts), len(state.active))


def add_scripted_robots(engine, facility, *, mixed=False):
    edge = next(
        edge
        for edge in facility.robot.edges
        if edge.identifier in facility.exposed_edges and "dispatch_walk" in edge.identifier
    )
    if mixed:
        position = facility.robot.vertices[edge.source].position
        engine.register_entity(ROBOT, 0, TrajectorySegment(0, position, (0, 0), engine.horizon, 0))
        engine.schedule_route(30, ROBOT, 0, (edge.identifier,))
    else:
        for i in range(3):
            engine.register_entity(
                ROBOT, i, TrajectorySegment(0, (4, 20 + i), (0, 0), engine.horizon, 0)
            )
            engine.schedule_motion_change(3 + i, ROBOT, i, (0, 1), 12 + i)
            engine.schedule_motion_change(8 + i, ROBOT, i, (0, -1), 18 + i)


def trace_run(
    facility, *, robots=False, mixed=False, recorder=None, diagnostics=DiagnosticMode.OFF
):
    from autonomy_at_scale.pedestrian_trips import PedestrianTrips, Workforce

    class ExecutionTrace(Trace):
        def __init__(self):
            super().__init__(180, facility, recorder=recorder, diagnostic_mode=diagnostics)
            self.candidate_trace = []
            self.population_trace = []

        def _candidate(self, candidate):
            before = self.candidates_rejected
            super()._candidate(candidate)
            self.candidate_trace.append((candidate, self.candidates_rejected == before))

        def _workforce_observation(self, observation, identifier=None, trip=None):
            super()._workforce_observation(observation, identifier, trip)
            assert self.workforce is not None
            self.population_trace.append(
                (self.current_time, observation, identifier, trip, dict(self.workforce.counts))
            )

    engine = ExecutionTrace()
    engine.attach_workforce(PedestrianTrips(facility), Workforce())
    if robots:
        add_scripted_robots(engine, facility, mixed=mixed)
    engine.run()
    return engine


def comparison(engine):
    return (
        engine.candidate_trace,
        engine.population_trace,
        engine.transitions,
        engine.speed_draws,
        engine.arrivals,
        [r for r in engine.retired if r[0][0] == PEDESTRIAN],
    )


def test_p2_3b_t15_robot_independence():
    facility = build_facility()
    a = trace_run(facility)
    b = trace_run(facility, robots=True)
    assert comparison(a) == comparison(b)
    assert a.workforce is not None and b.workforce is not None
    assert a.workforce.counts == b.workforce.counts and a.workforce.active == b.workforce.active
    print("T15", tuple(map(len, comparison(a))), a.counters, b.counters)


def test_p2_3b_t16_observational_equivalence(tmp_path):
    from autonomy_at_scale.persistence import RunRecorder

    facility = build_facility()
    a = trace_run(facility, robots=True, mixed=True)
    observed = []
    for mode in (DiagnosticMode.OFF, DiagnosticMode.RECORD):
        recorder = RunRecorder(
            tmp_path / mode,
            run_id="mixed",
            root_seed=570,
            facility_id="accepted",
            configuration={"diagnostic_mode": mode.value},
            simulation_start=0,
            intended_end=180,
            facility=facility,
            enabled_tables=("trajectories", "buffer_events", "workforce"),
        )
        b = trace_run(facility, robots=True, mixed=True, recorder=recorder, diagnostics=mode)
        assert comparison(a) == comparison(b)
        assert a.counters == b.counters and a._entities == b._entities and a.retired == b.retired
        assert a.workforce is not None and b.workforce is not None
        assert a.workforce.counts == b.workforce.counts and a.workforce.active == b.workforce.active
        observed.append(b.diagnostic_summary.diagnostic_pair_queries)
    print("T16", tuple(map(len, comparison(a))), a.counters, observed)


def test_p2_3b_t19_bounded_lifecycle(monkeypatch):
    from autonomy_at_scale.pedestrian_trips import Candidate

    prototype, model, state = candidate_fixture(monkeypatch, horizon=60_000, headcount=1)
    assert prototype._facility is not None
    engine = PedestrianEngine(
        60_000,
        prototype._facility,
        root_seed=570,
        diagnostic_mode=DiagnosticMode.OFF,
        walking=WalkingParameters(minimum=1, mode=1, maximum=1, pause_rate=0),
    )
    monkeypatch.setattr(
        model, "iter_candidates", lambda *args: (Candidate(i * 6, 0) for i in range(10000))
    )

    class Constant:
        def random(self):
            return 0.0

        def integers(self, stop):
            return 1

    engine.attach_workforce(model, state)
    assert engine._streams is not None
    uniform = cast(Generator, Constant())
    engine._streams = replace(engine._streams, acceptance=uniform, destination=uniform)
    while engine.step() is not None:
        assert sum(state.counts.values()) + len(state.active) == 1
        assert len(state.active) == len(engine._pedestrians) == engine.active_pedestrian_count <= 1
    assert not engine._pedestrians and not engine._initial_pedestrians and not engine._entities
    assert not state.active and state._next == engine._next_pedestrian_id == 10000
    assert engine.lifecycle_counters.pedestrian_departures == 10000
    assert engine.counters.stale_events_discarded > 0
    print(
        "T19",
        engine.counters,
        engine.lifecycle_counters,
        len(engine._pedestrians),
        len(engine._initial_pedestrians),
        engine.calendar_size,
    )
