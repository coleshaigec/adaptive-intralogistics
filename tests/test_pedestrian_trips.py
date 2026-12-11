from collections import Counter
from dataclasses import replace
from heapq import heappop, heappush
from itertools import pairwise
from math import exp, fsum, log, sqrt
from statistics import mean, variance
from typing import cast

import numpy as np
import pytest
from numpy.random import Generator

from autonomy_at_scale.facility import build_facility
from autonomy_at_scale.pedestrian_trips import (
    BREAK_ROOM as BR,
)
from autonomy_at_scale.pedestrian_trips import (
    DESTINATIONS,
    Candidate,
    DepartureRates,
    Modulation,
    PedestrianTrips,
    Regime,
    TripStreams,
    Workforce,
)
from autonomy_at_scale.pedestrian_trips import (
    STAFF_ENTRANCE as SE,
)
from autonomy_at_scale.random_streams import make_rng

W = ("receiving", "A", "B", "C", "D", "dispatch")
FIXED = Modulation(generator=((0, 0), (0, 0)), multipliers=(1, 1), stationary=(1, 0))


@pytest.fixture(scope="module")
def facility():
    return build_facility()


@pytest.fixture(scope="module")
def model(facility):
    return PedestrianTrips(facility)


def test_p2_3a_t01_schedule(model):
    boundaries = [0, 10, 120, 125, 135, 140, 240, 245, 270, 275, 360, 365, 375, 380, 470, 480]
    assert [(a, b) for a, b, _ in model.timetable] == [
        (a * 60, b * 60) for a, b in pairwise(boundaries)
    ]
    assert [model.schedule.parameters_at(t) for t in (7199, 7200, 7500, 8100, 8400)] == [
        Regime.ORDINARY,
        Regime.COFFEE_OUT,
        Regime.COFFEE,
        Regime.RETURN,
        Regime.ORDINARY,
    ]
    with pytest.raises(ValueError):
        model.schedule.parameters_at(28800)
    print("T01", boundaries, len(model.timetable))


def test_p2_3a_t02_initial_population():
    for count, expected in zip((0, 5, 10, 48, 100), (0, 1, 1, 5, 10), strict=True):
        state = Workforce(count)
        assert state.counts[BR] == expected and state.counts[SE] == count - expected
        assert not state.active and sum(state.counts.values()) == count
        print("T02", count, state.counts[BR], state.counts[SE])
    for invalid in (-1, 1.5, True):
        with pytest.raises(ValueError):
            Workforce(cast(int, invalid))
    for initial in ({"B": 4}, {"B": -1}, {"B": True}, {"unknown": 3}):
        with pytest.raises(ValueError):
            Workforce(3, initial)


def conserved(state):
    assert sum(state.counts.values()) + len(state.active) == state.headcount
    assert min(state.counts.values()) >= 0


def test_p2_3a_t03_conservation():
    state = Workforce(3, {"A": 3})
    first = state.initiate("A", "B", 1)
    second = state.initiate("A", BR, 2)
    assert (state.counts["A"], state.counts["B"], state.counts[BR], len(state.active)) == (
        1,
        0,
        0,
        2,
    )
    conserved(state)
    state.complete(first.identifier)
    assert (state.counts["A"], state.counts["B"], state.counts[BR], len(state.active)) == (
        1,
        1,
        0,
        1,
    )
    conserved(state)
    state.complete(second.identifier)
    assert (state.counts["A"], state.counts["B"], state.counts[BR], len(state.active)) == (
        1,
        1,
        1,
        0,
    )
    conserved(state)
    print("T03", dict(state.counts))


def test_p2_3a_t04_invalid_transitions():
    state = Workforce(1, {"A": 1})
    trip = state.initiate("A", "B", 0)
    state.complete(trip.identifier)
    before = dict(state.counts)
    for origin, destination in (("A", "C"), ("B", "B"), ("B", "unknown")):
        with pytest.raises(ValueError):
            state.initiate(origin, destination, 1)
        assert state.counts == before and not state.active
    for identifier in (99, trip.identifier):
        with pytest.raises(ValueError):
            state.complete(identifier)
        assert state.counts == before and not state.active
    print("T04", before)


def test_p2_3a_t05_od_rules(model):
    internal = (*W, BR)
    expected = {
        Regime.ARRIVAL: {i: W for i in (BR, SE)},
        Regime.ORDINARY: {i: tuple(j for j in W if j != i) for i in (*W, BR, SE)},
        Regime.COFFEE_OUT: dict.fromkeys(W, (BR,)),
        Regime.LUNCH_OUT: dict.fromkeys(W, (BR,)),
        Regime.COFFEE: {i: tuple(j for j in internal if j != i) for i in internal},
        Regime.LUNCH: {i: tuple(j for j in internal if j != i) for i in internal},
        Regime.RETURN: {BR: W},
        Regime.DEPARTURE: dict.fromkeys(internal, (SE,)),
    }
    for regime, supports in expected.items():
        for origin in DESTINATIONS:
            rule = model.rule(regime, origin)
            assert rule.destinations == supports.get(origin, ())
            assert bool(rule.rate) == (origin in supports)
            probabilities = [rule.probability(j) for j in DESTINATIONS]
            expected_value = 1 / len(rule.destinations) if rule.destinations else 0.0
            assert probabilities == [
                expected_value if j in rule.destinations else 0 for j in DESTINATIONS
            ]
            assert fsum(probabilities) == bool(rule.destinations)
    print("T05", {str(r): len(s) for r, s in expected.items()})


def test_p2_3a_t06_departure_intensities(model):
    for regime, origin, duration, target in (
        (Regime.ARRIVAL, SE, 600, 0.98),
        (Regime.COFFEE_OUT, "A", 300, 0.85),
        (Regime.LUNCH_OUT, "A", 300, 0.95),
        (Regime.RETURN, BR, 300, 0.98),
        (Regime.DEPARTURE, "A", 600, 0.98),
    ):
        rate = model.rule(regime, origin).rate
        assert 1 - exp(-duration * rate) == pytest.approx(target, abs=2e-16, rel=0)
        print("T06", regime, rate, 1 - exp(-duration * rate))
    assert model.rule(Regime.ORDINARY, "A").rate == 1 / 1800
    assert model.rule(Regime.ORDINARY, BR).rate == 1 / 60
    assert model.rule(Regime.COFFEE, BR).rate == 1 / 3600


def test_p2_3a_t07_ctmc(model, facility):
    assert model.generator.matrix == ((-1 / 120, 1 / 120), (1 / 60, -1 / 60))
    assert [-1 / model.generator.matrix[i][i] for i in (0, 1)] == [120, 60]
    pi = np.asarray(model.stationary)
    assert tuple(pi) == (2 / 3, 1 / 3) and pi.sum() == 1
    np.testing.assert_allclose(pi @ model.generator.matrix, 0, atol=1e-18, rtol=0)
    assert pi @ model.multipliers.values == pytest.approx(1, abs=2e-16)
    assert all(
        model._modulation_schedule.parameters_at(a) is model.generator
        for a, _, _ in model.timetable
    )
    with pytest.raises(ValueError, match="two-state"):
        PedestrianTrips(facility, modulation=Modulation(generator=((0,),)))
    with pytest.raises(ValueError, match="stationary"):
        PedestrianTrips(facility, modulation=Modulation(stationary=(0.5, 0.5)))
    unsplit = PedestrianTrips(facility, timetable=((0, 28800, Regime.ORDINARY),))
    path = list(model.iter_modulation(TripStreams.from_seed(570)))
    assert path == list(unsplit.iter_modulation(TripStreams.from_seed(570)))
    assert any(a < 7200 < b for a, b, _ in path)
    duration = 1_000_000
    long = PedestrianTrips(facility, timetable=((0, duration, Regime.ORDINARY),))
    busy = (
        fsum(b - a for a, b, z in long.iter_modulation(TripStreams.from_seed(570)) if z == 1)
        / duration
    )
    # Stationary two-state indicator has covariance pi0*pi1*exp(-decay*lag).
    decay = 1 / 120 + 1 / 60
    sd = sqrt(2 * (2 / 9) * (duration / decay - (1 - exp(-decay * duration)) / decay**2)) / duration
    multiplier = (1 - busy) * 0.7 + busy * 1.6
    assert busy == pytest.approx(1 / 3, abs=6 * sd, rel=0)
    assert multiplier == pytest.approx(1, abs=6 * sd * 0.9, rel=0)
    print("T07", (1 - busy, busy), multiplier, 6 * sd, 6 * sd * 0.9)


def analytical_state():
    return Workforce(20, {"A": 10, "B": 5, BR: 5})


def test_p2_3a_t08_conditional_intensities(model):
    state = analytical_state()
    candidate = Candidate(601, 0)
    total = model.aggregate_intensity(state, candidate)
    assert total == pytest.approx(0.06416666666666667, abs=1e-16)
    assert total == pytest.approx(0.7 * (15 / 1800 + 5 / 60))
    values = []
    for origin, destination, expected in (
        ("A", "B", 10 / 1800 / 5 * 0.7),
        (BR, "C", 5 / 60 / 6 * 0.7),
    ):
        actual = model.od_intensity(state, candidate, origin, destination)
        assert actual == pytest.approx(expected)
        assert actual / total == pytest.approx(expected / (0.7 * (15 / 1800 + 5 / 60)))
        values.append((actual, actual / total))
    assert fsum(
        model.od_intensity(state, candidate, i, j) for i in DESTINATIONS for j in DESTINATIONS
    ) == pytest.approx(total)
    print("T08", total, values)


class Uniform:
    def __init__(self, value):
        self.value = value

    def random(self):
        return self.value


def with_uniform(value):
    return replace(TripStreams.from_seed(570), acceptance=cast(Generator, Uniform(value)))


def test_p2_3a_t09_thinning(model):
    candidate = Candidate(601, 0)
    state, unaffected = analytical_state(), analytical_state()
    assert model.dominating_intensity(20, candidate) == pytest.approx(0.23333333333333333)
    assert model.acceptance_probability(state, candidate) == pytest.approx(0.275)
    assert model.accept(state, candidate, with_uniform(0.2)) is not None
    assert model.accept(unaffected, candidate, with_uniform(0.3)) is None
    assert unaffected.counts == analytical_state().counts and not unaffected.active
    assert unaffected.initiate("A", "B", 602).identifier == 0
    print("T09", model.dominating_intensity(20, candidate), 0.275, "accept/reject")


def test_p2_3a_t10_interleaved_completion(facility):
    model = PedestrianTrips(facility, timetable=((0, 2000, Regime.ORDINARY),), modulation=FIXED)
    state = Workforce(1, {"A": 1})
    trip = state.initiate("A", BR, 0)
    stream = with_uniform(0.2)
    candidates = model.iter_candidates(1, stream)
    first, second = next(candidates), next(candidates)
    assert first.time < second.time and len(state.active) == 1
    assert model.acceptance_probability(state, first) == 0
    assert model.accept(state, first, stream) is None
    state.complete(trip.identifier)
    assert model.acceptance_probability(state, second) == 1
    started = model.accept(state, second, stream)
    assert started is not None and started.origin == BR
    conserved(state)
    print("T10", first.time, second.time, "0 -> 1")


def check_binomial(values, n, p):
    expectation = n * p
    var = n * p * (1 - p)
    mu4 = 3 * var**2 + var * (1 - 6 * p * (1 - p))
    size = len(values)
    mean_limit = 6 * sqrt(var / size)
    var_limit = 6 * sqrt((mu4 - ((size - 3) / (size - 1)) * var**2) / size)
    assert mean(values) == pytest.approx(expectation, abs=mean_limit, rel=0)
    assert variance(values) == pytest.approx(var, abs=var_limit, rel=0)
    assert min(values) >= 0 and max(values) <= n
    return mean(values), variance(values), expectation, var, mean_limit, var_limit, max(values)


def departures(model, origin, count, replications):
    values = []
    for replication in range(replications):
        state = Workforce(count, {origin: count})
        streams = TripStreams.from_seed(570, (replication,))
        for candidate in model.iter_candidates(count, streams):
            model.accept(state, candidate, streams)
        values.append(len(state.active))
    return values


def test_p2_3a_t11_binomial_depletion(facility):
    model = PedestrianTrips(
        facility,
        timetable=((0, 100, Regime.COFFEE_OUT),),
        modulation=FIXED,
        rates=DepartureRates(coffee=log(2) / 100),
    )
    print("T11", check_binomial(departures(model, "A", 40, 5000), 40, 0.5))


def test_p2_3a_t12_straggler_recovery(facility):
    model = PedestrianTrips(facility, timetable=((0, 300, Regime.ORDINARY),), modulation=FIXED)
    assert model.rule(Regime.ORDINARY, "A").rate == 1 / 1800
    candidate = Candidate(1, 0)
    assert model.aggregate_intensity(Workforce(40, {"A": 40}), candidate) == pytest.approx(
        40 / 1800
    )
    values = departures(model, BR, 40, 1000)
    print("T12", exp(-5), 1 - mean(values) / 40, check_binomial(values, 40, 1 - exp(-5)))


def test_p2_3a_t13_zero_and_depleted(facility):
    model = PedestrianTrips(facility, timetable=((0, 1000, Regime.COFFEE_OUT),), modulation=FIXED)
    assert list(model.iter_candidates(0, TripStreams.from_seed(570))) == []
    stream = TripStreams.from_seed(570)
    unavailable = Workforce(3, {BR: 3})
    candidates = list(model.iter_candidates(3, stream))
    assert candidates and all(
        model.accept(unavailable, item, stream) is None for item in candidates
    )
    state = Workforce(1, {"A": 1})
    assert model.accept(state, Candidate(1, 0), with_uniform(0)) is not None
    assert model.accept(state, Candidate(2, 0), with_uniform(0)) is None
    conserved(state)
    print("T13", len(candidates), "zero acceptances from ineligible/depleted origins")


def recycle(model, streams, *, retain=False):
    state = Workforce()
    pending = []
    trace = []
    regimes = Counter()
    candidates = peak = 0
    previous = -1.0
    for candidate in model.iter_candidates(state.headcount, streams):
        assert previous < candidate.time < model.schedule.end
        previous = candidate.time
        while pending and pending[0][0] <= candidate.time:
            _, identifier = heappop(pending)
            state.complete(identifier)
            conserved(state)
        trip = model.accept(state, candidate, streams)
        candidates += 1
        if retain:
            trace.append((candidate, trip))
        if trip is not None:
            regimes[model.schedule.parameters_at(trip.time)] += 1
            heappush(pending, (trip.time + 90, trip.identifier))
        conserved(state)
        peak = max(peak, len(state.active))
    while pending and pending[0][0] <= model.schedule.end:
        _, identifier = heappop(pending)
        state.complete(identifier)
        conserved(state)
    return candidates, regimes, peak, dict(state.counts), len(state.active), trace


def test_p2_3a_t14_reproducibility(model):
    def run():
        return (
            list(model.iter_modulation(TripStreams.from_seed(570))),
            recycle(model, TripStreams.from_seed(570), retain=True),
        )

    first = run()
    assert first == run()
    make_rng(570, "robot.unrelated").random(10000)
    assert first == run()
    print("T14", len(first[0]), first[1][0], "exact replay including OD marks")


def test_p2_3a_t15_routes(model, facility):
    assert len(model.routes) == 56 and model.routes == PedestrianTrips(facility).routes
    index = {item.identifier: item.pedestrian_vertex for item in facility.destinations}
    edges = set(facility.pedestrian.edges)
    for (origin, destination), route in model.routes.items():
        assert route.source == index[origin] and route.destination == index[destination]
        assert (
            route.edges[0].source == route.source
            and route.edges[-1].destination == route.destination
        )
        assert all(edge in edges for edge in route.edges)
        assert all(left.destination == right.source for left, right in pairwise(route.edges))
        assert fsum(edge.length for edge in route.edges) == pytest.approx(
            route.distance, abs=1e-10, rel=0
        )
    # Independent Floyd–Warshall reference over the physical edge lengths.
    vertices = list(facility.pedestrian.vertices)
    lookup = {v: i for i, v in enumerate(vertices)}
    distances = np.full((len(vertices), len(vertices)), np.inf)
    np.fill_diagonal(distances, 0)
    for edge in edges:
        distances[lookup[edge.source], lookup[edge.destination]] = edge.length
    for k in range(len(vertices)):
        distances = np.minimum(distances, distances[:, k, None] + distances[None, k, :])
    for (origin, destination), route in model.routes.items():
        assert route.distance == pytest.approx(
            distances[lookup[index[origin]], lookup[index[destination]]]
        )
    print(
        "T15_MATRIX",
        [
            [0 if i == j else model.routes[i, j].distance for j in DESTINATIONS]
            for i in DESTINATIONS
        ],
    )
    for pair in ((SE, "receiving"), ("A", BR)):
        print("T15_ROUTE", pair, [e.identifier for e in model.routes[pair].edges])


def test_p2_3a_t16_full_workday(model):
    candidate_count, regimes, peak, counts, active, trace = recycle(
        model, TripStreams.from_seed(570)
    )
    assert set(regimes) == set(Regime)
    assert 0 < sum(regimes.values()) < candidate_count and 0 < peak <= 48
    assert sum(counts.values()) + active == 48 and not trace
    state = Workforce()
    assert set(vars(state)) == {"_headcount", "_counts", "_trips", "_next", "counts", "active"}
    generator = model.iter_candidates(48, TripStreams.from_seed(570))
    next(generator)
    assert generator.gi_frame is not None
    assert not any(isinstance(value, list) for value in generator.gi_frame.f_locals.values())
    print(
        "T16",
        candidate_count,
        sum(regimes.values()),
        candidate_count - sum(regimes.values()),
        {str(regime): count for regime, count in regimes.items()},
        peak,
        counts,
        active,
    )
