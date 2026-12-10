import json
from collections.abc import Iterable, Sequence
from itertools import pairwise
from math import exp, isfinite, sqrt
from typing import cast

import numpy as np
import pytest
from numpy.random import Generator
from numpy.typing import ArrayLike

from autonomy_at_scale.random_streams import make_rng
from autonomy_at_scale.stochastic import (
    CTMCGenerator,
    IntensityVector,
    ParameterSchedule,
    RegimeInterval,
    iter_arrivals,
    iter_modulation,
    sample_ctmc_transition,
    sample_erlang,
    sample_poisson_interarrival,
)

N = 100_000
REPLICATIONS = 5_000
TWO_STATE = ((-2, 2), (3, -3))


def evidence(test: str, **values: object) -> None:
    print("P13_EVIDENCE " + json.dumps({"test": test, **values}, sort_keys=True))


def statistic(
    test: str, name: str, seed: str, n: int, expected: float, tolerance: float, observed: float
) -> None:
    deviation = abs(observed - expected)
    evidence(
        test,
        statistic=name,
        seed=seed,
        n=n,
        expected=expected,
        tolerance=tolerance,
        observed=observed,
        deviation=deviation,
        passed=deviation <= tolerance,
    )
    assert deviation <= tolerance


def moments(
    test: str, seed: str, values: Sequence[float], mean: float, variance: float, fourth: float
) -> None:
    n = len(values)
    statistic(test, "mean", seed, n, mean, 6 * sqrt(variance / n), float(np.mean(values)))
    # Exact variance of the unbiased sample variance in terms of the fourth moment.
    variance_se = sqrt((fourth - (n - 3) / (n - 1) * variance**2) / n)
    statistic(
        test, "unbiased variance", seed, n, variance, 6 * variance_se, float(np.var(values, ddof=1))
    )


def test_p1_3_t08_erlang_moments() -> None:
    rng = make_rng(570, "T08")
    samples = [sample_erlang(rng, 4, 2) for _ in range(N)]
    moments("T08", "570/T08", samples, 2, 1, 4.5)


def test_p1_3_t09_invalid_erlang_parameters() -> None:
    rng = make_rng(570, "T09")
    for shape, error in ((0, ValueError), (-1, ValueError), (1.5, TypeError), (True, TypeError)):
        with pytest.raises(error):
            sample_erlang(rng, cast(int, shape), 2)
    for rate in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            sample_erlang(rng, 3, rate)
    assert sample_erlang(rng, 1, 2) > 0


@pytest.mark.parametrize("matrix", [TWO_STATE, ((-2, 2), (0, 0))])
def test_p1_3_t10_valid_ctmc(matrix: ArrayLike) -> None:
    assert CTMCGenerator(matrix).matrix == matrix


@pytest.mark.parametrize(
    "matrix",
    [
        [],
        [[-1, 1]],
        [[-2, -2], [3, -3]],
        [[2, 2], [3, -3]],
        [[float("nan"), 2], [3, -3]],
        [[-2, 2], [float("inf"), -3]],
        [[-3, 2], [3, -3]],
        [[0, 1e-15], [0, 0]],
    ],
)
def test_p1_3_t10_invalid_ctmc(matrix: ArrayLike) -> None:
    with pytest.raises(ValueError):
        CTMCGenerator(matrix)


def test_p1_3_t11_generator_copies_input() -> None:
    input_matrix = np.array(TWO_STATE, dtype=float)
    generator = CTMCGenerator(input_matrix)
    before = sample_ctmc_transition(generator, 0, make_rng(570, "T11"))
    input_matrix[:] = 0
    assert generator.matrix == TWO_STATE
    assert sample_ctmc_transition(generator, 0, make_rng(570, "T11")) == before
    with pytest.raises(TypeError):
        generator.matrix[0][1] = 99  # pyright: ignore[reportIndexIssue]
    evidence("T11", matrix=generator.matrix, before=before, after=before)


@pytest.mark.parametrize(("state", "rate"), [(0, 2), (1, 3)])
def test_p1_3_t12_two_state_transitions(state: int, rate: int) -> None:
    generator = CTMCGenerator(TWO_STATE)
    rng = make_rng(570, "T12", (state,))
    times = []
    for _ in range(N):
        sample = sample_ctmc_transition(generator, state, rng)
        assert sample is not None
        duration, destination = sample
        assert destination == 1 - state and isfinite(duration) and duration > 0
        times.append(duration)
    statistic(
        "T12",
        f"mean from {state}",
        f"570/T12/({state},)",
        N,
        1 / rate,
        6 / (rate * sqrt(N)),
        float(np.mean(times)),
    )


def test_p1_3_t13_destination_and_conditional_holdings() -> None:
    generator = CTMCGenerator([[-4, 1, 3], [0, 0, 0], [0, 0, 0]])
    rng = make_rng(570, "T13")
    by_destination: dict[int, list[float]] = {1: [], 2: []}
    for _ in range(N):
        sample = sample_ctmc_transition(generator, 0, rng)
        assert sample is not None
        duration, destination = sample
        assert destination in (1, 2) and isfinite(duration) and duration > 0
        by_destination[destination].append(duration)
    statistic(
        "T13",
        "overall holding mean",
        "570/T13",
        N,
        0.25,
        6 * 0.25 / sqrt(N),
        float(np.mean(by_destination[1] + by_destination[2])),
    )
    for destination, probability in ((1, 0.25), (2, 0.75)):
        values = by_destination[destination]
        assert values
        statistic(
            "T13",
            f"proportion {destination}",
            "570/T13",
            N,
            probability,
            6 * sqrt(probability * (1 - probability) / N),
            len(values) / N,
        )
        statistic(
            "T13",
            f"holding mean given {destination}",
            "570/T13",
            len(values),
            0.25,
            6 * 0.25 / sqrt(len(values)),
            float(np.mean(values)),
        )


def test_p1_3_t14_absorption_and_indices() -> None:
    generator = CTMCGenerator([[-2, 2], [0, 0]])
    rng, untouched = make_rng(570, "T14"), make_rng(570, "T14")
    assert sample_ctmc_transition(generator, 1, rng) is None
    actual, expected = (
        int(rng.bit_generator.random_raw()),
        int(untouched.bit_generator.random_raw()),
    )
    assert actual == expected
    for index, error in ((-1, ValueError), (2, ValueError), (0.5, TypeError), (True, TypeError)):
        with pytest.raises(error):
            sample_ctmc_transition(generator, cast(int, index), rng)
    sample = sample_ctmc_transition(generator, 0, rng)
    assert sample is not None and sample[0] > 0 and sample[1] == 1
    evidence("T14", next_raw=actual, untouched_next_raw=expected, valid_transition=sample)


def test_p1_3_t15_schedule_boundaries() -> None:
    schedule = ParameterSchedule([(0, 10, 1), (10, 20, 4), (20, 30, 2)])
    queries = (0, 9.999, 10, 19.999, 20, 29.999)
    actual = [(schedule.parameters_at(t), schedule.next_boundary_after(t)) for t in queries]
    assert actual == [(1, 10), (1, 10), (4, 20), (4, 20), (2, 30), (2, 30)]
    for query in (-1, 30, 31, float("nan")):
        with pytest.raises(ValueError):
            schedule.parameters_at(query)
        with pytest.raises(ValueError):
            schedule.next_boundary_after(query)
    evidence("T15", results=actual)


@pytest.mark.parametrize(
    "intervals",
    [
        [],
        [(0, 0, 1)],
        [(2, 1, 1)],
        [(0, 4, 1), (2, 5, 2)],
        [(0, 2, 1), (3, 5, 2)],
        [(3, 5, 1), (0, 3, 2)],
        [(0, float("inf"), 1)],
        [(-1, 0, 1)],
    ],
)
def test_p1_3_t16_invalid_schedules(intervals: list[tuple[float, float, int]]) -> None:
    with pytest.raises(ValueError):
        ParameterSchedule(intervals)
    valid = ParameterSchedule([(1, 2, 3), (2, 4, 4)])
    assert valid.parameters_at(1) == 3
    assert valid.next_boundary_after(2) == 4


class ControlledDurations:
    def __init__(self, durations: tuple[float, ...]) -> None:
        self._durations = iter(durations)
        self.calls: list[tuple[float, float]] = []

    def exponential(self, scale: float) -> float:
        duration = next(self._durations)
        self.calls.append((scale, duration))
        return duration


@pytest.mark.parametrize("first", [8, 5])
def test_p1_3_t17_discard_departure_at_boundary(first: int) -> None:
    old = CTMCGenerator([[-1, 1], [0, 0]])
    new = CTMCGenerator([[-2, 2], [0, 0]])
    schedule = ParameterSchedule([(0, 5, old), (5, 20, new)])
    control = ControlledDurations((first, 2))
    observed = list(iter_modulation(schedule, 0, cast(Generator, control), 0, 20))
    assert observed == [(0, 5, 0), (5, 7, 0), (7, 20, 1)]
    assert control.calls == [(1.0, first), (0.5, 2)]
    evidence("T17", old_holding=first, intervals=observed, trace=control.calls)


def test_p1_3_t18_poisson_interarrivals() -> None:
    rng = make_rng(570, "T18")
    times = []
    for _ in range(N):
        value = sample_poisson_interarrival(rng, 4)
        assert value is not None and isfinite(value) and value > 0
        times.append(value)
    moments("T18", "570/T18", times, 0.25, 0.0625, 9 / 4**4)


def test_p1_3_t19_zero_and_invalid_intensities() -> None:
    rng, untouched = make_rng(570, "T19"), make_rng(570, "T19")
    assert sample_poisson_interarrival(rng, 0) is None
    actual, expected = (
        int(rng.bit_generator.random_raw()),
        int(untouched.bit_generator.random_raw()),
    )
    assert actual == expected
    for rate in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            sample_poisson_interarrival(rng, rate)
        with pytest.raises(ValueError):
            IntensityVector([1, rate])
    original = np.array([1.0, 0.0])
    vector = IntensityVector(original)
    original[:] = 99
    assert (vector[0], vector[1]) == (1, 0)
    for index, error in ((-1, ValueError), (2, ValueError), (0.5, TypeError), (True, TypeError)):
        with pytest.raises(error):
            vector[cast(int, index)]
    evidence("T19", next_raw=actual, untouched_next_raw=expected, vector=vector.values)


@pytest.mark.parametrize(("old", "new", "expected"), [(6, 2, 6), (6, 3, 7), (4, 2, 6)])
def test_p1_3_t20_discard_arrival_at_regime_boundary(old: int, new: int, expected: int) -> None:
    intervals = [(0, 4, 0), (4, 10, 1)]
    rng = ControlledDurations((old, new, 5))
    arrivals = list(iter_arrivals(intervals, IntensityVector([1, 2]), cast(Generator, rng)))
    assert arrivals == [expected]
    assert rng.calls == [(1, old), (0.5, new), (0.5, 5)]
    assert 4 + new + 5 >= 10
    evidence("T20", old_holding=old, new_holding=new, arrivals=arrivals, trace=rng.calls)


def test_p1_3_t21_homogeneous_poisson() -> None:
    schedule = ParameterSchedule([(0, 10, CTMCGenerator([[0]]))])
    intensities = IntensityVector([2])
    counts = []
    for replication in range(REPLICATIONS):
        path = iter_modulation(schedule, 0, make_rng(570, "T21-mod", (replication,)), 0, 10)
        arrivals = list(iter_arrivals(path, intensities, make_rng(570, "T21", (replication,))))
        assert all(0 <= time < 10 for time in arrivals)
        assert arrivals == sorted(arrivals)
        counts.append(len(arrivals))
    moments("T21", "570/T21/(replication,)", counts, 20, 20, 20 + 3 * 20**2)


def test_p1_3_t22_conditional_integrated_intensity() -> None:
    path = [(0, 2, 0), (2, 5, 1), (5, 7, 2), (7, 10, 0)]
    intensities = IntensityVector([1, 4, 0])
    totals = []
    by_interval = [[], [], [], []]
    for replication in range(REPLICATIONS):
        arrivals = iter_arrivals(path, intensities, make_rng(570, "T22", (replication,)))
        counts = [0, 0, 0, 0]
        for time in arrivals:
            assert 0 <= time < 10
            index = next(i for i, (start, end, _) in enumerate(path) if start <= time < end)
            counts[index] += 1
        assert counts[2] == 0
        totals.append(sum(counts))
        for group, count in zip(by_interval, counts, strict=True):
            group.append(count)
    seed = "570/T22/(replication,)"
    moments("T22", seed, totals, 17, 17, 17 + 3 * 17**2)
    for index, (counts, expected) in enumerate(zip(by_interval, (2, 12, 0, 3), strict=True)):
        statistic(
            "T22",
            f"interval {index} mean",
            seed,
            REPLICATIONS,
            expected,
            6 * sqrt(expected / REPLICATIONS),
            float(np.mean(counts)),
        )


def test_p1_3_t23_finite_horizon_ctmc_distribution() -> None:
    generator = CTMCGenerator(TWO_STATE)
    schedule = ParameterSchedule([(0, 1, generator)])
    counts = [0, 0]
    for replication in range(10_000):
        path = list(iter_modulation(schedule, 0, make_rng(570, "T23", (replication,)), 0, 1))
        assert path[0][0] == 0 and path[0][2] == 0 and path[-1][1] == 1
        assert all(start < end for start, end, _ in path)
        for (_, left_end, source), (right_start, _, destination) in pairwise(path):
            assert left_end == right_start and source != destination
            assert generator.matrix[source][destination] > 0
        counts[path[-1][2]] += 1
    expected = 0.4 * (1 - exp(-5))
    statistic(
        "T23",
        "state 1 frequency",
        "570/T23/(replication,)",
        10_000,
        expected,
        6 * sqrt(expected * (1 - expected) / 10_000),
        counts[1] / 10_000,
    )
    evidence("T23", state_counts=counts)


def test_p1_3_t24_modulation_independent_of_arrivals() -> None:
    schedule = ParameterSchedule([(0, 100, CTMCGenerator([[-1, 1], [2, -2]]))])

    def realization(rates: tuple[int, int]) -> tuple[list[RegimeInterval], list[float]]:
        visited: list[RegimeInterval] = []

        def trace() -> Iterable[RegimeInterval]:
            for interval in iter_modulation(schedule, 0, make_rng(570, "T24-mod"), 0, 100):
                visited.append(interval)
                yield interval

        arrivals = list(iter_arrivals(trace(), IntensityVector(rates), make_rng(570, "T24-arr")))
        return visited, arrivals

    slow, fast = realization((1, 2)), realization((10, 20))
    assert slow[0] == fast[0]
    assert realization((1, 2)) == slow
    assert realization((10, 20)) == fast
    evidence(
        "T24",
        equal_intervals=len(slow[0]),
        arrival_counts=[len(slow[1]), len(fast[1])],
        checksums=[sum(slow[1]), sum(fast[1])],
    )


def test_p1_3_t25_absorbing_state_becomes_active() -> None:
    old = CTMCGenerator([[0, 0], [0, 0]])
    new = CTMCGenerator([[-2, 2], [0, 0]])
    schedule = ParameterSchedule([(0, 10, old), (10, 20, new)])
    rng = ControlledDurations((3,))
    path = iter_modulation(schedule, 0, cast(Generator, rng), 0, 20)
    first = next(path)
    assert first == (0, 10, 0) and rng.calls == []
    observed = [first, *path]
    assert observed == [(0, 10, 0), (10, 13, 0), (13, 20, 1)]
    assert rng.calls == [(0.5, 3)]
    evidence("T25", intervals=observed, trace=rng.calls)


def test_intensity_schedule_splits_regime_interval() -> None:
    rng = ControlledDurations((3, 1, 2))
    schedule = ParameterSchedule(
        [
            (0, 2, IntensityVector([1])),
            (2, 4, IntensityVector([2])),
            (4, 6, IntensityVector([0])),
        ]
    )
    arrivals = list(iter_arrivals([(0, 6, 0)], schedule, cast(Generator, rng)))
    assert arrivals == [3]
    assert rng.calls == [(1, 3), (0.5, 1), (0.5, 2)]


def test_departure_rate_uses_off_diagonal_sum() -> None:
    rng = ControlledDurations((1,))
    generator = CTMCGenerator([[-2 * (1 + 5e-13), 2], [0, 0]])
    assert sample_ctmc_transition(generator, 0, cast(Generator, rng)) == (1, 1)
    assert rng.calls == [(0.5, 1)]


def test_unrepresentable_time_increment_raises() -> None:
    start = float(2**55)
    intervals = [(start, start + 8, 0)]
    rng = ControlledDurations((1,))
    with pytest.raises(FloatingPointError, match="advance"):
        list(iter_arrivals(intervals, IntensityVector([1]), cast(Generator, rng)))
