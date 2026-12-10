"""Finite-state stochastic primitives driven by caller-owned generators."""

from bisect import bisect_right
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from math import fsum, isclose, isfinite

import numpy as np
from numpy.random import Generator
from numpy.typing import ArrayLike

from autonomy_at_scale.random_streams import _nonnegative_integer

type RegimeInterval = tuple[float, float, int]


def _nonnegative_finite(value: float, label: str) -> float:
    try:
        value = float(value)
    except OverflowError as error:
        raise ValueError(f"{label} must be finite and nonnegative") from error
    if not isfinite(value) or value < 0:
        raise ValueError(f"{label} must be finite and nonnegative")
    return value


def _scalar_duration(value: float) -> float:
    if not isfinite(value) or value <= 0:
        raise FloatingPointError("sampled duration must be finite and positive")
    return value


def _scale(rate: float) -> float:
    scale = 1.0 / rate
    if not isfinite(scale):
        raise ValueError("positive rate must have a finite reciprocal")
    return scale


def sample_erlang(rng: Generator, shape: int, rate: float) -> float:
    """Sample an Erlang duration in seconds using shape and rate."""
    shape = _nonnegative_integer(shape, "shape")
    rate = _nonnegative_finite(rate, "rate")
    if shape == 0 or rate == 0:
        raise ValueError("Erlang shape and rate must be positive")
    return _scalar_duration(float(rng.gamma(shape, _scale(rate))))


def sample_poisson_interarrival(rng: Generator, rate: float) -> float | None:
    """Sample a Poisson interarrival duration or return None without drawing at rate zero."""
    rate = _nonnegative_finite(rate, "rate")
    if rate == 0:
        return None
    return _scalar_duration(float(rng.exponential(_scale(rate))))


def _state_index(state: int, count: int) -> int:
    state = _nonnegative_integer(state, "state index")
    if state >= count:
        raise ValueError("state index is out of bounds")
    return state


@dataclass(frozen=True, slots=True)
class _Departure:
    rate: float
    scale: float
    destinations: tuple[int, ...]
    cuts: tuple[float, ...]


@dataclass(frozen=True, slots=True, init=False)
class CTMCGenerator:
    """Validated rates and precomputed positive destination weights."""

    matrix: tuple[tuple[float, ...], ...]
    _departures: tuple[_Departure | None, ...]

    def __init__(self, matrix: ArrayLike) -> None:
        entries = np.asarray(matrix)
        if np.iscomplexobj(entries):
            raise ValueError("generator rates must be real")
        entries = entries.astype(np.float64, copy=False)
        if entries.ndim != 2 or entries.shape[0] == 0 or entries.shape[0] != entries.shape[1]:
            raise ValueError("generator must be a nonempty square matrix")
        rows = tuple(tuple(map(float, row)) for row in entries)
        departures: list[_Departure | None] = []
        for index, row in enumerate(rows):
            diagonal = row[index]
            off_diagonal = row[:index] + row[index + 1 :]
            if not all(map(isfinite, row)) or diagonal > 0 or any(q < 0 for q in off_diagonal):
                raise ValueError("generator entries must be finite with valid signs")
            try:
                rate = fsum(off_diagonal)
            except OverflowError as error:
                raise ValueError("total departure rate must be finite") from error
            if not isclose(-diagonal, rate, rel_tol=1e-12, abs_tol=0.0):
                raise ValueError("generator diagonal must balance off-diagonal rates")
            if rate == 0:
                departures.append(None)
                continue
            positive = [(j, q) for j, q in enumerate(row) if j != index and q > 0]
            cuts = []
            cumulative = 0.0
            for _, weight in positive[:-1]:
                cumulative += weight
                cuts.append(min(cumulative, rate))
            # Defer reciprocal validation until the row is sampled, so a tiny
            # mathematically valid generator can still be represented.
            departures.append(
                _Departure(rate, 1.0 / rate, tuple(j for j, _ in positive), tuple(cuts))
            )
        object.__setattr__(self, "matrix", rows)
        object.__setattr__(self, "_departures", tuple(departures))


def sample_ctmc_transition(
    generator: CTMCGenerator, current_state: int, rng: Generator
) -> tuple[float, int] | None:
    """Sample a holding duration and destination without owning process state."""
    departure = generator._departures[_state_index(current_state, len(generator.matrix))]
    if departure is None:
        return None
    if not isfinite(departure.scale):
        raise ValueError("positive departure rate must have a finite reciprocal")
    duration = _scalar_duration(float(rng.exponential(departure.scale)))
    index = 0
    if departure.cuts:
        index = bisect_right(departure.cuts, float(rng.random()) * departure.rate)
    return duration, departure.destinations[index]


@dataclass(frozen=True, slots=True, init=False)
class ParameterSchedule[T]:
    """Contiguous half-open intervals in seconds, with caller-owned parameter payloads."""

    start: float
    end: float
    _ends: tuple[float, ...]
    _parameters: tuple[T, ...]

    def __init__(self, intervals: Iterable[tuple[float, float, T]]) -> None:
        starts = []
        ends = []
        parameters = []
        for start, end, parameter in intervals:
            start = _nonnegative_finite(start, "interval start")
            end = _nonnegative_finite(end, "interval end")
            if start >= end or (ends and start != ends[-1]):
                raise ValueError("schedule intervals must be positive, contiguous and ordered")
            starts.append(start)
            ends.append(end)
            parameters.append(parameter)
        if not ends:
            raise ValueError("schedule must contain at least one interval")
        object.__setattr__(self, "start", starts[0])
        object.__setattr__(self, "end", ends[-1])
        object.__setattr__(self, "_ends", tuple(ends))
        object.__setattr__(self, "_parameters", tuple(parameters))

    def _index(self, time: float) -> int:
        if not self.start <= time < self.end:
            raise ValueError("query time is outside the active schedule")
        return bisect_right(self._ends, time)

    def parameters_at(self, time: float) -> T:
        """Return the parameters active at time."""
        return self._parameters[self._index(time)]

    def next_boundary_after(self, time: float) -> float:
        """Return the first boundary strictly after an active time."""
        return self._ends[self._index(time)]


@dataclass(frozen=True, slots=True, init=False)
class IntensityVector:
    """Immutable, validated arrival rates indexed by regime."""

    values: tuple[float, ...]

    def __init__(self, values: ArrayLike) -> None:
        vector = np.asarray(values)
        if np.iscomplexobj(vector):
            raise ValueError("intensities must be real")
        vector = vector.astype(np.float64, copy=False)
        if vector.ndim != 1 or vector.size == 0:
            raise ValueError("intensities must be a nonempty vector")
        rates = tuple(_nonnegative_finite(value, "intensity") for value in map(float, vector))
        object.__setattr__(self, "values", rates)

    def __getitem__(self, state: int) -> float:
        return self.values[_state_index(state, len(self.values))]


def iter_modulation(
    schedule: ParameterSchedule[CTMCGenerator],
    initial_state: int,
    rng: Generator,
    start: float,
    end: float,
) -> Iterator[RegimeInterval]:
    """Yield a CTMC path over [start, end), splitting at generator boundaries."""
    time = _nonnegative_finite(start, "observation start")
    end = _nonnegative_finite(end, "observation end")
    if not schedule.start <= time < schedule.end or not time <= end <= schedule.end:
        raise ValueError("observation horizon is outside the schedule")
    state = _state_index(initial_state, len(schedule.parameters_at(time).matrix))

    while time < end:
        generator = schedule.parameters_at(time)
        limit = min(end, schedule.next_boundary_after(time))
        while time < limit:
            transition = sample_ctmc_transition(generator, state, rng)
            if transition is not None:
                duration, destination = transition
                candidate = time + duration
                if candidate < limit:
                    if candidate <= time:
                        raise FloatingPointError("holding duration cannot advance the timestamp")
                    yield time, candidate, state
                    time, state = candidate, destination
                    continue
            yield time, limit, state
            time = limit


def iter_arrivals(
    intervals: Iterable[RegimeInterval],
    intensities: IntensityVector | ParameterSchedule[IntensityVector],
    rng: Generator,
) -> Iterator[float]:
    """Yield conditional Poisson arrivals, discarding candidates at each interval end."""
    previous_end = None
    for start, end, state in intervals:
        time = _nonnegative_finite(start, "regime start")
        end = _nonnegative_finite(end, "regime end")
        if time >= end or (previous_end is not None and time != previous_end):
            raise ValueError("regime intervals must be positive, contiguous and ordered")
        previous_end = end
        while time < end:
            if isinstance(intensities, ParameterSchedule):
                rates = intensities.parameters_at(time)
                limit = min(end, intensities.next_boundary_after(time))
            else:
                rates, limit = intensities, end
            rate = rates[state]
            if rate > 0:
                scale = _scale(rate)
                while True:
                    duration = _scalar_duration(float(rng.exponential(scale)))
                    candidate = time + duration
                    if candidate >= limit:
                        break
                    if candidate <= time:
                        raise FloatingPointError(
                            "interarrival duration cannot advance the timestamp"
                        )
                    yield candidate
                    time = candidate
            time = limit
