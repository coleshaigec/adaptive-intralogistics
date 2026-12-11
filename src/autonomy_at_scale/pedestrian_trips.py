"""Schedule-driven trip initiation and aggregate workforce accounting."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from enum import StrEnum
from math import fsum, isfinite, log1p, ulp
from numbers import Integral
from types import MappingProxyType

from numpy.random import Generator

from autonomy_at_scale.facility import TERMINALS, Facility
from autonomy_at_scale.facility_diagnostics import Route, shortest_distances
from autonomy_at_scale.random_streams import make_rng
from autonomy_at_scale.stochastic import (
    CTMCGenerator,
    IntensityVector,
    ParameterSchedule,
    RegimeInterval,
    iter_arrivals,
    iter_modulation,
)

BREAK_ROOM = "break_room"
STAFF_ENTRANCE = "staff_entrance"
DESTINATIONS = (*TERMINALS, BREAK_ROOM, STAFF_ENTRANCE)


class Regime(StrEnum):
    ARRIVAL = "shift arrival"
    ORDINARY = "ordinary production"
    COFFEE_OUT = "coffee outbound"
    COFFEE = "coffee break"
    RETURN = "break return"
    LUNCH_OUT = "lunch outbound"
    LUNCH = "lunch break"
    DEPARTURE = "shift departure"


_DEFAULT_MINUTES = (
    (0, 10, Regime.ARRIVAL),
    (10, 120, Regime.ORDINARY),
    (120, 125, Regime.COFFEE_OUT),
    (125, 135, Regime.COFFEE),
    (135, 140, Regime.RETURN),
    (140, 240, Regime.ORDINARY),
    (240, 245, Regime.LUNCH_OUT),
    (245, 270, Regime.LUNCH),
    (270, 275, Regime.RETURN),
    (275, 360, Regime.ORDINARY),
    (360, 365, Regime.COFFEE_OUT),
    (365, 375, Regime.COFFEE),
    (375, 380, Regime.RETURN),
    (380, 470, Regime.ORDINARY),
    (470, 480, Regime.DEPARTURE),
)
DEFAULT_TIMETABLE = tuple((60.0 * a, 60.0 * b, regime) for a, b, regime in _DEFAULT_MINUTES)


@dataclass(frozen=True, slots=True)
class DepartureRates:
    arrival: float = -log1p(-0.98) / 600
    ordinary: float = 1 / 1800
    recovery: float = 1 / 60
    coffee: float = -log1p(-0.85) / 300
    lunch: float = -log1p(-0.95) / 300
    background: float = 1 / 3600
    returning: float = -log1p(-0.98) / 300
    departure: float = -log1p(-0.98) / 600


@dataclass(frozen=True, slots=True)
class Modulation:
    generator: tuple[tuple[float, ...], ...] = ((-1 / 120, 1 / 120), (1 / 60, -1 / 60))
    multipliers: tuple[float, float] = (0.7, 1.6)
    stationary: tuple[float, float] = (2 / 3, 1 / 3)


@dataclass(frozen=True, slots=True)
class TripStreams:
    modulation: Generator
    candidates: Generator
    acceptance: Generator
    origin: Generator
    destination: Generator

    @classmethod
    def from_seed(cls, seed: int, substream_ids: tuple[int, ...] = ()) -> "TripStreams":
        return cls(
            make_rng(seed, "pedestrian.modulation", substream_ids),
            make_rng(seed, "pedestrian.candidates", substream_ids),
            make_rng(seed, "pedestrian.acceptance", substream_ids),
            make_rng(seed, "pedestrian.origin", substream_ids),
            make_rng(seed, "pedestrian.destination", substream_ids),
        )


def _count(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("workforce counts and trip identifiers must be nonnegative integers")
    return int(value)


@dataclass(frozen=True, slots=True)
class Trip:
    identifier: int
    origin: str
    destination: str
    time: float


class Workforce:
    """Conserved counts and active trips. Arrival is explicitly reported by the caller."""

    def __init__(self, headcount: int = 48, initial: Mapping[str, int] | None = None) -> None:
        self._headcount = _count(headcount)
        self._counts: dict[str, int] = dict.fromkeys(DESTINATIONS, 0)
        if initial is None:
            self._counts[BREAK_ROOM] = (self._headcount + 5) // 10
            self._counts[STAFF_ENTRANCE] = self._headcount - self._counts[BREAK_ROOM]
        else:
            if initial.keys() - self._counts.keys():
                raise ValueError("unknown workforce destination")
            self._counts.update((name, _count(count)) for name, count in initial.items())
            if sum(self._counts.values()) != self._headcount:
                raise ValueError("initial workforce does not match headcount")
        self._trips: dict[int, Trip] = {}
        self._next = 0
        self.counts = MappingProxyType(self._counts)
        self.active = MappingProxyType(self._trips)

    @property
    def headcount(self) -> int:
        return self._headcount

    def initiate(self, origin: str, destination: str, time: float) -> Trip:
        if origin not in self._counts or destination not in self._counts or origin == destination:
            raise ValueError("invalid trip endpoints")
        if self._counts[origin] == 0 or not isfinite(time) or time < 0:
            raise ValueError("invalid start time or empty trip origin")
        trip = Trip(self._next, origin, destination, time)
        self._counts[origin] -= 1
        self._trips[trip.identifier] = trip
        self._next += 1
        return trip

    def complete(self, identifier: int) -> Trip:
        identifier = _count(identifier)
        if identifier not in self._trips:
            raise ValueError("trip is not active")
        trip = self._trips.pop(identifier)
        self._counts[trip.destination] += 1
        return trip


@dataclass(frozen=True, slots=True)
class ODRule:
    rate: float
    destinations: tuple[str, ...]

    def probability(self, destination: str) -> float:
        return 1 / len(self.destinations) if destination in self.destinations else 0.0


def _rules(rates: DepartureRates) -> dict[Regime, dict[str, ODRule]]:
    def uniform(origins: tuple[str, ...], destinations: tuple[str, ...], rate: float):
        if not isfinite(rate) or rate < 0:
            raise ValueError("departure rates must be finite and nonnegative")
        return {
            origin: ODRule(
                rate, tuple(dst for dst in destinations if dst != origin) if rate else ()
            )
            for origin in origins
        }

    residual = (BREAK_ROOM, STAFF_ENTRANCE)
    internal = (*TERMINALS, BREAK_ROOM)
    background = uniform(internal, internal, rates.background)
    return {
        Regime.ARRIVAL: uniform(residual, TERMINALS, rates.arrival),
        Regime.ORDINARY: uniform(TERMINALS, TERMINALS, rates.ordinary)
        | uniform(residual, TERMINALS, rates.recovery),
        Regime.COFFEE_OUT: uniform(TERMINALS, (BREAK_ROOM,), rates.coffee),
        Regime.LUNCH_OUT: uniform(TERMINALS, (BREAK_ROOM,), rates.lunch),
        Regime.COFFEE: background,
        Regime.LUNCH: background,
        Regime.RETURN: uniform((BREAK_ROOM,), TERMINALS, rates.returning),
        Regime.DEPARTURE: uniform(internal, (STAFF_ENTRANCE,), rates.departure),
    }


@dataclass(frozen=True, slots=True)
class Candidate:
    time: float
    state: int


class PedestrianTrips:
    """Static model. Streaming candidates need only headcount, not available counts."""

    def __init__(
        self,
        facility: Facility,
        *,
        timetable: tuple[tuple[float, float, Regime], ...] = DEFAULT_TIMETABLE,
        rates: DepartureRates = DepartureRates(),
        modulation: Modulation = Modulation(),
    ) -> None:
        self.timetable = tuple(timetable)
        self.schedule = ParameterSchedule(self.timetable)
        if self.schedule.start != 0 or any(
            not isinstance(regime, Regime) for _, _, regime in timetable
        ):
            raise ValueError("timetable must start at zero and use known regimes")
        self._rules = _rules(rates)
        self._caps = {
            regime: max(rule.rate for rule in rules.values())
            for regime, rules in self._rules.items()
        }
        generator = CTMCGenerator(modulation.generator)
        multipliers = IntensityVector(modulation.multipliers).values
        pi = tuple(modulation.stationary)
        if (
            len(generator.matrix) != 2
            or len(multipliers) != 2
            or len(pi) != 2
            or any(not isfinite(p) or not 0 <= p <= 1 for p in pi)
            or fsum(pi) != 1
        ):
            raise ValueError("modulation requires a two-state generator and probability vector")
        flow_out = pi[0] * generator.matrix[0][1]
        flow_in = pi[1] * generator.matrix[1][0]
        if abs(flow_out - flow_in) > 1e-12 * max(flow_out, flow_in):
            raise ValueError("modulation initial distribution must be stationary")
        self.generator = generator
        self.stationary = pi
        self.multipliers = IntensityVector(multipliers)
        self._modulation_schedule = ParameterSchedule(((0, self.schedule.end, generator),))

        vertices = {
            destination.identifier: destination.pedestrian_vertex
            for destination in facility.destinations
        }
        if vertices.keys() != set(DESTINATIONS):
            raise ValueError("facility pedestrian destinations do not match the workforce model")
        distances = shortest_distances(facility.pedestrian)
        routes: dict[tuple[str, str], Route] = {}
        for origin, source in vertices.items():
            for destination, target in vertices.items():
                if origin != destination:
                    route = distances.route(source, target)
                    if route is None or not isfinite(route.distance) or route.distance <= 0:
                        raise ValueError(
                            f"missing positive pedestrian route {origin} to {destination}"
                        )
                    routes[origin, destination] = route
        self.routes = MappingProxyType(routes)

    def rule(self, regime: Regime, origin: str) -> ODRule:
        if origin not in DESTINATIONS:
            raise ValueError("unknown workforce origin")
        return self._rules[regime].get(origin, ODRule(0.0, ()))

    def iter_modulation(self, streams: TripStreams) -> Iterator[RegimeInterval]:
        initial = int(streams.modulation.random() >= self.stationary[0])
        return iter_modulation(
            self._modulation_schedule, initial, streams.modulation, 0, self.schedule.end
        )

    def iter_candidates(self, headcount: int, streams: TripStreams) -> Iterator[Candidate]:
        count = _count(headcount)
        if count == 0:
            return
        schedule = ParameterSchedule(
            (
                a,
                b,
                IntensityVector(
                    tuple(
                        (count * self._caps[regime]) * c if c else 0.0
                        for c in self.multipliers.values
                    )
                ),
            )
            for a, b, regime in self.timetable
        )
        for interval in self.iter_modulation(streams):
            for time in iter_arrivals((interval,), schedule, streams.candidates):
                yield Candidate(time, interval[2])

    def dominating_intensity(self, headcount: int, candidate: Candidate) -> float:
        regime = self.schedule.parameters_at(candidate.time)
        multiplier = self.multipliers[candidate.state]
        return (_count(headcount) * self._caps[regime]) * multiplier

    def _weights(self, workforce: Workforce, regime: Regime) -> tuple[tuple[str, float], ...]:
        maximum = self._caps[regime]
        if not maximum:
            return ()
        return tuple(
            (origin, workforce.counts[origin] * (rule.rate / maximum))
            for origin, rule in self._rules[regime].items()
            if workforce.counts[origin] and rule.rate
        )

    def aggregate_intensity(self, workforce: Workforce, candidate: Candidate) -> float:
        regime = self.schedule.parameters_at(candidate.time)
        return (
            fsum(self._weights_only(workforce, regime))
            * self._caps[regime]
            * self.multipliers[candidate.state]
        )

    def _weights_only(self, workforce: Workforce, regime: Regime) -> Iterator[float]:
        return (weight for _, weight in self._weights(workforce, regime))

    def od_intensity(
        self, workforce: Workforce, candidate: Candidate, origin: str, destination: str
    ) -> float:
        rule = self.rule(self.schedule.parameters_at(candidate.time), origin)
        return (
            workforce.counts[origin]
            * rule.rate
            * rule.probability(destination)
            * self.multipliers[candidate.state]
        )

    def acceptance_probability(self, workforce: Workforce, candidate: Candidate) -> float:
        regime = self.schedule.parameters_at(candidate.time)
        return self._probability(
            workforce.headcount,
            self.multipliers[candidate.state],
            fsum(self._weights_only(workforce, regime)),
        )

    @staticmethod
    def _probability(count: int, multiplier: float, weight: float) -> float:
        if not count or not multiplier:
            return 0.0
        fraction = weight / count
        if fraction > 1 + 4 * ulp(1.0):
            raise ArithmeticError("workforce intensity exceeds dominating intensity")
        return min(fraction, 1.0)

    def accept(
        self, workforce: Workforce, candidate: Candidate, streams: TripStreams
    ) -> Trip | None:
        """Thin against current counts, then draw the origin and destination."""
        regime = self.schedule.parameters_at(candidate.time)
        multiplier = self.multipliers[candidate.state]
        weights = self._weights(workforce, regime)
        total = fsum(weight for _, weight in weights)
        probability = self._probability(workforce.headcount, multiplier, total)
        if not probability or streams.acceptance.random() >= probability:
            return None
        cut = streams.origin.random() * total
        cumulative = 0.0
        origin = weights[-1][0]
        for name, weight in weights:
            cumulative += weight
            if cut < cumulative:
                origin = name
                break
        destinations = self._rules[regime][origin].destinations
        destination = destinations[int(streams.destination.integers(len(destinations)))]
        return workforce.initiate(origin, destination, candidate.time)
