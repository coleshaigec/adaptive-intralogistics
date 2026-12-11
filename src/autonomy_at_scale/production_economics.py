"""Analytical production costs and estimators over authorized observations."""

from dataclasses import dataclass
from enum import StrEnum
from math import exp, expm1, fsum, isfinite, log

from autonomy_at_scale.random_streams import _nonnegative_integer


def nonnegative(value: float) -> float:
    if not isfinite(value) or value < 0:
        raise ValueError("expected finite nonnegative quantity")
    return value


@dataclass(frozen=True, slots=True)
class ErlangService:
    shape: int
    rate: float

    def __post_init__(self) -> None:
        if not _nonnegative_integer(self.shape, "shape") or nonnegative(self.rate) == 0:
            raise ValueError("Erlang service requires positive shape and rate")
        if not isfinite(self.mean):
            raise ValueError("Erlang mean is not representable")

    @property
    def mean(self) -> float:
        return self.shape / self.rate

    def residual(self, elapsed: float) -> float:
        """Conditional mean given the service is still active after elapsed seconds."""
        intensity = self.rate * nonnegative(elapsed)
        if intensity == 0:
            return self.mean
        # Scale at the largest Poisson term in the truncated interval [0, shape).
        pivot = min(int(intensity), self.shape - 1) if isfinite(intensity) else self.shape - 1
        mass = 1.0
        remaining = float(self.shape - pivot)
        term = 1.0
        for i in range(pivot, 0, -1):
            term *= i / intensity
            mass += term
            remaining += term * (self.shape - i + 1)
        term = 1.0
        for i in range(pivot + 1, self.shape):
            term *= intensity / i
            mass += term
            remaining += term * (self.shape - i)
        return remaining / mass / self.rate


@dataclass(frozen=True, slots=True)
class ServiceObservation:
    distribution: ErlangService
    started: float
    observed: float

    def remaining(self, now: float, *, confirmed_active: bool = False) -> float:
        if not self.started <= self.observed <= now or not all(
            map(isfinite, (self.started, self.observed, now))
        ):
            raise ValueError("invalid service observation timestamps")
        if confirmed_active:
            if now != self.observed:
                raise ValueError("present activity requires a current confirmation")
            return self.distribution.residual(now - self.started)
        # Approximate uncertain status by residual at the last confirmed epoch minus age.
        return max(
            0.0, self.distribution.residual(self.observed - self.started) - (now - self.observed)
        )


def remaining_processing(active: float, future: tuple[ErlangService, ...]) -> float:
    return fsum((nonnegative(active), *(service.mean for service in future)))


def queue_workload(active_residual: float, ahead: tuple[float, ...]) -> float:
    return fsum((nonnegative(active_residual), *map(nonnegative, ahead)))


@dataclass(frozen=True, slots=True)
class Economics:
    beta: float
    multiplier: float
    eta: float

    def __post_init__(self) -> None:
        if not nonnegative(self.beta) or nonnegative(self.multiplier) <= 1:
            raise ValueError("beta must be positive and multiplier must exceed one")
        nonnegative(self.eta)

    @property
    def cap(self) -> float:
        return log(self.multiplier) / self.beta

    def lateness(self, weight: float, late: float) -> float:
        return self.lateness_between(weight, 0.0, late)

    def lateness_between(self, weight: float, start: float, end: float) -> float:
        if not 0 <= start <= end or not isfinite(end):
            raise ValueError("invalid lateness interval")
        weight = nonnegative(weight)
        if weight == 0 or start == end:
            return 0.0
        cap = self.cap
        b = min(cap, end)
        if start < b:
            top = self.beta * b
            bottom = self.beta * start
            # exp(top) * -expm1(bottom-top) avoids subtracting large primitives.
            # Form exponents for the interval length directly to preserve short intervals.
            gap = self.beta * (b - start)
            if gap == 0:
                curved = weight * exp(bottom) * (b - start)
            else:
                curved = weight * exp(top) * (-expm1(-gap) / self.beta)
        else:
            curved = 0.0
        tail = end - max(start, cap)
        return curved + (weight * self.multiplier * tail if tail > 0 else 0.0)

    def realized_marginal(
        self, holding: float, weight: float, time: float, deadline: float
    ) -> float:
        nonnegative(holding)
        nonnegative(weight)
        if not isfinite(time) or not isfinite(deadline):
            raise ValueError("economic timestamps must be finite")
        late = time - deadline
        if late < 0:
            return holding
        return holding + weight * (self.multiplier if late >= self.cap else exp(self.beta * late))

    def projected_priority(
        self,
        holding: float,
        weight: float,
        now: float,
        observed_deadline: float,
        remaining: float,
    ) -> tuple[float, float, float]:
        completion = now + nonnegative(remaining)
        return (
            completion,
            observed_deadline - completion,
            self.realized_marginal(holding, weight, completion, observed_deadline),
        )


def generated_deadline(release: float, baseline: float, allowance: float) -> float:
    result = release + nonnegative(baseline) * nonnegative(allowance)
    if not isfinite(result):
        raise ValueError("deadline must be finite")
    return result


class TransportStage(StrEnum):
    UNASSIGNED = "unassigned"
    ASSIGNED = "assigned"
    PICKUP = "pickup"
    LOADED = "loaded"
    DROPOFF = "dropoff"
    COMPLETED = "completed"


@dataclass(frozen=True, slots=True)
class TransportEstimate:
    dispatch_wait: float
    empty_distance: float
    velocity: float
    inflation: float
    pickup_mean: float
    dropoff_mean: float

    def __post_init__(self) -> None:
        for value in (
            self.dispatch_wait,
            self.empty_distance,
            self.velocity,
            self.inflation,
            self.pickup_mean,
            self.dropoff_mean,
        ):
            nonnegative(value)
        if self.velocity == 0 or self.inflation < 1:
            raise ValueError("nominal speed must be positive and inflation at least one")

    def nominal(self, distance: float) -> float:
        return self.remaining(TransportStage.UNASSIGNED, distance=distance)

    def uninterrupted(self, distance: float) -> float:
        return (
            (self.empty_distance + nonnegative(distance)) / self.velocity
            + self.pickup_mean
            + self.dropoff_mean
        )

    def remaining(
        self,
        stage: TransportStage,
        *,
        distance: float = 0,
        to_pickup: float | None = None,
        handling_residual: float | None = None,
    ) -> float:
        if stage is TransportStage.COMPLETED:
            return 0.0
        if stage is TransportStage.DROPOFF:
            if handling_residual is None:
                raise ValueError("dropoff residual estimate required")
            return nonnegative(handling_residual)
        loaded = self.inflation * nonnegative(distance) / self.velocity + self.dropoff_mean
        if stage is TransportStage.LOADED:
            return loaded
        if stage is TransportStage.PICKUP:
            if handling_residual is None:
                raise ValueError("pickup residual estimate required")
            return loaded + nonnegative(handling_residual)
        if stage is TransportStage.ASSIGNED:
            if to_pickup is None:
                raise ValueError("distance remaining to pickup required")
            return loaded + nonnegative(to_pickup) / self.velocity + self.pickup_mean
        if stage is TransportStage.UNASSIGNED:
            return (
                loaded + self.dispatch_wait + self.empty_distance / self.velocity + self.pickup_mean
            )
        raise ValueError("unknown transport stage")


@dataclass(frozen=True, slots=True)
class RemainingTime:
    service: float
    queueing: float
    transport: float
    handling: float

    @property
    def total(self) -> float:
        return fsum(map(nonnegative, (self.service, self.queueing, self.transport, self.handling)))
