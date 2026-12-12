"""Deterministic planning primitives over caller-authorized snapshots."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from heapq import heapify, heappop, heappush
from math import fsum, isfinite
from typing import TYPE_CHECKING

from autonomy_at_scale.production_economics import nonnegative

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from autonomy_at_scale.facility import Facility
    from autonomy_at_scale.production_economics import Economics
    from autonomy_at_scale.route_catalogue import Route, RouteCatalogue


@dataclass(frozen=True, slots=True)
class Origin:
    """Next revisable vertex and the remaining protected forward distance."""

    vertex: str
    prefix_distance: float = 0.0
    prefix_seconds: float = 0.0

    @classmethod
    def interior(cls, catalogue: RouteCatalogue, edge: str, along: float) -> Origin:
        physical = catalogue.edge_by_name[edge]
        if not 0 <= along <= physical.length:
            raise ValueError("invalid longitudinal position")
        return cls(physical.destination, physical.length - along)

    def distance(self, catalogue: RouteCatalogue, target: str) -> float:
        return self.prefix_distance + catalogue.distance(self.vertex, target)


@dataclass(frozen=True, slots=True)
class Obligation:
    job: int
    deadline: float
    holding: float
    weight: float
    observed_at: float

    def cost(self, economics: Economics, now: float, completion: float) -> float:
        holding, late = self.components(economics, now, completion)
        return holding + late

    def components(
        self, economics: Economics, now: float, completion: float
    ) -> tuple[float, float]:
        if not all(map(isfinite, (now, completion, self.deadline, self.observed_at))):
            raise ValueError("nonfinite economic epoch")
        if completion < now or self.observed_at > now:
            raise ValueError("inconsistent economic epoch")
        return (
            nonnegative(self.holding) * (completion - now),
            economics.lateness_between(
                self.weight, max(now - self.deadline, 0), max(completion - self.deadline, 0)
            ),
        )


@dataclass(frozen=True, slots=True)
class Request:
    identifier: int
    parent: Obligation
    pickup: str
    dropoff: str
    remaining: float
    downstream: float
    available: bool


@dataclass(frozen=True, slots=True)
class Robot:
    identifier: int
    origin: Origin
    idle: bool
    assigned: int | None = None
    before_pickup: bool = False


@dataclass(frozen=True, slots=True)
class Observations:
    """Detached inputs. The invoking information authority selects every row."""

    now: float
    robots: tuple[Robot, ...]
    requests: tuple[Request, ...]


@dataclass(frozen=True, slots=True)
class Allocation:
    request: int
    robot: int
    accepted: bool


def allocate(
    view: Observations,
    catalogue: RouteCatalogue,
    economics: Economics,
    propose: Callable[[int, int], object],
) -> tuple[Allocation, ...]:
    """Greedy proposals; returning False or raising a normal stale-state error rejects."""
    idle = {r.identifier: r.origin for r in view.robots if r.idle and r.assigned is None}
    attempts = []
    ranked = sorted(
        (request for request in view.requests if request.available),
        key=lambda request: (
            -economics.projected_priority(
                request.parent.holding,
                request.parent.weight,
                view.now,
                request.parent.deadline,
                request.remaining,
            )[2],
            request.identifier,
        ),
    )
    for request in ranked:
        candidates = (
            (origin.distance(catalogue, request.pickup), robot) for robot, origin in idle.items()
        )
        distance, robot = min(candidates, default=(float("inf"), -1))
        if not isfinite(distance):
            continue
        try:
            accepted = propose(request.identifier, robot) is not False
        except (ValueError, PermissionError):
            accepted = False
        attempts.append(Allocation(request.identifier, robot, accepted))
        if accepted:
            del idle[robot]
    return tuple(attempts)


@dataclass(frozen=True, slots=True)
class Switch:
    status: str
    retain: float | None = None
    alternative: float | None = None
    benefit: float | None = None
    recommend: bool = False


def compare_orders(
    economics: Economics,
    now: float,
    jobs: tuple[Obligation, Obligation],
    retain: tuple[float, float],
    alternative: tuple[float, float],
    distances: tuple[float, float],
    threshold: float,
) -> Switch:
    nonnegative(threshold)
    if jobs[0].job == jobs[1].job:
        return Switch("same_parent")
    first = fsum(job.cost(economics, now, t) for job, t in zip(jobs, retain, strict=True))
    second = fsum(job.cost(economics, now, t) for job, t in zip(jobs, alternative, strict=True))
    first += economics.eta * nonnegative(distances[0])
    second += economics.eta * nonnegative(distances[1])
    benefit = first - second
    return Switch("ok", first, second, benefit, benefit > threshold)


def reconsider(
    catalogue: RouteCatalogue,
    economics: Economics,
    now: float,
    robot: Robot,
    assigned: Request,
    candidate: Request,
    speed: float,
    pickup: float,
    dropoff: float,
    threshold: float,
) -> Switch:
    if robot.assigned != assigned.identifier or not robot.before_pickup or not candidate.available:
        return Switch("ineligible")
    if assigned.parent.job == candidate.parent.job:
        return Switch("same_parent")
    if nonnegative(speed) == 0:
        raise ValueError("speed must be positive")
    handling = nonnegative(pickup) + nonnegative(dropoff)

    def order(a: Request, b: Request) -> tuple[float, float, float]:
        first = catalogue.distance(robot.origin.vertex, a.pickup) + catalogue.distance(
            a.pickup, a.dropoff
        )
        second = catalogue.distance(a.dropoff, b.pickup) + catalogue.distance(b.pickup, b.dropoff)
        arrival = now + robot.origin.prefix_seconds + first / speed + handling
        return (
            arrival + a.downstream,
            arrival + second / speed + handling + b.downstream,
            robot.origin.prefix_distance + first + second,
        )

    a, b, distance = order(assigned, candidate)
    d, c, other_distance = order(candidate, assigned)
    if not all(map(isfinite, (a, b, c, d, distance, other_distance))):
        return Switch("unreachable")
    return compare_orders(
        economics,
        now,
        (assigned.parent, candidate.parent),
        (a, b),
        (c, d),
        (distance, other_distance),
        threshold,
    )


class CrossingDelays:
    def __init__(self, keys: Iterable[tuple[str, str]], nominal: float) -> None:
        self.nominal = nonnegative(nominal)
        self._statistics: dict[tuple[str, str], tuple[int, float]] = dict.fromkeys(keys, (0, 0.0))

    def observe(self, crossing: str, phase: str, wait: float) -> None:
        key = crossing, phase
        count, total = self._statistics[key]
        self._statistics[key] = count + 1, total + nonnegative(wait)

    def statistics(self, crossing: str, phase: str) -> tuple[int, float]:
        return self._statistics[crossing, phase]

    def estimate(self, crossing: str, phase: str) -> float:
        count, total = self.statistics(crossing, phase)
        return total / count if count else self.nominal


class Status(StrEnum):
    OK = "ok"
    INVALID = "invalid"
    INFEASIBLE = "resource_infeasible"
    BLOCKED = "blocked"
    UNAVAILABLE = "unavailable"
    NUMERICAL = "numerical_error"


@dataclass(frozen=True, slots=True)
class Task:
    key: str
    duration: float
    earliest: float = 0
    fixed: float | None = None
    distance: float = 0
    robot: int | None = None


@dataclass(frozen=True, slots=True)
class Constraint:
    before: str
    after: str
    lag: float


@dataclass(frozen=True, slots=True)
class Completion:
    job: Obligation
    terminals: tuple[tuple[str, float], ...]


@dataclass(frozen=True, slots=True)
class Forecast:
    status: Status
    schedule: tuple[tuple[str, float, float], ...] = ()
    completions: tuple[tuple[int, float], ...] = ()
    holding: float = 0
    lateness: float = 0
    motion: float = 0
    operations: int = 0
    detail: str = ""
    positions: tuple[tuple[int, float, float, bool], ...] = ()
    occupied: tuple[tuple[int, tuple[str, ...], float, float], ...] = ()

    continuation: tuple[int, ...] = ()
    restarts: tuple[int, ...] = ()

    @property
    def objective(self) -> float | None:
        return self.holding + self.lateness + self.motion if self.status is Status.OK else None


def evaluate(
    now: float,
    economics: Economics,
    tasks: tuple[Task, ...],
    constraints: tuple[Constraint, ...],
    jobs: tuple[Completion, ...],
) -> Forecast:
    by_key = {task.key: task for task in tasks}
    if (
        not isfinite(now)
        or len(by_key) != len(tasks)
        or any(
            not all(isfinite(x) and x >= 0 for x in (task.duration, task.distance))
            or not isfinite(task.earliest)
            or task.fixed is not None
            and not isfinite(task.fixed)
            for task in tasks
        )
    ):
        return Forecast(Status.INVALID, detail="invalid or duplicate task")
    incoming = dict.fromkeys(by_key, 0)
    starts = {key: max(now, task.earliest) for key, task in by_key.items()}
    ends: dict[str, float] = {}
    outgoing: dict[str, list[Constraint]] = {key: [] for key in by_key}
    for edge in constraints:
        if edge.before not in by_key or edge.after not in by_key or not isfinite(edge.lag):
            return Forecast(Status.INVALID, detail="invalid precedence")
        incoming[edge.after] += 1
        outgoing[edge.before].append(edge)
    ready = [key for key, count in incoming.items() if count == 0]
    heapify(ready)
    operations = 0
    while ready:
        key = heappop(ready)
        task = by_key[key]
        if task.fixed is not None:
            if starts[key] > task.fixed:
                return Forecast(Status.INFEASIBLE, detail="protected start would move")
            starts[key] = task.fixed
        ends[key] = starts[key] + task.duration
        if not isfinite(ends[key]):
            return Forecast(Status.NUMERICAL, detail="unrepresentable end time")
        for edge in outgoing[key]:
            starts[edge.after] = max(starts[edge.after], starts[key] + edge.lag)
            incoming[edge.after] -= 1
            if incoming[edge.after] == 0:
                heappush(ready, edge.after)
            operations += 1
    if len(ends) != len(tasks):
        return Forecast(Status.INFEASIBLE, detail="cyclic precedence")

    # One parent term, with completion equal to the latest of its terminal constraints.
    completion: dict[int, tuple[Obligation, float]] = {}
    for item in jobs:
        if not item.terminals or any(
            key not in ends or not isfinite(tail) or tail < 0 for key, tail in item.terminals
        ):
            return Forecast(Status.INVALID, detail="invalid job continuation")
        end = max(ends[key] + tail for key, tail in item.terminals)
        prior = completion.get(item.job.job)
        if prior is not None:
            if prior[0] != item.job:
                return Forecast(Status.INVALID, detail="conflicting parent observations")
            end = max(end, prior[1])
        completion[item.job.job] = item.job, end
    try:
        costs = [job.components(economics, now, end) for job, end in completion.values()]
        holding = fsum(c[0] for c in costs)
        lateness = fsum(c[1] for c in costs)
        motion = economics.eta * fsum(task.distance for task in tasks)
    except (OverflowError, ValueError):
        return Forecast(Status.NUMERICAL, detail="invalid or unrepresentable economic cost")
    if not all(map(isfinite, (holding, lateness, motion, holding + lateness + motion))):
        return Forecast(Status.NUMERICAL, detail="unrepresentable economic cost")
    return Forecast(
        Status.OK,
        tuple((key, starts[key], ends[key]) for key in sorted(starts)),
        tuple((key, completion[key][1]) for key in sorted(completion)),
        holding,
        lateness,
        motion,
        operations,
    )


@dataclass(frozen=True, slots=True)
class Motion:
    robot: int
    origin: Origin
    route: Route
    speed: float
    earliest: float
    handling: float = 0
    loaded_route: Route | None = None
    dropoff: float = 0


@dataclass(frozen=True, slots=True)
class JointPlan:
    motions: tuple[Motion, ...]

    def substitute(self, robot: int, alternative: Route) -> JointPlan:
        matches = [motion for motion in self.motions if motion.robot == robot]
        if len(matches) != 1 or alternative.nodes[0] != matches[0].origin.vertex:
            raise ValueError("route substitution would change the protected prefix")
        if alternative.nodes[-1] != matches[0].route.nodes[-1]:
            raise ValueError("route substitution would change the target")
        return JointPlan(
            tuple(
                replace(motion, route=alternative) if motion.robot == robot else motion
                for motion in self.motions
            )
        )


def following(
    follower: float,
    leader: float,
    follower_speed: float,
    leader_speed: float,
    separation: float,
    duration: float,
) -> tuple[float, float]:
    """Clamp the follower to the boundary at first catch; stationary thereafter."""
    if follower + separation > leader:
        raise ValueError("invalid initial following separation")
    closing = follower_speed - leader_speed
    stop = min(duration, (leader - follower - separation) / closing) if closing > 0 else duration
    return follower + follower_speed * stop, stop


def route_tasks(
    plan: JointPlan,
    now: float,
    horizon: float,
    *,
    delays: Mapping[str, float],
    order: tuple[tuple[str, str], ...] = (),
) -> tuple[tuple[Task, ...], tuple[Constraint, ...]]:
    """Compile immutable route references and caller-supplied contested footprint orders."""
    if nonnegative(horizon) == 0:
        raise ValueError("positive detailed horizon required")
    tasks = []
    constraints = []
    durations = {}
    for motion in plan.motions:
        origin = motion.origin
        if (
            not motion.route.nodes
            or motion.route.nodes[0] != origin.vertex
            or nonnegative(motion.speed) == 0
            or len(motion.route.cumulative) != len(motion.route.edges) + 1
            or len(motion.route.nodes) != len(motion.route.cumulative)
            or motion.route.cumulative[0] != 0
            or motion.route.cumulative[-1] != motion.route.distance
        ):
            raise ValueError("invalid route origin, speed or geometry")
        prefix = f"{motion.robot}:prefix"
        previous = prefix
        tasks.append(
            Task(prefix, origin.prefix_seconds, now, now, origin.prefix_distance, motion.robot)
        )
        durations[prefix] = origin.prefix_seconds
        elapsed = origin.prefix_seconds
        legs = [(motion.route, "", motion.handling)]
        if motion.loaded_route is not None:
            if motion.loaded_route.nodes[0] != motion.route.nodes[-1]:
                raise ValueError("loaded route must begin at pickup")
            legs.append((motion.loaded_route, "loaded:", motion.dropoff))
        for route, phase, handling in legs:
            encounter_delays = {
                event.start_distance: nonnegative(delays.get(event.resource, 0))
                for event in route.encounters
                if event.resource.startswith("pedestrian:")
            }
            for i, edge in enumerate(route.edges):
                left, right = route.cumulative[i : i + 2]
                distance = right - left
                duration = distance / motion.speed
                if elapsed < horizon:
                    duration += encounter_delays.get(left, 0)
                key = f"{motion.robot}:{phase}{edge}"
                tasks.append(
                    Task(key, duration, motion.earliest, distance=distance, robot=motion.robot)
                )
                constraints.append(Constraint(previous, key, durations[previous]))
                durations[key] = duration
                elapsed += duration
                previous = key
            stage = "pickup" if not phase and motion.loaded_route is not None else "terminal"
            terminal = f"{motion.robot}:{stage}"
            duration = nonnegative(handling)
            tasks.append(Task(terminal, duration, motion.earliest, robot=motion.robot))
            constraints.append(Constraint(previous, terminal, durations[previous]))
            durations[terminal] = duration
            previous = terminal
            elapsed += duration
    for before, after in order:
        if before not in durations or after not in durations:
            raise ValueError("order refers to missing encounter")
        constraints.append(Constraint(before, after, durations[before]))
    return tuple(tasks), tuple(constraints)


@dataclass(frozen=True, slots=True)
class ResourceRules:
    """Static protected sweep conflicts. Directional ordinary edges remain shared."""

    incompatible: frozenset[tuple[str, str]]

    @classmethod
    def for_facility(cls, facility: Facility, separation: float) -> ResourceRules:
        nonnegative(separation)
        graph = facility.robot
        protected = set(facility.exposed_edges) | {
            edge
            for crossing in facility.crossings
            for traversal in crossing.traversals
            for edge in traversal.edges
        }
        geometry = {edge.identifier: graph.motion(edge) for edge in graph.edges}
        protected.update(
            edge.identifier
            for edge in graph.edges
            if edge.infrastructure not in ("primary", "bypass")
        )
        incompatible = {
            tuple(sorted((a, b)))
            for a in protected
            for b in geometry
            if geometry[a].distance(geometry[b]) < separation
        }
        return cls(frozenset((a, b) for a, b in incompatible))


@dataclass(frozen=True, slots=True)
class CapacityUse:
    resource: str
    entry_task: str
    clearance_task: str
    capacity: int


def evaluate_joint(
    now: float,
    economics: Economics,
    plan: JointPlan,
    jobs: tuple[Completion, ...],
    *,
    horizon: float,
    delays: Mapping[str, float],
    order: tuple[tuple[str, str], ...] = (),
    rules: ResourceRules | None = None,
    occupancy: tuple[tuple[str, Task], ...] = (),
    following_bounds: tuple[Constraint, ...] = (),
    capacity_uses: tuple[CapacityUse, ...] = (),
) -> Forecast:
    """Forecast a candidate under its supplied explicit order and protected occupancy."""
    try:
        tasks, constraints = route_tasks(plan, now, horizon, delays=delays)
    except (IndexError, KeyError, ValueError):
        return Forecast(Status.INVALID, detail="invalid proposed route")
    tasks += tuple(task for _, task in occupancy)
    if any(task.fixed is None for _, task in occupancy):
        return Forecast(Status.INVALID, detail="protected occupancy requires a fixed start")
    lookup = {task.key: task for task in tasks}
    try:
        constraints += tuple(Constraint(a, b, lookup[a].duration) for a, b in order)
    except KeyError:
        return Forecast(Status.INVALID, detail="order names an unknown encounter")
    constraints += following_bounds
    result = evaluate(now, economics, tasks, constraints, jobs)
    if result.status is not Status.OK:
        return result
    if capacity_uses:
        intervals = {key: (start, end) for key, start, end in result.schedule}
        capacity: dict[str, int] = {}
        boundaries: dict[str, list[tuple[float, int]]] = {}
        for use in capacity_uses:
            if (
                use.capacity < 1
                or use.capacity != capacity.setdefault(use.resource, use.capacity)
                or use.entry_task not in intervals
                or use.clearance_task not in intervals
            ):
                return Forecast(Status.INVALID, detail="invalid resource capacity declaration")
            start, end = intervals[use.entry_task][0], intervals[use.clearance_task][1]
            if end < start:
                return Forecast(Status.INVALID, detail="clearance before entry")
            end = min(end, now + horizon)
            if start < end:
                boundaries.setdefault(use.resource, []).extend(((start, 1), (end, -1)))
        for resource, events in boundaries.items():
            count = 0
            for _, change in sorted(events):
                count += change
                if count > capacity[resource]:
                    return Forecast(
                        Status.BLOCKED,
                        schedule=result.schedule,
                        operations=result.operations,
                        detail=f"capacity: {resource}",
                    )
    if rules is None:
        return result
    observed_uses = {task.key: edge for edge, task in occupancy}
    for motion in plan.motions:
        observed_uses.update((f"{motion.robot}:{edge}", edge) for edge in motion.route.edges)
    active = [
        (key, begin, min(end, now + horizon))
        for key, begin, end in result.schedule
        if key in observed_uses and begin < min(end, now + horizon)
    ]
    for i, (left, begin, end) in enumerate(active):
        for right, other_begin, other_end in active[i + 1 :]:
            if (
                lookup[left].robot != lookup[right].robot
                and max(begin, other_begin) < min(end, other_end)
                and tuple(sorted((observed_uses[left], observed_uses[right]))) in rules.incompatible
            ):
                return Forecast(
                    Status.BLOCKED,
                    schedule=result.schedule,
                    operations=result.operations,
                    detail=f"unordered shared sweep: {left}, {right}",
                )
    return result
