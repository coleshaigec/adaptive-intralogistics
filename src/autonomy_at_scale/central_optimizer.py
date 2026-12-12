"""The restricted centralized search, isolated from DES authority."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from time import perf_counter
from typing import TYPE_CHECKING

from autonomy_at_scale.planning import Forecast, Status
from autonomy_at_scale.planning_conflicts import substitutions
from autonomy_at_scale.planning_integration import ForecastPreparation, forecast

if TYPE_CHECKING:
    from autonomy_at_scale.facility import Facility
    from autonomy_at_scale.planning import JointPlan, ResourceRules
    from autonomy_at_scale.planning_integration import Input
    from autonomy_at_scale.production_economics import Economics
    from autonomy_at_scale.route_catalogue import RouteCatalogue

OBJECTIVE_TOLERANCE = 1e-9


@dataclass(frozen=True, slots=True)
class Gate:
    predecessor: int
    predecessor_edge: str
    follower: int
    follower_edge: str
    clearance_task: str
    entry_task: str


@dataclass(frozen=True, slots=True)
class Candidate:
    plan: JointPlan
    value: Forecast
    gates: tuple[Gate, ...] = ()
    incumbent: bool = False
    sequencing: bool = False

    @property
    def key(self) -> tuple:
        return (
            not self.incumbent,
            tuple(sorted((motion.robot, motion.route.identifier) for motion in self.plan.motions)),
            tuple(
                (gate.predecessor, gate.clearance_task, gate.follower, gate.entry_task)
                for gate in self.gates
            ),
        )


@dataclass(frozen=True, slots=True)
class Search:
    selected: Candidate
    candidates: tuple[Candidate, ...]
    fallback: bool
    preparation_seconds: float = 0
    evaluation_seconds: float = 0


def select(candidates: tuple[Candidate, ...]) -> tuple[Candidate, bool]:
    valid = [candidate for candidate in candidates if candidate.value.objective is not None]
    if not valid:
        return next(candidate for candidate in candidates if candidate.incumbent), True
    best = min(
        candidate.value.holding + candidate.value.lateness + candidate.value.motion
        for candidate in valid
    )
    return min(
        (
            candidate
            for candidate in valid
            if candidate.value.holding + candidate.value.lateness + candidate.value.motion
            <= best + OBJECTIVE_TOLERANCE
        ),
        key=lambda candidate: candidate.key,
    ), False


def smith_ratio(priority: float, duration: float) -> float:
    if not (isfinite(priority) and isfinite(duration) and priority >= 0 and duration > 0):
        raise ValueError("invalid Smith contender")
    return priority / duration


def smith_gates(
    inputs: Input,
    facility: Facility,
    economics: Economics,
    prepared: ForecastPreparation,
    horizon: float,
    nominal: Forecast,
) -> tuple[Gate, ...]:
    """Use overlapping nominal spans that can be deferred at legal waiting vertices."""
    if not nominal.schedule:
        return ()
    dates = {key: (start, end) for key, start, end in nominal.schedule}
    _, pairs = prepared.conflicts(inputs.plan)
    requests = {request.identifier: request for request in inputs.observed.requests}
    priorities = {}
    for robot in inputs.observed.robots:
        request = requests.get(robot.assigned) if robot.assigned is not None else None
        priorities[robot.identifier] = (
            economics.projected_priority(
                request.parent.holding,
                request.parent.weight,
                inputs.now,
                request.parent.deadline,
                request.remaining,
            )[2]
            if request
            else 0.0
        )
    edges = {edge.identifier: edge for edge in facility.robot.edges}
    gates = {}
    for a, b in pairs:
        if a.active or b.active:
            continue
        starts = (dates[a.entry][0], dates[b.entry][0])
        ends = (dates[a.clearance][1], dates[b.clearance][1])
        if max(starts) >= min(*ends, inputs.now + horizon):
            continue
        scores = [
            smith_ratio(priorities.get(span.robot, 0), end - start)
            for span, end, start in zip((a, b), ends, starts, strict=True)
        ]
        first, second = sorted(
            zip((a, b), scores, strict=True), key=lambda item: (-item[1], item[0].robot)
        )
        lead, follow = first[0], second[0]
        lead_edge = lead.entry.split(":", 1)[1]
        follow_edge = follow.entry.split(":", 1)[1]
        if (
            lead_edge not in edges
            or follow_edge not in edges
            or not facility.robot.vertices[edges[follow_edge].source].waiting
        ):
            continue
        gate = Gate(lead.robot, lead_edge, follow.robot, follow_edge, lead.clearance, follow.entry)
        gates[lead.clearance, follow.entry] = gate
    return tuple(gates[key] for key in sorted(gates))


def optimize(
    inputs: Input,
    catalogue: RouteCatalogue,
    facility: Facility,
    rules: ResourceRules,
    economics: Economics,
    horizon: float = 120,
    incumbent_gates: tuple[Gate, ...] = (),
    *,
    robot: int | None = None,
    maximum_yield: float = 10,
) -> Search:
    start = perf_counter()
    try:
        prepared = ForecastPreparation(inputs, facility, rules)
        plans = substitutions(inputs.plan, catalogue, robot=robot)
    except (KeyError, ValueError) as error:
        incumbent = Candidate(
            inputs.plan, Forecast(Status.INVALID, detail=str(error)), incumbent=True
        )
        return Search(incumbent, (incumbent,), True, perf_counter() - start)
    prep = perf_counter() - start
    middle = perf_counter()
    nominal = forecast(
        inputs, inputs.plan, economics, facility, rules, horizon=horizon, prepared=prepared
    )
    gates = smith_gates(inputs, facility, economics, prepared, horizon, nominal)
    dates = {key: (start, end) for key, start, end in nominal.schedule}
    if robot is not None:
        gates = tuple(
            gate
            for gate in gates
            if gate.follower == robot
            and dates[gate.clearance_task][1] <= inputs.now + maximum_yield
        )[:1]
    neutral_order: tuple[tuple[str, str], ...] = ()
    if robot is not None and gates and not incumbent_gates:
        gate = gates[0]
        _, pairs = prepared.conflicts(inputs.plan)
        for left, right in pairs:
            if (left.clearance, right.entry) == (gate.clearance_task, gate.entry_task):
                lead, follow = left, right
            elif (right.clearance, left.entry) == (gate.clearance_task, gate.entry_task):
                lead, follow = right, left
            else:
                continue
            first, second = sorted(
                (lead, follow), key=lambda span: (dates[span.entry][0], span.robot)
            )
            neutral_order = ((first.clearance, second.entry),)
            if first is lead:
                gates = ()
            break
    candidates = []
    for i, plan in enumerate(plans):
        retained = incumbent_gates
        if retained:
            _, pairs = prepared.conflicts(plan)
            conflicts = {
                order
                for a, b in pairs
                if not a.active and not b.active
                for order in ((a.clearance, b.entry), (b.clearance, a.entry))
            }
            retained = tuple(
                gate for gate in retained if (gate.clearance_task, gate.entry_task) in conflicts
            )
        order = tuple((gate.clearance_task, gate.entry_task) for gate in retained)
        if i == 0 and not order:
            order = neutral_order
        value = forecast(
            inputs,
            plan,
            economics,
            facility,
            rules,
            horizon=horizon,
            prepared=prepared,
            continue_blockage=True,
            span_order=order,
        )
        candidates.append(Candidate(plan, value, retained, incumbent=i == 0))
    if gates and gates != candidates[0].gates:
        value = forecast(
            inputs,
            inputs.plan,
            economics,
            facility,
            rules,
            horizon=horizon,
            prepared=prepared,
            continue_blockage=True,
            span_order=tuple((gate.clearance_task, gate.entry_task) for gate in gates),
        )
        candidates.append(Candidate(inputs.plan, value, gates, sequencing=True))
    selected, fallback = select(tuple(candidates))
    return Search(selected, tuple(candidates), fallback, prep, perf_counter() - middle)
