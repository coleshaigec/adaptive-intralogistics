"""Event-augmented centralized hierarchy using the common physical arbiter."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from math import dist, inf, isfinite
from time import perf_counter
from typing import TYPE_CHECKING

from autonomy_at_scale.central_optimizer import Gate, optimize
from autonomy_at_scale.des import ROBOT, EventKind, Precedence, RobotLifecycle
from autonomy_at_scale.information import (
    Channel,
    IdealLatency,
    InformationTransport,
    Message,
    MessageKind,
)
from autonomy_at_scale.pedestrian_execution import PedestrianEngine
from autonomy_at_scale.planning import (
    CrossingDelays,
    Observations,
    ResourceRules,
    allocate,
    reconsider,
)
from autonomy_at_scale.planning_integration import JobReport, compose
from autonomy_at_scale.production import DeadlineShock, Job, Operation, _Completion
from autonomy_at_scale.robot_execution import Movement, _ControlEvent

if TYPE_CHECKING:
    from autonomy_at_scale.event_calendar import Event
    from autonomy_at_scale.information import ErlangLatency
    from autonomy_at_scale.parking import Parking
    from autonomy_at_scale.production import Production
    from autonomy_at_scale.robot_execution import Fleet
    from autonomy_at_scale.route_catalogue import Route, RouteCatalogue

CENTRAL_EVENT = 14


@dataclass(frozen=True, slots=True)
class Configuration:
    horizon: float = 120
    routine: float = 60
    cooldown: float = 10
    blockage: float = 15
    publication: float = 10
    switch_threshold: float = 20

    def __post_init__(self) -> None:
        values = self.horizon, self.routine, self.cooldown, self.blockage, self.publication
        if not all(isfinite(value) and value > 0 for value in values):
            raise ValueError("central periods must be finite and positive")
        if not isfinite(self.switch_threshold) or self.switch_threshold < 0:
            raise ValueError("invalid switch threshold")


class Replanning:
    """One pending due time and a bounded set of qualifying reasons."""

    def __init__(self, minimum: float) -> None:
        self.minimum = minimum
        self.last = -inf
        self.due: float | None = None
        self.reasons: set[str] = set()
        self.requests: Counter[str] = Counter()
        self.coalesced = self.deferrals = 0

    def request(self, now: float, reason: str) -> float | None:
        self.requests[reason] += 1
        self.reasons.add(reason)
        if self.due is not None:
            self.coalesced += 1
            return None
        self.due = max(now, self.last + self.minimum)
        self.deferrals += int(self.due > now)
        return self.due

    def consume(self, now: float, *, called: bool) -> tuple[str, ...]:
        if now != self.due:
            raise ValueError("inapplicable optimizer event")
        reasons = tuple(sorted(self.reasons))
        self.reasons.clear()
        self.due = None
        if called:
            self.last = now
        return reasons


@dataclass(frozen=True, slots=True)
class Blockage:
    started: float
    token: int


class Blockages:
    def __init__(self, threshold: float) -> None:
        self.threshold = threshold
        self.active: dict[int, Blockage] = {}
        self._next = 0

    def observe(self, robot: int, blocked: bool, now: float) -> Blockage | None:
        if not blocked:
            self.active.pop(robot, None)
        elif robot not in self.active:
            self._next += 1
            episode = Blockage(now, self._next)
            self.active[robot] = episode
            return episode
        return None


@dataclass(frozen=True, slots=True)
class Action:
    name: str
    robot: int = -1
    generation: int = -1


@dataclass(frozen=True, slots=True)
class RouteCommand:
    robot: int
    assignment: int
    generation: int
    edges: tuple[str, ...]
    start: str
    destination: str


@dataclass(frozen=True, slots=True)
class Hold:
    gate: Gate
    follower_generation: int
    predecessor_generation: int
    expires: float


class CentralEngine(PedestrianEngine):
    """Trusted composition dispatches coordination events alongside the common DES."""

    coordination: Centralized | None = None

    def _is_stale(self, event: Event) -> bool:
        if self.coordination is not None and isinstance(event.payload, Action):
            return self.coordination.stale(event.payload, event.time)
        return super()._is_stale(event)

    def _dispatch(self, event: Event) -> None:
        if self.coordination is None:
            super()._dispatch(event)
            return
        if event.kind == CENTRAL_EVENT:
            if not isinstance(event.payload, Action):
                raise RuntimeError("invalid centralized event")
            self.coordination.dispatch(event.payload)
            return
        super()._dispatch(event)
        self.coordination.after(event)


class Centralized:
    """Central policy reads delivered reports. The execution bridge alone reads authority."""

    def __init__(
        self,
        engine: CentralEngine,
        fleet: Fleet,
        production: Production,
        catalogue: RouteCatalogue,
        config: Configuration,
        *,
        latency: ErlangLatency | IdealLatency,
        communication_seed: int,
        parking: Parking | None = None,
    ) -> None:
        if engine.coordination is not None or engine._started:
            raise ValueError("central hierarchy attaches before execution")
        self.engine, self.fleet, self.production, self.catalogue = (
            engine,
            fleet,
            production,
            catalogue,
        )
        facility = engine._facility
        assert facility is not None
        self.facility = facility
        self.parking = parking
        self.config = config
        self.rules = ResourceRules.for_facility(
            self.facility, self.facility.physical.robot_separation
        )
        self.robots = tuple(sorted(fleet.routes))
        self.robot_streams = tuple((f"robot:{r}", "pose") for r in self.robots)
        self.info = InformationTransport(
            engine,
            self._channels(latency),
            seed=communication_seed,
        )
        self.port = fleet.planner_port("central")
        self.replan = Replanning(config.cooldown)
        self.blockages = Blockages(config.blockage)
        self.stats: Counter[str] = Counter()
        self.statuses: Counter[str] = Counter()
        self.jobs: dict[int, tuple[JobReport, float]] = {}
        self._commands: dict[int, RouteCommand] = {}
        self._applied: dict[int, RouteCommand] = {}
        self._holds: dict[int, tuple[Hold, ...]] = {}
        self._entered: set[tuple[int, int, str]] = set()
        self._eligibility: dict[str, tuple] = {}
        self._expired_holds: set[tuple[Gate, int, int]] = set()
        self.minimum_call_gap = inf
        self._handled: dict[int, tuple[int, bool]] = {}
        self._generation = 0
        self._reviews: set[float] = set()
        self._reconsider = False
        self._nominal_missing: dict[int, int] = {}
        self._last_report: dict[int, object] = {}
        self.last_result: tuple[tuple[int, int], ...] = ()
        self.last_objective: float | None = None
        model = engine._trip_model
        self._timetable = model.schedule if model is not None else None
        phases = {"all"} if model is None else {str(phase) for _, _, phase in model.timetable}
        self._delay_history = CrossingDelays(
            (
                (crossing.identifier, phase)
                for crossing in self.facility.crossings
                for phase in phases
            ),
            0.0,
        )
        self._crossing_edges = {
            edge: crossing.identifier
            for crossing in self.facility.crossings
            for edge in crossing.robot_edges
        }
        self._crossing_state: dict[int, tuple[str, str, float, float | None]] = {}
        self._deliberate: dict[int, float] = {}
        self._hold_wakes: set[float] = set()
        engine.coordination = self
        self._start_schedule()

    def _channels(self, latency: ErlangLatency | IdealLatency) -> tuple[Channel, ...]:
        return (
            *(
                Channel(source, "central", stream, MessageKind.STATE, latency)
                for source, stream in self.robot_streams
            ),
            Channel("ERP", "central", "operation", MessageKind.TRANSACTION, IdealLatency()),
            Channel("physical", "central", "completion", MessageKind.TRANSACTION, latency),
            Channel("physical", "central", "blockage", MessageKind.TRANSACTION, latency),
        )

    def _start_schedule(self) -> None:
        self._schedule(self.engine.current_time, Action("periodic"))
        self._schedule(self.engine.current_time, Action("routine"))

    def _publish_fact(self, source: str, stream: str, payload: dict) -> None:
        self.info.publish(
            source,
            "central",
            stream,
            {key: value for key, value in payload.items() if key != "robot"},
        )

    def _route_exhausted(self, robot: int) -> None:
        self.request("route_exhaustion")

    def _delivered(self, payload: Message) -> None:
        if payload.kind is MessageKind.TRANSACTION:
            self._receive()
        elif (
            payload.source.startswith("robot:")
            and isinstance(payload.payload, Mapping)
            and self.port.capture().latest(payload.source, payload.stream).message is payload
        ):
            eligibility = tuple(
                payload.payload.get(key)
                for key in ("assignment", "loaded", "transport_stage", "lifecycle")
            )
            if self._eligibility.get(payload.source) != eligibility:
                self._eligibility[payload.source] = eligibility
                self.review()

    def _schedule(self, time: float, action: Action) -> None:
        if time < self.engine.horizon:
            self.engine._schedule(time, Precedence.PLANNING_DISPATCH, CENTRAL_EVENT, action)

    def stale(self, action: Action, time: float) -> bool:
        if action.name == "optimize":
            return self.replan.due != time
        if action.name == "blockage":
            episode = self.blockages.active.get(action.robot)
            return episode is None or episode.token != action.generation
        if action.name == "apply":
            command = self._commands.get(action.robot)
            return command is None or command.generation != action.generation
        return False

    def request(self, reason: str) -> None:
        due = self.replan.request(self.engine.current_time, reason)
        if due is not None:
            self._schedule(due, Action("optimize"))

    def review(self) -> None:
        now = self.engine.current_time
        if now not in self._reviews and now < self.engine.horizon:
            self._reviews.add(now)
            self._schedule(now, Action("review"))

    def _report(self, robot: int, *, periodic: bool = False) -> None:
        report = self.fleet.planning_report(robot)
        if periodic or self._last_report.get(robot) != report:
            self.info.publish(f"robot:{robot}", "central", "pose", asdict(report))
            self._last_report[robot] = report

    def _phase(self, now: float) -> str:
        if self._timetable is None:
            return "all"
        return str(self._timetable.parameters_at(min(now, self._timetable.end - 1e-9)))

    def _crossing_observation(self, robot: int) -> None:
        now = self.engine.current_time
        active = self.fleet.commitments.get(robot)
        edge = self.fleet.edge_at.get(robot)
        crossing = (
            self._crossing_edges.get(edge) if active is not None and edge is not None else None
        )
        old = self._crossing_state.get(robot)
        paused = active is not None and active.stop_reason == "pedestrian"
        if old is not None:
            name, phase, total, stop = old
            if stop is not None and (not paused or name != crossing):
                total += now - stop
                stop = None
            if name != crossing:
                self._publish_fact(
                    "physical",
                    "completion",
                    {
                        "reason": "crossing",
                        "crossing": name,
                        "phase": phase,
                        "wait": total,
                        "robot": robot,
                    },
                )
                self._crossing_state.pop(robot)
            else:
                self._crossing_state[robot] = (
                    name,
                    phase,
                    total,
                    now if paused and stop is None else stop,
                )
                return
        if crossing is not None:
            self._crossing_state[robot] = (crossing, self._phase(now), 0.0, now if paused else None)

    def _observe_execution(self, robot: int) -> None:
        self._crossing_observation(robot)
        state = self.fleet.status(robot)
        # Planner holds issue no arbiter request and are absent from authoritative waiting.
        episode = self.blockages.observe(robot, state.waiting, self.engine.current_time)
        if episode is not None:
            self.stats["blockage_episodes"] += 1
            self._schedule(
                episode.started + self.config.blockage, Action("blockage", robot, episode.token)
            )
        active = self.fleet.commitments.get(robot)
        command = self._applied.get(robot)
        if active is not None and command is not None:
            entered = robot, command.generation, active.movement.edge
            if entered not in self._entered:
                self._entered.add(entered)
                for waiter, holds in tuple(sorted(self._holds.items())):
                    if any(hold.gate.predecessor == robot for hold in holds):
                        self._drive(waiter)
        self._report(robot)

    def _job_notice(self, identifier: int, source: str, reason: str) -> None:
        reports = self.production.planning_reports(identifier)
        if reason != "deadline":
            self._publish_fact(
                source,
                "operation" if source == "ERP" else "completion",
                {
                    "job": identifier,
                    "report": asdict(reports[0]) if reports else None,
                    "reason": reason,
                },
            )
        elif reports:
            self._publish_fact(
                "ERP",
                "operation",
                {"job": identifier, "deadline": reports[0].deadline, "reason": reason},
            )

    def _receive(self) -> None:
        for message in self.info.take_transactions("central"):
            payload = message.payload
            assert isinstance(payload, Mapping)
            reason = payload["reason"]
            if reason == "blockage":
                self.request("unexpected_blockage")
                continue
            if reason == "crossing":
                crossing, phase, wait = payload["crossing"], payload["phase"], payload["wait"]
                assert (
                    isinstance(crossing, str)
                    and isinstance(phase, str)
                    and isinstance(wait, (int, float))
                )
                self._delay_history.observe(crossing, phase, float(wait))
                self.stats["observed_crossings"] += 1
                continue
            identifier = payload["job"]
            assert type(identifier) is int
            prior = self.jobs.get(identifier)
            if prior and prior[1] > message.generated:
                continue
            if reason == "deadline":
                deadline = payload["deadline"]
                if prior and isinstance(deadline, (int, float)) and prior[0].deadline != deadline:
                    # A deadline message cannot make a stale physical report fresh.
                    self.jobs[identifier] = replace(prior[0], deadline=float(deadline)), prior[1]
                    self._reconsider = True
                    self.request("deadline_revision")
            else:
                row = payload["report"]
                if row is None:
                    self.jobs.pop(identifier, None)
                else:
                    if prior is None and reason != "release":
                        continue
                    assert isinstance(row, Mapping)
                    old_request = prior[0].request if prior else None
                    report = JobReport(**row)  # type: ignore[arg-type]
                    if prior is not None:
                        report = replace(report, deadline=min(prior[0].deadline, report.deadline))
                    self.jobs[identifier] = report, message.generated
                    self._reconsider |= self.jobs[identifier][0].request not in (None, old_request)
            self.review()

    def _input(self):
        # Only the recipient's delivered physical state and ERP/transport mirror cross here.
        from autonomy_at_scale.planning_integration import RobotReport

        view = self.port.capture()
        reports = []
        for source, stream in self.robot_streams:
            observation = view.latest(source, stream)
            if observation.message is not None:
                message = observation.message
                assert isinstance(message.payload, Mapping)
                reports.append((RobotReport(**message.payload), message.generated))  # type: ignore[arg-type]
        delays = {
            f"pedestrian:{c.identifier}": self._delay_history.estimate(
                c.identifier, self._phase(view.time)
            )
            for c in self.facility.crossings
        }
        return compose(
            self.catalogue,
            self.facility,
            view.time,
            tuple(reports),
            tuple(self.jobs.values()),
            delays=delays,
            horizon=self.config.horizon,
            two_leg=True,
        )

    def _assignment_receipt(self, request: int, robot: int, old: int | None = None) -> None:
        # An acknowledged command reveals its own operation, not the robot's pose.
        for key, (job, observed) in tuple(self.jobs.items()):
            if job.request in (request, old) and job.request is not None:
                self.jobs[key] = (
                    replace(job, stage="assigned" if job.request == request else "unassigned"),
                    observed,
                )
        self._activate_assignment(robot)

    def _activate_assignment(self, robot: int) -> None:
        self._holds.pop(robot, None)
        self._applied.pop(robot, None)
        self._commands.pop(robot, None)
        self._nominal_missing.pop(robot, None)
        self.fleet.cancel_pending(robot)
        self._drive(robot)
        self._report(robot)

    def _allocate(self, inputs: Observations) -> None:
        def assign(request: int, robot: int) -> None:
            try:
                self.production.assign(request, robot)
            except ValueError:
                self.stats["stale_proposals"] += 1
                raise
            self.stats["assigned"] += 1
            self._assignment_receipt(request, robot)
            self.request("assignment")

        # The only mutation through this callback is an authoritative proposal.
        proposals = allocate(inputs, self.catalogue, self.production.economics, assign)
        assigned_now = {proposal.request for proposal in proposals if proposal.accepted}
        if not self._reconsider:
            return
        self._reconsider = False
        requests = {r.identifier: r for r in inputs.requests}
        for robot in sorted(inputs.robots, key=lambda row: row.identifier):
            if not robot.before_pickup or robot.assigned not in requests:
                continue
            old = requests[robot.assigned]
            for new in sorted(inputs.requests, key=lambda row: row.identifier):
                if new.identifier in assigned_now:
                    continue
                result = reconsider(
                    self.catalogue,
                    self.production.economics,
                    inputs.now,
                    robot,
                    old,
                    new,
                    self.facility.physical.robot_speed,
                    self.production.pickup.mean,
                    self.production.dropoff.mean,
                    self.config.switch_threshold,
                )
                if not result.recommend:
                    continue
                try:
                    self.production.switch_assignment(
                        robot.identifier, old.identifier, new.identifier
                    )
                except ValueError:
                    self.stats["stale_proposals"] += 1
                    continue
                self.stats["reassigned"] += 1
                assigned_now.add(new.identifier)
                self._assignment_receipt(new.identifier, robot.identifier, old.identifier)
                self.request("reassignment")
                break

    def _issue(self, robot: int, assignment: int, route: Route) -> RouteCommand:
        previous = self._commands.get(robot)
        if previous and (previous.assignment, previous.edges, previous.start) == (
            assignment,
            route.edges,
            route.nodes[0],
        ):
            return previous
        self._generation += 1
        command = RouteCommand(
            robot, assignment, self._generation, route.edges, route.nodes[0], route.nodes[-1]
        )
        self._commands[robot] = command
        self._entered = {entry for entry in self._entered if entry[0] != robot}
        self._expired_holds = {
            entry
            for entry in self._expired_holds
            if robot not in (entry[0].predecessor, entry[0].follower)
        }
        if any(hold.gate.predecessor == robot for holds in self._holds.values() for hold in holds):
            self._schedule(self.engine.current_time, Action("holds"))
        self.stats["issued_routes"] += 1
        self._schedule(self.engine.current_time, Action("apply", robot, command.generation))
        return command

    def _apply(self, robot: int) -> None:
        command = self._commands[robot]
        assigned = self.production._assigned.get(robot)
        if assigned is None or assigned.identifier != command.assignment:
            self.stats["stale_commands"] += 1
            self._commands.pop(robot, None)
            return
        status = self.production.inspect(assigned.job_id)
        if status.stage not in ("assigned", "loaded"):
            self.stats["stale_commands"] += 1
            self._commands.pop(robot, None)
            return
        destination = assigned.leg.destination if status.stage == "loaded" else assigned.leg.origin
        if destination != command.destination or not self._legal_anchor(robot, command.start):
            self.stats["stale_commands"] += 1
            self._commands.pop(robot, None)
            return
        try:
            self.fleet.tentative(robot, command.edges)
        except (ValueError, KeyError):
            self.stats["stale_commands"] += 1
            self._commands.pop(robot, None)
            return
        self.fleet.cancel_pending(robot)
        self._applied[robot] = command
        self._drive(robot)

    def _legal_anchor(self, robot: int, anchor: str) -> bool:
        status = self.fleet.status(robot)
        target = self.facility.robot.vertices[anchor].position
        active = self.fleet.commitments.get(robot)
        if active is None:
            return status.position is not None and dist(status.position, target) <= 1e-9
        if active.continuation:
            return self.catalogue.edge_by_name[active.continuation[-1]].destination == anchor
        return dist(active.target, target) <= 1e-9

    def _drive(self, robot: int) -> None:
        """Local productive continuation on actual clearance and handling events."""
        now = self.engine.current_time
        if (
            now >= self.engine.horizon
            or robot in self.fleet.commitments
            or robot in self.fleet.blocked
        ):
            return
        assigned = self.production._assigned.get(robot)
        if self.parking is not None:
            entity = self.engine.inspect_entity(ROBOT, robot)
            if assigned is not None:
                self.parking.withdraw(robot)
                if entity.lifecycle is RobotLifecycle.PARKED:
                    self.parking.leave(robot)
            if entity.lifecycle is not RobotLifecycle.EXTERNAL or robot in self.parking.pending:
                return
        if assigned is None:
            began = self._deliberate.pop(robot, None)
            if began is not None:
                self.stats["deliberate_wait_ns"] += round((now - began) * 1e9)
            self._applied.pop(robot, None)
            self._holds.pop(robot, None)
            self._handled.pop(robot, None)
            if self.parking is not None:
                self.parking.seek(robot)
            return
        job = self.production.inspect(assigned.job_id)
        if job.stage not in ("assigned", "loaded"):
            return
        loaded = job.stage == "loaded"
        destination = assigned.leg.destination if loaded else assigned.leg.origin
        status = self.fleet.status(robot)
        if status.position is None:
            return
        if dist(status.position, self.facility.robot.vertices[destination].position) <= 1e-9:
            if self._handled.get(robot) != (assigned.identifier, loaded):
                if loaded:
                    self.production.start_dropoff(assigned.identifier)
                else:
                    self.production.start_pickup(assigned.identifier)
                self._handled[robot] = assigned.identifier, loaded
                self._report(robot)
            return
        vertex = next(
            (
                name
                for name, vertex in self.facility.robot.vertices.items()
                if dist(vertex.position, status.position) <= 1e-9
            ),
            None,
        )
        if vertex is None:
            return
        command = self._applied.get(robot)
        edge = None
        if (
            command
            and command.assignment == assigned.identifier
            and command.destination == destination
        ):
            edge = next(
                (
                    name
                    for name in command.edges
                    if self.catalogue.edge_by_name[name].source == vertex
                ),
                None,
            )
        if edge is None:
            route = self.catalogue.route(vertex, destination)
            if route is None or not route.edges:
                return
            existing = self._commands.get(robot)
            if (
                existing
                and self._applied.get(robot) != existing
                and (existing.assignment, existing.start, existing.destination)
                == (assigned.identifier, vertex, destination)
            ):
                return
            self._issue(robot, assigned.identifier, route)
            if command and self._nominal_missing.get(robot) != assigned.identifier:
                self._nominal_missing[robot] = assigned.identifier
                self._route_exhausted(robot)
            return
        if command is None:
            return
        holds = tuple(
            hold
            for hold in self._holds.get(robot, ())
            if (
                hold.expires > now
                and hold.follower_generation == command.generation
                and (prior := self._commands.get(hold.gate.predecessor)) is not None
                and prior.generation == hold.predecessor_generation
                and (hold.gate.predecessor, prior.generation, hold.gate.predecessor_edge)
                not in self._entered
            )
        )
        if holds:
            self._holds[robot] = holds
        else:
            self._holds.pop(robot, None)
        if self._voluntary_hold(robot, command, edge) or any(
            hold.gate.follower_edge == edge for hold in holds
        ):
            self._deliberate.setdefault(robot, now)
        else:
            began = self._deliberate.pop(robot, None)
            if began is not None:
                self.stats["deliberate_wait_ns"] += round((now - began) * 1e9)
            self.fleet.submit(robot, Movement(edge))

    def _voluntary_hold(self, robot: int, command: RouteCommand, edge: str) -> bool:
        return False

    def _optimize(self) -> None:
        start = perf_counter()
        inputs = self._input()
        called = any(m.route.edges for m in inputs.plan.motions)
        previous = self.replan.last
        self.replan.consume(inputs.now, called=called)
        if not called:
            self.stats["skipped_no_motion"] += 1
            return
        self.minimum_call_gap = min(self.minimum_call_gap, inputs.now - previous)
        self.stats["calls"] += 1
        view = self.port.capture()
        for source, stream in self.robot_streams:
            age = view.latest(source, stream).age
            if age is not None:
                self.stats["physical_age_samples"] += 1
                self.stats["physical_age_ns"] += round(age * 1e9)
        self.stats["projection_ns"] += int((perf_counter() - start) * 1e9)
        incumbent_gates = tuple(
            hold.gate
            for holds in self._holds.values()
            for hold in holds
            if hold.expires > inputs.now
            and (follow := self._commands.get(hold.gate.follower)) is not None
            and follow.generation == hold.follower_generation
            and (lead := self._commands.get(hold.gate.predecessor)) is not None
            and lead.generation == hold.predecessor_generation
            and (hold.gate.predecessor, lead.generation, hold.gate.predecessor_edge)
            not in self._entered
        )
        result = optimize(
            inputs,
            self.catalogue,
            self.facility,
            self.rules,
            self.production.economics,
            self.config.horizon,
            incumbent_gates,
        )
        self.stats["preparation_ns"] += int(result.preparation_seconds * 1e9)
        self.stats["evaluation_ns"] += int(result.evaluation_seconds * 1e9)
        self.stats["optimizer_ns"] += int((perf_counter() - start) * 1e9)
        self.stats["candidates"] += len(result.candidates)
        self.stats["smith_candidates"] += sum(c.sequencing for c in result.candidates)
        self.statuses.update(c.value.status for c in result.candidates)
        self.stats["continuation_candidates"] += sum(
            bool(c.value.continuation) for c in result.candidates
        )
        self.stats["restart_candidates"] += sum(bool(c.value.restarts) for c in result.candidates)
        if result.fallback:
            self.stats["fallback"] += 1
            return
        self.stats["retained"] += int(result.selected.incumbent)
        self.stats["selected_continuation"] += bool(result.selected.value.continuation)
        self.last_objective = result.selected.value.objective
        self.last_result = tuple(
            (m.robot, m.route.identifier) for m in result.selected.plan.motions
        )
        observed = {r.identifier: r for r in inputs.observed.robots}
        for a, b in zip(inputs.plan.motions, result.selected.plan.motions, strict=True):
            assignment = observed[b.robot].assigned
            if assignment is not None and a.route != b.route:
                self._issue(b.robot, assignment, b.route)
                self.stats["route_changes"] += 1
        self.stats["smith_plans_selected"] += result.selected.sequencing
        self._install_gates(result.selected.gates)
        if self.engine._recorder is not None:
            self.engine._recorder.record_execution(
                {
                    "time": inputs.now,
                    "outcome": "economic_selection",
                    "robot": None,
                    "commitment": None,
                    "edge": None,
                    "reason": json.dumps(
                        {
                            "routes": self.last_result,
                            "objective": self.last_objective,
                            "candidates": len(result.candidates),
                            "gates": [asdict(gate) for gate in result.selected.gates],
                        }
                    ),
                }
            )

    def _install_gates(self, gates: tuple[Gate, ...]) -> None:
        previous = dict(self._holds)
        self._holds.clear()
        now = self.engine.current_time
        for gate in gates:
            lead = self._commands.get(gate.predecessor)
            follow = self._commands.get(gate.follower)
            if (
                not lead
                or not follow
                or gate.predecessor_edge not in lead.edges
                or gate.follower_edge not in follow.edges
            ):
                continue
            key = gate, follow.generation, lead.generation
            if (
                key in self._expired_holds
                or (gate.predecessor, lead.generation, gate.predecessor_edge) in self._entered
            ):
                continue
            old = next(
                (
                    hold
                    for hold in previous.get(gate.follower, ())
                    if (hold.gate, hold.follower_generation, hold.predecessor_generation) == key
                ),
                None,
            )
            if old is None:
                self.stats["deliberate_gate_installs"] += 1
                # An already submitted request is revoked only if it remains uncommitted,
                # and the robot is currently at the permitted holding vertex.
                status = self.fleet.status(gate.follower)
                source = self.catalogue.edge_by_name[gate.follower_edge].source
                if (
                    status.commitment is None
                    and status.position == self.facility.robot.vertices[source].position
                ):
                    self.fleet.cancel_pending(gate.follower)
                old = Hold(gate, follow.generation, lead.generation, now + self.config.horizon)
                if old.expires not in self._hold_wakes and old.expires < self.engine.horizon:
                    self._hold_wakes.add(old.expires)
                    self._schedule(old.expires, Action("holds"))
            self._holds[gate.follower] = (*self._holds.get(gate.follower, ()), old)
        if self._holds:
            self.stats["active_gate_calls"] += 1
        for robot in sorted(previous.keys() | self._holds.keys()):
            self._drive(robot)

    def dispatch(self, action: Action) -> None:
        now = self.engine.current_time
        match action.name:
            case "routine":
                self.stats["routine"] += 1
                self.review()
                self.request("routine")
                self._schedule(now + self.config.routine, Action("routine"))
            case "periodic":
                for robot in self.robots:
                    self._report(robot, periodic=True)
                self._schedule(now + self.config.publication, Action("periodic"))
            case "review":
                self._reviews.discard(now)
                self._allocate(self._input().observed)
                if self.parking is not None:
                    for robot in self.robots:
                        self._drive(robot)
            case "optimize":
                self._optimize()
            case "apply":
                self._apply(action.robot)
            case "blockage":
                self.info.publish(
                    "physical", "central", "blockage", {"reason": "blockage", "robot": action.robot}
                )
            case "holds":
                self._hold_wakes.discard(now)
                for robot in sorted(self._holds):
                    for hold in self._holds[robot]:
                        if hold.expires <= now:
                            self._expired_holds.add(
                                (hold.gate, hold.follower_generation, hold.predecessor_generation)
                            )
                    self._drive(robot)
            case _:
                raise RuntimeError("unknown coordination event")

    def after(self, event: Event) -> None:
        payload = event.payload
        if self.parking is not None and event.kind in (
            EventKind.BUFFER_REQUEST,
            EventKind.BUFFER_COMPLETION,
            EventKind.BUFFER_RETRY,
        ):
            self.parking.observe_buffer_event()
            for robot in self.robots:
                self._drive(robot)
                self._report(robot)
            self.parking.retry_clear_exits()
        if isinstance(payload, Message) and event.kind == EventKind.INFORMATION_MESSAGE:
            self._delivered(payload)
        elif isinstance(payload, _ControlEvent) and event.kind == EventKind.ROBOT_CONTROL:
            if self.parking is not None and payload.kind == "finish":
                self.parking.retry_clear_exits()
            if payload.kind == "batch":
                for robot in self.robots:
                    self._observe_execution(robot)
            elif payload.robot in self.robots:
                self._observe_execution(payload.robot)
                self._drive(payload.robot)
        elif event.kind == EventKind.PRODUCTION:
            if isinstance(payload, Job):
                self._job_notice(payload.identifier, "ERP", "release")
            elif isinstance(payload, DeadlineShock):
                self._job_notice(payload.job_id, "ERP", "deadline")
            elif isinstance(payload, _Completion):
                if payload.phase == "processing":
                    self._job_notice(payload.job, "ERP", "processing_complete")
                elif payload.phase == "dropoff":
                    self.stats["transport_completed"] += 1
                    self._job_notice(payload.job, "physical", "transport_complete")
                for robot in self.robots:
                    if self.parking is None or self.production._assigned.get(robot) is not None:
                        self._drive(robot)
                    self._report(robot)
            stations = sorted(
                {
                    step.station
                    for active in self.production._jobs.values()
                    if isinstance(step := active.job.route[active.step], Operation)
                }
            )
            for station in stations:
                self.production.start_next_operation(station)
