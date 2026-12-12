"""Asynchronous unilateral economic policy over common trusted execution."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from math import dist
from time import perf_counter
from typing import TYPE_CHECKING, Any, cast

from autonomy_at_scale.central_optimizer import Gate, optimize
from autonomy_at_scale.centralized import Action, Centralized, Replanning
from autonomy_at_scale.information import Channel, MessageKind
from autonomy_at_scale.planning import CrossingDelays, allocate, reconsider
from autonomy_at_scale.planning_conflicts import ConflictIndex
from autonomy_at_scale.planning_integration import JobReport, RobotReport, compose

if TYPE_CHECKING:
    from autonomy_at_scale.centralized import RouteCommand
    from autonomy_at_scale.information import ErlangLatency, IdealLatency, Message
    from autonomy_at_scale.planning import Observations


@dataclass(frozen=True, slots=True)
class Yield:
    gate: Gate
    own_generation: int
    remote_generation: int
    expires: float


@dataclass(slots=True)
class Agent:
    clock: Replanning
    delays: CrossingDelays
    jobs: dict[int, tuple[JobReport, float]] = field(default_factory=dict)
    deferrals: dict[int, float] = field(default_factory=dict)
    last_intention: dict[str, tuple] = field(default_factory=dict)
    hold: Yield | None = None
    used_holds: set[str] = field(default_factory=set)
    reviews: set[float] = field(default_factory=set)
    stats: Counter[str] = field(default_factory=Counter)


class Decentralized(Centralized):
    """The inherited bridge has physical authority; each decision uses one recipient."""

    maximum_yield = 10.0

    def _channels(self, latency: ErlangLatency | IdealLatency) -> tuple[Channel, ...]:
        return tuple(
            channel
            for recipient, _ in self.robot_streams
            for channel in (
                *(
                    Channel(source, recipient, stream, MessageKind.STATE, latency)
                    for source, stream in self.robot_streams
                    if source != recipient
                ),
                Channel("ERP", recipient, "operation", MessageKind.TRANSACTION, latency),
                Channel("physical", recipient, "completion", MessageKind.TRANSACTION, latency),
            )
        )

    def _start_schedule(self) -> None:
        phases = (
            {"all"}
            if self.engine._trip_model is None
            else {str(phase) for _, _, phase in self.engine._trip_model.timetable}
        )
        keys = tuple(
            (c.identifier, phase) for c in self.facility.crossings for phase in sorted(phases)
        )
        self.agents = {
            r: Agent(Replanning(self.config.cooldown), CrossingDelays(keys, 0)) for r in self.robots
        }
        self.conflicts = ConflictIndex(self.rules)
        now = self.engine.current_time
        self._schedule(now, Action("periodic"))
        for i, r in enumerate(self.robots):
            self._schedule(now + i * self.config.routine / len(self.robots), Action("routine", r))

    def _publish_fact(self, source: str, stream: str, payload: dict) -> None:
        if payload.get("reason") == "crossing":
            robot = payload["robot"]
            self.agents[robot].delays.observe(
                payload["crossing"], payload["phase"], payload["wait"]
            )
            return
        for recipient, _ in self.robot_streams:
            self.info.publish(source, recipient, stream, payload)

    def _report(self, robot: int, *, periodic: bool = False) -> None:
        report = self.fleet.planning_report(robot)
        previous = self._last_report.get(robot)
        command = self._applied.get(robot)
        hold = self.agents[robot].hold
        signature = report, command, hold
        if periodic or previous != signature:
            payload = {
                **asdict(report),
                "intention_generation": command.generation if command else -1,
                "yield_edge": hold.gate.follower_edge if hold else None,
                "yield_until": hold.expires if hold else None,
            }
            for recipient, _ in self.robot_streams:
                if recipient != f"robot:{robot}":
                    self.info.publish(f"robot:{robot}", recipient, "pose", payload)
            self._last_report[robot] = signature
        if (
            isinstance(previous, tuple)
            and previous[0].assignment is not None
            and report.assignment is None
        ):
            self._review(robot)
        if report.assignment is None and report.lifecycle == "parked" and previous != signature:
            self._review(robot)

    def _review(self, robot: int, at: float | None = None) -> None:
        now = self.engine.current_time if at is None else at
        local = self.agents[robot]
        if now < self.engine.horizon and now not in local.reviews:
            local.reviews.add(now)
            self._schedule(now, Action("review", robot))

    def _request(self, robot: int, reason: str) -> None:
        due = self.agents[robot].clock.request(self.engine.current_time, reason)
        self.replan.requests[reason] += 1  # aggregate reporting only
        if due is not None:
            self._schedule(due, Action("optimize", robot))

    def _route_exhausted(self, robot: int) -> None:
        self._request(robot, "route_exhaustion")

    def stale(self, action: Action, time: float) -> bool:
        if action.name == "optimize":
            return self.agents[action.robot].clock.due != time
        return super().stale(action, time)

    def _delivered(self, payload: Message) -> None:
        if not payload.recipient.startswith("robot:"):
            return
        robot = int(payload.recipient.split(":")[1])
        local = self.agents[robot]
        if payload.kind is MessageKind.TRANSACTION:
            for message in self.info.take_transactions(payload.recipient):
                row = message.payload
                assert isinstance(row, Mapping)
                key = row["job"]
                assert isinstance(key, int)
                old = local.jobs.get(key)
                if old and old[1] > message.generated:
                    continue
                if row["reason"] == "deadline":
                    if old:
                        deadline = row["deadline"]
                        assert isinstance(deadline, (float, int))
                        local.jobs[key] = replace(old[0], deadline=deadline), message.generated
                        self._request(robot, "deadline_revision")
                elif row["report"] is None:
                    local.jobs.pop(key, None)
                elif row["reason"] != "release" and old is None:
                    continue
                else:
                    report = row["report"]
                    assert isinstance(report, Mapping)
                    incoming = JobReport(**report)  # type: ignore[arg-type]
                    if old:
                        incoming = replace(
                            incoming, deadline=min(incoming.deadline, old[0].deadline)
                        )
                    local.jobs[key] = incoming, message.generated
                self._review(robot)
            return
        view = self.info.capture(payload.recipient)
        if view.latest(payload.source, payload.stream).message is not payload:
            return
        row = payload.payload
        assert isinstance(row, Mapping)
        old = local.last_intention.get(payload.source)
        signature = (
            row["intention_generation"],
            row["tentative"],
            row["assignment"],
            row["lifecycle"],
        )
        local.last_intention[payload.source] = signature
        if old != signature:
            command = self._applied.get(robot)
            edges = row["tentative"]
            if (
                command
                and isinstance(edges, tuple)
                and all(isinstance(e, str) for e in edges)
                and self.conflicts.compare(command.edges, edges)  # type: ignore[arg-type]
            ):
                self._request(robot, "conflicting_intention")
        if (
            local.hold
            and payload.source == f"robot:{local.hold.gate.predecessor}"
            and not self._hold_live(robot, local.hold)
        ):
            local.hold = None
            self.stats["yield_release_on_report"] += 1
            self._drive(robot)
            self._report(robot)

    def _local_input(self, robot: int):
        recipient = f"robot:{robot}"
        local = self.agents[robot]
        view = self.info.capture(recipient)
        own = self.fleet.planning_report(robot)
        sensed = (
            {item.identity[1]: item for item in self.fleet.sense(robot) if item.identity[0] == 0}
            if own.position is not None
            else {}
        )
        reports = [(own, view.time)]
        for source, stream in self.robot_streams:
            if source == recipient:
                continue
            received = view.latest(source, stream)
            message = received.message
            if message is None:
                continue
            payload = message.payload
            assert isinstance(payload, Mapping)
            data = {
                k: v
                for k, v in payload.items()
                if k not in ("intention_generation", "yield_edge", "yield_until")
            }
            row = RobotReport(**cast("dict[str, Any]", data))
            item = sensed.get(row.robot)
            if item is not None:
                xy = item.position
                along = row.along
                if row.edge is not None:
                    edge = self.catalogue.edge_by_name[row.edge]
                    a = self.facility.robot.vertices[edge.source].position
                    b = self.facility.robot.vertices[edge.destination].position
                    dx, dy = (b[0] - a[0]) / edge.length, (b[1] - a[1]) / edge.length
                    along = (xy[0] - a[0]) * dx + (xy[1] - a[1]) * dy
                    if (
                        not 0 <= along <= edge.length
                        or dist(xy, (a[0] + along * dx, a[1] + along * dy)) > 1e-9
                    ):
                        row = replace(
                            row,
                            edge=None,
                            along=None,
                            target=None,
                            continuation=(),
                            occupied_edges=(),
                        )
                        along = None
                vertex = next(
                    (
                        k
                        for k, v in self.facility.robot.vertices.items()
                        if dist(v.position, xy) <= 1e-9
                    ),
                    None,
                )
                if (
                    row.target is not None
                    and row.along is not None
                    and along is not None
                    and along > row.along + dist(row.position or xy, row.target) + 1e-9
                ):
                    row = replace(row, target=None, continuation=(), occupied_edges=())
                if row.edge is not None or vertex is not None:
                    row = replace(
                        row,
                        position=xy,
                        velocity=item.velocity,
                        along=along,
                        at_vertex=vertex,
                        lifecycle="external",
                        buffer_id=None,
                    )
            reports.append((row, message.generated))
        delays = {
            f"pedestrian:{c.identifier}": local.delays.estimate(
                c.identifier, self._phase(view.time)
            )
            for c in self.facility.crossings
        }
        inputs = compose(
            self.catalogue,
            self.facility,
            view.time,
            tuple(reports),
            tuple(local.jobs.values()),
            delays=delays,
            horizon=self.config.horizon,
            two_leg=True,
        )

        known = {row.request for row, _ in local.jobs.values()}
        missing_cost = tuple(
            f"robot {row.robot}: economic obligation not received"
            for row, _ in reports
            if row.assignment is not None and row.assignment not in known
        )
        return replace(inputs, estimates=(*inputs.estimates, *missing_cost))

    def _claim(self, robot: int, inputs: Observations) -> None:
        local = self.agents[robot]
        own = next((r for r in inputs.robots if r.identifier == robot), None)
        if own is None:
            return
        available = {r.identifier: r for r in inputs.requests if r.available}
        local.deferrals = {key: end for key, end in local.deferrals.items() if key in available}

        def receipt(request: int, old: int | None = None) -> None:
            for key, (row, generated) in tuple(local.jobs.items()):
                if row.request == request or (old is not None and row.request == old):
                    local.jobs[key] = (
                        replace(row, stage="assigned" if row.request == request else "unassigned"),
                        generated,
                    )
            local.hold = None
            local.used_holds.clear()
            self._activate_assignment(robot)

        def attempt(request: int, preferred: int) -> bool:
            if preferred != robot:
                end = local.deferrals.setdefault(request, inputs.now + self.config.cooldown)
                if inputs.now < end:
                    self._review(robot, end)
                    return False
            try:
                self.production.assign(request, robot)
            except ValueError:
                self.stats["stale_proposals"] += 1
                local.stats["claim_rejections"] += 1
                for key, (row, generated) in tuple(local.jobs.items()):
                    if row.request == request:
                        local.jobs[key] = replace(row, stage="claim_unavailable"), generated
                return False
            receipt(request)
            self.stats["assigned"] += 1
            self._request(robot, "assignment")
            return True

        if own.idle:
            # Restrict the shared algorithm to one successful local claim per review.
            claimed = False

            def propose(request: int, preferred: int) -> bool:
                nonlocal claimed
                if claimed:
                    return False
                claimed = attempt(request, preferred)
                return claimed

            allocate(inputs, self.catalogue, self.production.economics, propose)
            return
        old = next((r for r in inputs.requests if r.identifier == own.assigned), None)
        if not own.before_pickup or old is None:
            return
        for other in sorted(available.values(), key=lambda r: r.identifier):
            decision = reconsider(
                self.catalogue,
                self.production.economics,
                inputs.now,
                own,
                old,
                other,
                self.facility.physical.robot_speed,
                self.production.pickup.mean,
                self.production.dropoff.mean,
                self.config.switch_threshold,
            )
            if decision.recommend:
                try:
                    self.production.switch_assignment(robot, old.identifier, other.identifier)
                except ValueError:
                    local.stats["claim_rejections"] += 1
                    continue
                receipt(other.identifier, old.identifier)
                self.stats["reassigned"] += 1
                self._request(robot, "reassignment")
                return

    def _hold_live(self, robot: int, hold: Yield) -> bool:
        now = self.engine.current_time
        command = self._applied.get(robot)
        remote = f"robot:{hold.gate.predecessor}"
        view = self.info.capture(f"robot:{robot}")
        message = view.latest(remote, "pose").message
        if not message or not isinstance(message.payload, Mapping):
            return False
        tentative = message.payload["tentative"]
        occupied = message.payload["occupied_edges"]
        return (
            now < hold.expires
            and command is not None
            and command.generation == hold.own_generation
            and message.payload["intention_generation"] == hold.remote_generation
            and isinstance(tentative, tuple)
            and hold.gate.predecessor_edge in tentative
            and isinstance(occupied, tuple)
            and hold.gate.predecessor_edge not in occupied
        )

    def _voluntary_hold(self, robot: int, command: RouteCommand, edge: str) -> bool:
        hold = self.agents[robot].hold
        return bool(hold and hold.gate.follower_edge == edge and self._hold_live(robot, hold))

    def _individual_optimize(self, robot: int) -> None:
        start = perf_counter()
        local = self.agents[robot]
        inputs = self._local_input(robot)
        own = next((m for m in inputs.plan.motions if m.robot == robot), None)
        called = own is not None and bool(own.route.edges)
        previous = local.clock.last
        local.clock.consume(inputs.now, called=called)
        if not called or own is None:
            return
        self.minimum_call_gap = min(self.minimum_call_gap, inputs.now - previous)
        local.stats["calls"] += 1
        self.stats["calls"] += 1
        local.stats["represented_remote"] += sum(m.robot != robot for m in inputs.plan.motions)
        local.stats["represented_jobs"] += len(inputs.jobs)
        self.stats["projection_ns"] += round((perf_counter() - start) * 1e9)
        incumbent_hold = local.hold
        result = optimize(
            inputs,
            self.catalogue,
            self.facility,
            self.rules,
            self.production.economics,
            self.config.horizon,
            (incumbent_hold.gate,)
            if incumbent_hold and self._hold_live(robot, incumbent_hold)
            else (),
            robot=robot,
            maximum_yield=self.maximum_yield,
        )
        elapsed = round((perf_counter() - start) * 1e9)
        local.stats["optimizer_ns"] += elapsed
        self.stats["optimizer_ns"] += elapsed
        self.stats["preparation_ns"] += round(result.preparation_seconds * 1e9)
        self.stats["evaluation_ns"] += round(result.evaluation_seconds * 1e9)
        self.stats["candidates"] += len(result.candidates)
        self.stats["smith_candidates"] += sum(c.sequencing for c in result.candidates)
        self.statuses.update(c.value.status for c in result.candidates)
        self.stats["continuation_candidates"] += sum(
            bool(c.value.continuation) for c in result.candidates
        )
        if result.fallback:
            self.stats["fallback"] += 1
            return
        selected = result.selected
        self.stats["retained"] += int(selected.incumbent)
        self.stats["selected_continuation"] += bool(selected.value.continuation)
        replacement = next(m for m in selected.plan.motions if m.robot == robot)
        report = self.fleet.planning_report(robot)  # own acknowledged execution state
        if replacement.route != own.route and report.assignment is not None:
            self._issue(robot, report.assignment, replacement.route)
            self.stats["route_changes"] += 1
        command = self._applied.get(robot)
        if selected.sequencing and command is not None and local.hold is None:
            view = self.info.capture(f"robot:{robot}")
            for gate in selected.gates:
                if gate.follower_edge in local.used_holds:
                    continue
                msg = view.latest(f"robot:{gate.predecessor}", "pose").message
                if msg and isinstance(msg.payload, Mapping):
                    generation = msg.payload["intention_generation"]
                    assert isinstance(generation, int)
                    hold = Yield(
                        gate, command.generation, generation, inputs.now + self.maximum_yield
                    )
                    if self._hold_live(robot, hold):
                        local.hold = hold
                        local.used_holds.add(gate.follower_edge)
                        self.stats["smith_plans_selected"] += 1
                        self._schedule(hold.expires, Action("yield", robot))
                        self.fleet.cancel_pending(robot)
                        self._drive(robot)
                        self._report(robot)
                        break
        self.last_result = ((robot, replacement.route.identifier),)
        self.last_objective = selected.value.objective
        if self.engine._recorder is not None:
            self.engine._recorder.record_execution(
                {
                    "time": inputs.now,
                    "outcome": "economic_selection",
                    "robot": robot,
                    "commitment": None,
                    "edge": None,
                    "reason": json.dumps(
                        {
                            "routes": self.last_result,
                            "objective": self.last_objective,
                            "candidates": len(result.candidates),
                            "remote": local.stats["represented_remote"],
                            "yield": asdict(local.hold) if local.hold else None,
                        }
                    ),
                }
            )

    def dispatch(self, action: Action) -> None:
        now, robot = self.engine.current_time, action.robot
        match action.name:
            case "routine":
                self.stats["routine"] += 1
                self._review(robot)
                self._request(robot, "routine")
                self._schedule(now + self.config.routine, Action("routine", robot))
            case "review":
                self.agents[robot].reviews.discard(now)
                self._claim(robot, self._local_input(robot).observed)
                self._drive(robot)
            case "optimize":
                self._individual_optimize(robot)
            case "blockage":
                self._request(robot, "unexpected_blockage")
            case "yield":
                hold = self.agents[robot].hold
                if hold and hold.expires <= now:
                    self.agents[robot].hold = None
                    self.stats["yield_expired"] += 1
                    self._drive(robot)
                    self._report(robot)
            case _:
                super().dispatch(action)
