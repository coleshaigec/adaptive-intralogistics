"""Authoritative production accounting with explicit, policy-independent actions."""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
from math import dist, fsum, hypot, isfinite
from typing import TYPE_CHECKING, Protocol

from autonomy_at_scale.des import (
    ROBOT,
    WAYPOINT_TOLERANCE,
    EventKind,
    Precedence,
    RobotLifecycle,
    SimulatorIntegrityError,
)
from autonomy_at_scale.production_economics import (
    Economics,
    ErlangService,
    TransportEstimate,
    TransportStage,
    generated_deadline,
    nonnegative,
)
from autonomy_at_scale.random_streams import _nonnegative_integer, make_rng
from autonomy_at_scale.stochastic import sample_erlang
from autonomy_at_scale.trajectory import position_at

if TYPE_CHECKING:
    from autonomy_at_scale.des import DESEngine, EntityIdentity
    from autonomy_at_scale.event_calendar import Event
    from autonomy_at_scale.information import Channel, InformationTransport
    from autonomy_at_scale.trajectory import TrajectorySegment


class DistanceLookup(Protocol):
    def distance(self, source: str, destination: str, /) -> float: ...


@dataclass(frozen=True, slots=True)
class Operation:
    station: str
    service: ErlangService


@dataclass(frozen=True, slots=True)
class Leg:
    origin: str
    destination: str


type Step = Operation | Leg


@dataclass(frozen=True, slots=True)
class Job:
    identifier: int
    released: float
    original_deadline: float
    holding: float
    weight: float
    route: tuple[Step, ...]

    def __post_init__(self) -> None:
        _nonnegative_integer(self.identifier, "job ID")
        if not all(map(isfinite, (self.released, self.original_deadline))):
            raise ValueError("invalid job timestamps")
        nonnegative(self.holding)
        nonnegative(self.weight)
        if type(self.route) is not tuple or not self.route:
            raise ValueError("a job needs an immutable nonempty production route")
        location = None
        for step in self.route:
            if (
                isinstance(step, Operation)
                and step.station
                and isinstance(step.service, ErlangService)
            ):
                origin = destination = step.station
            elif (
                isinstance(step, Leg)
                and step.origin
                and step.destination
                and step.origin != step.destination
            ):
                origin, destination = step.origin, step.destination
            else:
                raise ValueError("invalid production step")
            if location is not None and location != origin:
                raise ValueError("production route requires an explicit connecting transport")
            location = destination


@dataclass(frozen=True, slots=True)
class TransportRequest:
    identifier: int
    job_id: int
    step: int
    leg: Leg


@dataclass(slots=True)
class _Request:
    value: TransportRequest
    stage: TransportStage = TransportStage.UNASSIGNED
    robot: int | None = None


@dataclass(slots=True)
class _Active:
    job: Job
    deadline: float
    cost_time: float
    ready_at: float
    step: int = 0
    request: _Request | None = None
    active_service: str | None = None
    service_end: float | None = None
    service_started: float | None = None
    holding: float = 0
    lateness: float = 0
    violated: bool = False


@dataclass(frozen=True, slots=True)
class DeadlineShock:
    job_id: int
    allowance: float | None = None
    absolute: float | None = None

    def __post_init__(self) -> None:
        _nonnegative_integer(self.job_id, "shock target")
        if (self.allowance is None) == (self.absolute is None):
            raise ValueError("choose exactly one shock specification")
        if self.allowance is not None:
            nonnegative(self.allowance)
        if self.absolute is not None and not isfinite(self.absolute):
            raise ValueError("replacement deadline must be finite")


@dataclass(frozen=True, slots=True)
class _Completion:
    job: int
    step: int
    phase: str


@dataclass(frozen=True, slots=True)
class JobStatus:
    job: Job
    deadline: float
    step: int
    stage: str
    request: TransportRequest | None
    assigned_robot: int | None


@dataclass(frozen=True, slots=True)
class Cost:
    holding: float
    lateness: float
    motion: float
    impulses: float = 0.0

    @property
    def total(self) -> float:
        return fsum((self.holding, self.lateness, self.motion, self.impulses))


class Production:
    """No assignment, dispatch, queue ordering, or transport route policy is implied."""

    def __init__(
        self,
        engine: DESEngine,
        economics: Economics,
        *,
        seed: int,
        pickup: ErlangService,
        dropoff: ErlangService,
        nominal: TransportEstimate,
        distances: DistanceLookup,
        information: InformationTransport | None = None,
        deadline_channels: tuple[Channel, ...] = (),
    ) -> None:
        if engine._started or engine._production is not None:
            raise ValueError("production must attach once before execution")
        if nominal.pickup_mean != pickup.mean or nominal.dropoff_mean != dropoff.mean:
            raise ValueError("nominal handling means must match configured services")
        if (information is not None and information is not engine._information) or (
            deadline_channels and information is None
        ):
            raise ValueError("deadline publication requires the engine's attached transport")
        self.engine = engine
        self.economics = economics
        self.seed = _nonnegative_integer(seed, "production seed")
        self.pickup, self.dropoff, self.nominal, self.distances = (
            pickup,
            dropoff,
            nominal,
            distances,
        )
        self.information, self.deadline_channels = information, deadline_channels
        self._jobs: dict[int, _Active] = {}
        self._stations: dict[str, int] = {}
        self._assigned: dict[int, TransportRequest] = {}
        self._requests: dict[int, _Active] = {}
        self._next_request = 0
        self._last_release = -1
        self._loaded: set[int] = set()
        self._distance: dict[int, list[float]] = {}
        self._cut: dict[int, float] = {}
        self._holding = self._lateness = 0.0
        self.completed = self.released = self.violations = self.revisions = self.skipped = 0
        self.peak_wip = self.peak_requests = 0
        engine._production = self

    @property
    def wip(self) -> int:
        return len(self._jobs)

    def inspect(self, identifier: int) -> JobStatus:
        active = self._jobs[identifier]
        request = active.request
        stage = request.stage.value if request else active.active_service or "ready"
        return JobStatus(
            active.job,
            active.deadline,
            active.step,
            stage,
            request.value if request else None,
            request.robot if request else None,
        )

    def eligible(self, station: str) -> tuple[int, ...]:
        if station in self._stations:
            return ()
        return tuple(
            j
            for j, active in self._jobs.items()
            if not active.active_service
            and isinstance(step := active.job.route[active.step], Operation)
            and step.station == station
        )

    def overdue(self) -> int:
        return sum(self.engine.current_time > active.deadline for active in self._jobs.values())

    def distance(self, origin: str, destination: str) -> float:
        distance = self.distances.distance(origin, destination)
        if not isfinite(distance):
            raise ValueError(f"unreachable robot route: {origin} to {destination}")
        return distance

    def baseline(self, steps: tuple[Step, ...]) -> float:
        return fsum(
            step.service.mean
            if isinstance(step, Operation)
            else self.nominal.uninterrupted(self.distance(step.origin, step.destination))
            for step in steps
        )

    def synthetic_job(
        self,
        identifier: int,
        release: float,
        holding: float,
        weight: float,
        route: tuple[Step, ...],
        allowance: float,
    ) -> Job:
        return Job(
            identifier,
            release,
            generated_deadline(release, self.baseline(route), allowance),
            holding,
            weight,
            route,
        )

    def _nominal_remaining(self, active: _Active) -> float:
        step = active.job.route[active.step]
        future = self.baseline(active.job.route[active.step + 1 :])
        elapsed = (
            0.0
            if active.service_started is None
            else self.engine.current_time - active.service_started
        )
        if isinstance(step, Operation):
            current = (
                step.service.mean
                if active.active_service is None
                else step.service.residual(elapsed)
            )
            return current + future
        request = active.request
        assert request is not None
        travel = self.distance(step.origin, step.destination) / self.nominal.velocity
        if request.stage is TransportStage.DROPOFF:
            return self.dropoff.residual(elapsed) + future
        if request.stage is TransportStage.LOADED:
            return travel + self.dropoff.mean + future
        if request.stage is TransportStage.PICKUP:
            return self.pickup.residual(elapsed) + travel + self.dropoff.mean + future
        return self.nominal.uninterrupted(self.distance(step.origin, step.destination)) + future

    def planning_reports(self, job_id: int | None = None):
        """ERP snapshot without assigned robot identities or sampled service end times."""
        from autonomy_at_scale.planning_integration import JobReport

        result = []
        jobs = (
            self._jobs.values()
            if job_id is None
            else (self._jobs[job_id],)
            if job_id in self._jobs
            else ()
        )
        for active in jobs:
            request = active.request
            step = active.job.route[active.step]
            tail = self.baseline(active.job.route[active.step + 1 :])
            service = (
                step.service
                if isinstance(step, Operation) and active.service_started is not None
                else None
            )
            # Handling state is physical and is only available through robot reports.
            # The latest ERP route obligation remains assigned until completion is reported.
            stage = (
                ("unassigned" if request.robot is None else "assigned") if request else "processing"
            )
            if request:
                assert isinstance(step, Leg)
                nominal = (
                    self.nominal.uninterrupted(self.distance(step.origin, step.destination)) + tail
                )
            else:
                nominal = self._nominal_remaining(active)
            result.append(
                JobReport(
                    active.job.identifier,
                    active.deadline,
                    active.job.holding,
                    active.job.weight,
                    stage,
                    request.value.identifier if request else None,
                    step.origin if isinstance(step, Leg) else None,
                    step.destination if isinstance(step, Leg) else None,
                    nominal,
                    tail,
                    self.pickup.mean,
                    self.dropoff.mean,
                    service.shape if service else None,
                    service.rate if service else None,
                    active.service_started if service else None,
                )
            )
        return tuple(result)

    def schedule_release(self, job: Job) -> None:
        self.engine._schedule(
            job.released, Precedence.EXOGENOUS_PHYSICAL, EventKind.PRODUCTION, job
        )

    def schedule_shock(self, time: float, shock: DeadlineShock) -> None:
        self.engine._schedule(time, Precedence.EXOGENOUS_PHYSICAL, EventKind.PRODUCTION, shock)

    def release(self, job: Job) -> None:
        """Immediate scripted release, or initial WIP registration with original age."""
        self.engine._require_active()
        now = self.engine.current_time
        if job.identifier <= self._last_release or (
            job.released != now and (self.engine._started or job.released > now)
        ):
            raise ValueError("job releases need increasing identities and authoritative timestamps")
        self.baseline(job.route)
        state = _Active(job, job.original_deadline, now, now)
        self._last_release = job.identifier
        self._jobs[job.identifier] = state
        self.released += 1
        self.peak_wip = max(self.peak_wip, self.wip)
        self._record(state, "release")
        self._activate(state)

    def _activate(self, active: _Active) -> None:
        active.ready_at = self.engine.current_time
        step = active.job.route[active.step]
        if isinstance(step, Leg):
            req = TransportRequest(self._next_request, active.job.identifier, active.step, step)
            self._next_request += 1
            active.request = _Request(req)
            self._requests[req.identifier] = active
            self.peak_requests = max(self.peak_requests, len(self._requests))
            self._record(active, "request")

    def assign(self, request_id: int, robot: int) -> None:
        self.engine._require_active()
        active, req = self._request(request_id, TransportStage.UNASSIGNED)
        self.engine.inspect_entity(ROBOT, robot)
        if robot in self._assigned:
            raise ValueError("robot already has an active transport assignment")
        self._assigned[robot] = req.value
        req.robot, req.stage = robot, TransportStage.ASSIGNED
        self._record(active, "assigned")

    def cancel_assignment(self, request_id: int) -> None:
        self.engine._require_active()
        active, req = self._request(request_id, TransportStage.ASSIGNED)
        assert req.robot is not None
        del self._assigned[req.robot]
        self._record(active, "assignment_cancelled")
        req.robot, req.stage = None, TransportStage.UNASSIGNED

    def reassign(self, request_id: int, robot: int) -> None:
        """Transfer an unpicked request without altering either robot's motion."""
        self.engine._require_active()
        active, request = self._request(request_id, TransportStage.ASSIGNED)
        self.engine._external_trajectory((ROBOT, robot))
        if robot in self._assigned:
            raise ValueError("replacement robot already has an assignment")
        assert request.robot is not None
        self._record(active, "assignment_cancelled")
        del self._assigned[request.robot]
        request.robot = robot
        self._assigned[robot] = request.value
        self._record(active, "assigned")

    def switch_assignment(self, robot: int, old: int, new: int) -> None:
        """Atomically substitute an unpicked request while retaining physical motion."""
        self.engine._require_active()
        old_active, old_request = self._request(old, TransportStage.ASSIGNED)
        new_active, new_request = self._request(new, TransportStage.UNASSIGNED)
        if old_request.robot != robot or self._assigned.get(robot) != old_request.value:
            raise ValueError("stale pre-pickup switch")
        self.engine._external_trajectory((ROBOT, robot))
        self._record(old_active, "assignment_cancelled")
        old_request.robot, old_request.stage = None, TransportStage.UNASSIGNED
        new_request.robot, new_request.stage = robot, TransportStage.ASSIGNED
        self._assigned[robot] = new_request.value
        self._record(new_active, "assigned")

    def _request(self, request_id: int, stage: TransportStage) -> tuple[_Active, _Request]:
        active = self._requests.get(request_id)
        if active is None or active.request is None or active.request.stage is not stage:
            raise ValueError(f"request is not in {stage.value}")
        return active, active.request

    def start_next_operation(self, station: str) -> int | None:
        """Start the earliest ready operation, breaking equal epochs by job ID."""
        eligible = self.eligible(station)
        if not eligible:
            return None
        job = min(eligible, key=lambda identifier: (self._jobs[identifier].ready_at, identifier))
        self.start_operation(job)
        return job

    def start_operation(self, job: int) -> None:
        active = self._jobs[job]
        step = active.job.route[active.step]
        if (
            not isinstance(step, Operation)
            or active.active_service is not None
            or step.station in self._stations
        ):
            raise ValueError("operation is not eligible or station is busy")
        self._start(active, "processing", step.service)
        self._stations[step.station] = job

    def start_pickup(self, request_id: int) -> None:
        active, request = self._request(request_id, TransportStage.ASSIGNED)
        self._ready_for_handling(request, request.value.leg.origin)
        self._start(active, "pickup", self.pickup)
        request.stage = TransportStage.PICKUP

    def start_dropoff(self, request_id: int) -> None:
        active, request = self._request(request_id, TransportStage.LOADED)
        self._ready_for_handling(request, request.value.leg.destination)
        self._start(active, "dropoff", self.dropoff)
        request.stage = TransportStage.DROPOFF

    def _ready_for_handling(self, request: _Request, location: str) -> None:
        assert request.robot is not None
        segment = self.engine._external_trajectory((ROBOT, request.robot))
        if segment.velocity != (0, 0):
            raise ValueError("robot must be stationary to start handling")
        facility = self.engine._facility
        if facility is not None:
            vertex = facility.robot.vertices.get(location)
            if vertex is None or vertex.role != "dock":
                raise ValueError("handling on the facility requires a dock vertex")
            if (
                dist(position_at(segment, self.engine.current_time), vertex.position)
                > WAYPOINT_TOLERANCE
            ):
                raise ValueError("robot has not reached the handling dock")

    def _check_motion(
        self,
        identity: EntityIdentity,
        segment: TrajectorySegment,
        lifecycle: RobotLifecycle,
    ) -> None:
        if identity[0] != ROBOT or identity[1] not in self._assigned:
            return
        request = self._assigned[identity[1]]
        active = self._requests[request.identifier]
        assert active.request is not None
        if lifecycle is not RobotLifecycle.EXTERNAL:
            raise SimulatorIntegrityError(
                "release the transport assignment before entering a buffer"
            )
        if active.request.stage in (TransportStage.PICKUP, TransportStage.DROPOFF):
            now = self.engine.current_time
            old = self.engine._trajectory(identity)
            if segment.velocity != (0, 0) or position_at(segment, now) != position_at(old, now):
                raise SimulatorIntegrityError("cannot move a robot during non-preemptive handling")

    def _start(self, active: _Active, phase: str, spec: ErlangService) -> None:
        self.engine._require_active()
        if active.active_service is not None:
            raise ValueError("non-preemptive service already active")
        rng = make_rng(
            self.seed, f"production.service.{phase}", (active.job.identifier, active.step)
        )
        delay = sample_erlang(rng, spec.shape, spec.rate)
        now = self.engine.current_time
        end = now + delay
        if end <= now:
            raise ValueError("unrepresentable production service time")
        self.engine._schedule(
            end,
            Precedence.OPERATIONAL_RESOURCE,
            EventKind.PRODUCTION,
            _Completion(active.job.identifier, active.step, phase),
        )
        active.active_service, active.service_end, active.service_started = phase, end, now
        self._record(active, f"{phase}_start", detail=delay)

    def _stale(self, event: Event) -> bool:
        payload = event.payload
        if not isinstance(payload, _Completion):
            return False
        active = self._jobs.get(payload.job)
        return (
            active is None
            or active.step != payload.step
            or active.active_service != payload.phase
            or active.service_end != event.time
        )

    def _complete(self, completion: _Completion) -> None:
        active = self._jobs.get(completion.job)
        if (
            active is None
            or active.step != completion.step
            or active.active_service != completion.phase
            or active.service_end != self.engine.current_time
        ):
            return
        active.active_service = active.service_end = active.service_started = None
        self._record(active, f"{completion.phase}_complete")
        if completion.phase == "processing":
            step = active.job.route[active.step]
            assert isinstance(step, Operation)
            del self._stations[step.station]
        else:
            req = active.request
            assert req is not None and req.robot is not None
            self._cut_motion(req.robot, completion.phase == "pickup")
            if self.engine._fleet is not None:
                self.engine._fleet._handling_complete(req.robot)
            if completion.phase == "pickup":
                req.stage = TransportStage.LOADED
                return
            del self._assigned[req.robot]
            del self._requests[req.value.identifier]
            active.request = None
        active.step += 1
        if active.step < len(active.job.route):
            self._activate(active)
        else:
            self._settle(active)
            self._record(active, "completion")
            self._holding += active.holding
            self._lateness += active.lateness
            self.completed += 1
            del self._jobs[active.job.identifier]

    def _shock(self, shock: DeadlineShock) -> None:
        active = self._jobs.get(shock.job_id)
        now = self.engine.current_time
        if active is None:
            self.skipped += 1
            self._emit("shock_skipped", shock.job_id)
            return
        self._settle(active)
        revised = shock.absolute
        if revised is None:
            assert shock.allowance is not None
            revised = generated_deadline(now, self._nominal_remaining(active), shock.allowance)
        deadline = min(active.deadline, revised)
        if deadline == active.deadline:
            self.skipped += 1
            self._record(active, "shock_no_change")
            return
        previous = active.deadline
        active.deadline = deadline
        self.revisions += 1
        self._record(active, "deadline_revised", detail=previous)
        self._settle(active)
        if self.information is not None:
            for channel in self.deadline_channels:
                self.information.publish(
                    *channel.key,
                    {
                        "job_id": shock.job_id,
                        "deadline": deadline,
                        "previous_deadline": previous,
                    },
                )

    def _settle(self, active: _Active) -> None:
        now = self.engine.current_time
        a, b = active.cost_time, now
        active.holding += active.job.holding * (b - a)
        active.lateness += self.economics.lateness_between(
            active.job.weight, max(a - active.deadline, 0), max(b - active.deadline, 0)
        )
        if not active.violated and now > active.deadline:
            self.violations += 1
            active.violated = True
            self._record(active, "first_deadline_violation", detail=max(a, active.deadline))
        active.cost_time = now

    def job_cost(self, job: int) -> tuple[float, float]:
        active = self._jobs[job]
        now = self.engine.current_time
        return (
            active.holding + active.job.holding * (now - active.cost_time),
            active.lateness
            + self.economics.lateness_between(
                active.job.weight,
                max(active.cost_time - active.deadline, 0),
                max(now - active.deadline, 0),
            ),
        )

    def costs(self) -> Cost:
        portions = [self.job_cost(j) for j in self._jobs]
        return Cost(
            self._holding + fsum(a for a, _ in portions),
            self._lateness + fsum(b for _, b in portions),
            self.economics.eta * fsum(fsum(pair) for pair in self.distance_by_robot().values()),
        )

    def _measure(self, robot: int, segment: TrajectorySegment, end: float) -> None:
        begin = self._cut.get(robot, segment.t0)
        distance = hypot(*segment.velocity) * (end - begin)
        self._distance.setdefault(robot, [0.0, 0.0])[int(robot in self._loaded)] += distance

    def _cut_motion(self, robot: int, loaded: bool) -> None:
        segment = self.engine._trajectory((ROBOT, robot))
        self._measure(robot, segment, self.engine.current_time)
        self._cut[robot] = self.engine.current_time
        if loaded:
            self._loaded.add(robot)
        else:
            self._loaded.remove(robot)

    def _retire_motion(
        self, identity: EntityIdentity, segment: TrajectorySegment, end: float
    ) -> None:
        if identity[0] == ROBOT:
            self._measure(identity[1], segment, end)
            self._cut.pop(identity[1], None)

    def distance_by_robot(self) -> dict[int, tuple[float, float]]:
        """Return unloaded and loaded realized metres."""
        measured = {robot: list(values) for robot, values in self._distance.items()}
        if not self.engine.finalized:
            for (kind, robot), entity in self.engine._entities.items():
                segment = entity.current_trajectory
                if kind == ROBOT and segment is not None:
                    begin = self._cut.get(robot, segment.t0)
                    elapsed = self.engine.current_time - begin
                    measured.setdefault(robot, [0.0, 0.0])[int(robot in self._loaded)] += (
                        hypot(*segment.velocity) * elapsed
                    )
        return {robot: (values[0], values[1]) for robot, values in measured.items()}

    def _dispatch(self, event: Event) -> None:
        payload = event.payload
        if isinstance(payload, Job):
            self.release(payload)
        elif isinstance(payload, DeadlineShock):
            self._shock(payload)
        elif isinstance(payload, _Completion):
            self._complete(payload)
        else:
            raise SimulatorIntegrityError("invalid production event")

    def _finalize(self) -> None:
        for active in self._jobs.values():
            self._settle(active)
            self._record(active, "unfinished")
        # Physical terminal segments have already retired.
        for robot, (unloaded, loaded) in self._distance.items():
            self._emit(
                "robot_distance",
                None,
                robot=robot,
                unloaded_distance=unloaded,
                loaded_distance=loaded,
            )
        self._emit(
            "totals",
            None,
            holding=self._holding + fsum(j.holding for j in self._jobs.values()),
            lateness=self._lateness + fsum(j.lateness for j in self._jobs.values()),
            detail=self.economics.eta * fsum(fsum(pair) for pair in self._distance.values()),
        )

    def _record(self, active: _Active, outcome: str, *, detail: float | None = None) -> None:
        req = active.request
        step = active.job.route[active.step] if active.step < len(active.job.route) else None
        self._emit(
            outcome,
            active.job.identifier,
            step=active.step,
            request=req.value.identifier if req else None,
            robot=req.robot if req else None,
            station=step.station if isinstance(step, Operation) else None,
            origin=step.origin if isinstance(step, Leg) else None,
            destination=step.destination if isinstance(step, Leg) else None,
            deadline=active.deadline,
            original_deadline=active.job.original_deadline,
            release=active.job.released,
            holding=active.holding,
            lateness=active.lateness,
            detail=detail,
            holding_rate=active.job.holding,
            lateness_weight=active.job.weight,
            queue_wait=self.engine.current_time - active.ready_at
            if outcome == "processing_start"
            else None,
        )

    def _emit(self, outcome: str, job: int | None, **fields: float | int | str | None) -> None:
        recorder = self.engine._recorder
        if recorder is None:
            return
        schema_fields = (
            "step",
            "request",
            "robot",
            "station",
            "origin",
            "destination",
            "deadline",
            "original_deadline",
            "release",
            "holding",
            "lateness",
            "detail",
            "holding_rate",
            "lateness_weight",
            "queue_wait",
            "loaded_distance",
            "unloaded_distance",
        )
        record = {
            "time": self.engine.current_time,
            "outcome": outcome,
            "job": job,
            **dict.fromkeys(schema_fields),
            **fields,
        }
        try:
            recorder.record_production(record)
        except BaseException:
            self.engine._failed = True
            with suppress(Exception):
                recorder.abort()
            raise
