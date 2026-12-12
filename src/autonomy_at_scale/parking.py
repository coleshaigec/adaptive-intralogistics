"""Common parking execution over the existing DES buffer operations."""

from __future__ import annotations

from collections import Counter
from math import dist, inf, isfinite, nextafter
from typing import TYPE_CHECKING

from autonomy_at_scale.des import ROBOT, BufferAction, BufferStatus, RobotLifecycle
from autonomy_at_scale.random_streams import make_rng
from autonomy_at_scale.robot_execution import Movement
from autonomy_at_scale.stochastic import sample_erlang

if TYPE_CHECKING:
    from autonomy_at_scale.facility import Facility
    from autonomy_at_scale.production_economics import ErlangService
    from autonomy_at_scale.robot_execution import Fleet
    from autonomy_at_scale.route_catalogue import RouteCatalogue


def initial_parking(facility: Facility, count: int) -> tuple[str, ...]:
    """Allocate by slot layer and stable buffer identifier before registering any robot."""
    buffers = sorted(facility.buffers, key=lambda buffer: buffer.identifier)
    slots = [
        buffer.identifier
        for layer in range(max((buffer.capacity for buffer in buffers), default=0))
        for buffer in buffers
        if buffer.capacity > layer
    ]
    if not 0 <= count <= len(slots):
        raise ValueError("fleet exceeds configured logical parking capacity")
    return tuple(slots[:count])


class Parking:
    """Trusted execution mechanism with one provisional capacity claim per robot."""

    def __init__(
        self,
        fleet: Fleet,
        catalogue: RouteCatalogue,
        facility: Facility,
        *,
        entry: ErlangService,
        exit: ErlangService,
        seed: int,
    ) -> None:
        self.fleet, self.catalogue, self.engine = fleet, catalogue, fleet.engine
        self.buffers = {buffer.identifier: buffer for buffer in facility.buffers}
        self.entry, self.exit, self.seed = entry, exit, seed
        self.claims: dict[int, str] = {}
        self.pending: set[int] = set()
        self.retry: set[int] = set()
        self.waiting: set[int] = set()
        self._draws: Counter[tuple[int, str]] = Counter()

    def _duration(self, robot: int, role: str, spec: ErlangService) -> float:
        key = robot, role
        self._draws[key] += 1
        rng = make_rng(self.seed, "parking.service", (robot, int(role == "exit"), self._draws[key]))
        return sample_erlang(rng, spec.shape, spec.rate)

    def withdraw(self, robot: int) -> None:
        if robot not in self.pending:
            self.claims.pop(robot, None)
        self.waiting.discard(robot)

    def leave(self, robot: int) -> None:
        entity = self.engine.inspect_entity(ROBOT, robot)
        name = entity.buffer_id
        if (
            entity.lifecycle is RobotLifecycle.PARKED
            and name is not None
            and robot not in self.pending
            and self.engine.inspect_buffer(name).exiting is None
        ):
            self.pending.add(robot)
            self.engine.schedule_buffer_exit(
                self.engine.current_time, robot, name, self._duration(robot, "exit", self.exit)
            )

    def seek(self, robot: int) -> None:
        if robot in self.pending or robot in self.fleet.commitments or robot in self.fleet.blocked:
            return
        status = self.fleet.status(robot)
        if status.position is None:
            return
        graph = self.fleet.graph
        source = next(
            (
                name
                for name, vertex in graph.vertices.items()
                if dist(vertex.position, status.position) <= 1e-9
            ),
            None,
        )
        if source is None:
            return
        claimed = self.claims.get(robot)
        if claimed is None:
            reserved = Counter(self.claims.values())
            choices = (
                (self.catalogue.distance(source, buffer.entrance), name)
                for name, buffer in self.buffers.items()
                if self.engine.inspect_buffer(name).used_capacity + reserved[name] < buffer.capacity
            )
            distance, claimed = min(choices, default=(float("inf"), ""))
            if not isfinite(distance):
                self.waiting.add(robot)
                return
            self.claims[robot] = claimed
        self.waiting.discard(robot)
        buffer = self.buffers[claimed]
        if source == buffer.entrance:
            if self.engine.inspect_buffer(claimed).entering is None:
                self.pending.add(robot)
                self.engine.schedule_buffer_entry(
                    self.engine.current_time,
                    robot,
                    claimed,
                    self._duration(robot, "entry", self.entry),
                )
            return
        route = self.catalogue.route(source, buffer.entrance)
        if route is not None and route.edges:
            self.fleet.tentative(robot, route.edges)
            self.fleet.submit(robot, Movement(route.edges[0], parking=True))

    def observe_buffer_event(self) -> None:
        outcome = self.engine.last_buffer_outcome
        if outcome is None:
            return
        robot = outcome.robot_id
        if outcome.status is BufferStatus.ADMITTED and outcome.action is BufferAction.ENTRY:
            self.claims.pop(robot, None)
        if outcome.status is BufferStatus.BLOCKED:
            self.retry.add(robot)
        else:
            self.retry.discard(robot)
        # Pending requests guard the same-epoch interval before DES dispatch.
        self.pending.discard(robot)

    def retry_clear_exits(self) -> None:
        for robot in sorted(self.retry):
            entity = self.engine.inspect_entity(ROBOT, robot)
            name = entity.buffer_id
            if name is None:
                continue
            point = self.fleet.graph.vertices[self.buffers[name].exit].position
            if self.engine._portal_available(point) and self.fleet._portal_clear(point):
                epoch = nextafter(self.engine.current_time, inf)
                if epoch > self.engine.horizon:
                    continue
                self.engine.schedule_emergence_retry(epoch, robot, name)
                self.retry.discard(robot)
