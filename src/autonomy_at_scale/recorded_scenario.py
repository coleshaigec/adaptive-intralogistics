"""Reproduce the deterministic P2.1c facility recording."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from math import fsum
from pathlib import Path
from time import perf_counter
from typing import TypedDict

from autonomy_at_scale.des import (
    PEDESTRIAN,
    ROBOT,
    BufferSnapshot,
    DESEngine,
    EntityIdentity,
    EventKind,
    PhysicalEntity,
)
from autonomy_at_scale.facility import TERMINALS, build_facility
from autonomy_at_scale.facility_diagnostics import shortest_distances
from autonomy_at_scale.persistence import JSONValue, RunRecorder
from autonomy_at_scale.physical_diagnostics import DiagnosticMode
from autonomy_at_scale.trajectory import Position2D, TrajectorySegment

HORIZON = 140.0
DETAILED_TABLES = ("trajectories", "buffer_events", "contact_episodes", "passage_violations")


class ScenarioResult(TypedDict):
    time: float
    elapsed_seconds: float
    routes: dict[str, tuple[str, ...]]
    terminal: dict[EntityIdentity, tuple[PhysicalEntity, Position2D | None]]
    buffers: dict[str, BufferSnapshot]
    execution: dict[str, int]
    lifecycle: dict[str, int]
    diagnostics: dict[str, int | float]
    peak_pending_rows: dict[str, int]
    expected_stress: tuple[float, float] | None
    file_sizes: dict[str, int]


def run_scenario(
    output: Path,
    *,
    stress: bool = False,
    mode: DiagnosticMode = DiagnosticMode.RECORD,
    enabled_tables: tuple[str, ...] = DETAILED_TABLES,
    row_buffer_limit: int = 8192,
) -> ScenarioResult:
    """Run the fixed nominal or midpoint-contact script into a fresh directory."""
    mode = DiagnosticMode(mode)
    facility = build_facility()
    graph = facility.robot
    pedestrian = facility.pedestrian
    buffer = next(item for item in facility.buffers if item.identifier == "B1")
    receiving = next(dock.vertex for dock in facility.docks if dock.terminal == TERMINALS[0])
    entrance = shortest_distances(graph).route(receiving, buffer.entrance)
    pedestrian_paths = shortest_distances(pedestrian)
    staff = pedestrian_paths.route("p/receiving", "p/staff_entrance")
    finishing = pedestrian_paths.route("p/staff_entrance", "p/D")
    if entrance is None or staff is None or finishing is None:
        raise ValueError("required facility route is missing")
    crossing = next(
        edge
        for edge in graph.edges
        if edge.identifier in facility.exposed_edges
        and edge.source.startswith("r/21,80/out/21,97/")
    )
    (continuation,) = (edge for edge in graph.edges if edge.source == crossing.destination)
    speed = facility.physical.robot_speed
    late_start = HORIZON - (crossing.length + continuation.length / 2) / speed
    entry_time = 11 + fsum(edge.length for edge in entrance.edges) / speed
    routes = {
        "robot_1": tuple(edge.identifier for edge in entrance.edges),
        "robot_2": (crossing.identifier, continuation.identifier),
        "pedestrian_0": tuple(edge.identifier for edge in staff.edges),
        "pedestrian_1": tuple(edge.identifier for edge in finishing.edges),
    }
    script = "p2.1c-stress-v1" if stress else "p2.1c-nominal-v1"
    route_config: dict[str, JSONValue] = {name: list(edges) for name, edges in routes.items()}
    configuration: dict[str, JSONValue] = {
        "script": script,
        "diagnostic_mode": mode.value,
        "routes": route_config,
    }
    recorder = RunRecorder(
        output,
        run_id=script,
        root_seed=0,
        facility_id="accepted-me570-p1.4b",
        configuration=configuration,
        simulation_start=0,
        intended_end=HORIZON,
        enabled_tables=enabled_tables,
        facility=facility,
        row_buffer_limit=row_buffer_limit,
    )
    engine = DESEngine(0, HORIZON, facility=facility, recorder=recorder, diagnostic_mode=mode)
    robot_ids = [1, 2, 3]
    expected_stress = None
    elapsed = perf_counter()
    try:
        engine.register_entity(ROBOT, 1, _stationary(graph.vertices[receiving].position, 10.25))
        engine.register_entity(ROBOT, 2, _stationary(graph.vertices[crossing.source].position))
        engine.register_parked_robot(3, buffer.identifier)
        engine.register_entity(
            PEDESTRIAN, 0, _stationary(pedestrian.vertices[staff.source].position)
        )
        if stress:
            first = entrance.edges[0]
            ax, ay = graph.vertices[first.source].position
            bx, by = graph.vertices[first.destination].position
            engine.register_entity(ROBOT, 4, _stationary(((ax + bx) / 2, (ay + by) / 2)))
            robot_ids.append(4)
            midpoint = first.length / (2 * speed)
            half_contact = facility.physical.robot_separation / speed
            expected_stress = (10 + midpoint - half_contact, 10 + midpoint + half_contact)
        engine.schedule_buffer_exit(2, 3, buffer.identifier, 3)
        engine.schedule_wait(5, ROBOT, 3, buffer.exit, HORIZON - 5)
        engine.schedule_route(10, ROBOT, 1, routes["robot_1"])
        engine.schedule_buffer_entry(entry_time, 1, buffer.identifier, 2)
        engine.schedule_route(late_start, ROBOT, 2, routes["robot_2"])
        engine.schedule_route(40, PEDESTRIAN, 0, routes["pedestrian_0"])
        engine.schedule_pedestrian_spawn(
            45, pedestrian.vertices[finishing.source].position, (0, 0), 90
        )
        while (event := engine.step()) is not None:
            if event.kind == EventKind.PEDESTRIAN_SPAWN:
                engine.schedule_route(45, PEDESTRIAN, 1, routes["pedestrian_1"])
                engine.schedule_pedestrian_despawn(50, 1)
    except BaseException:
        recorder.abort()
        raise
    elapsed = perf_counter() - elapsed
    terminal = {}
    for kind, identifiers in ((ROBOT, robot_ids), (PEDESTRIAN, [0])):
        for identifier in identifiers:
            state = engine.inspect_entity(kind, identifier)
            terminal[(kind, identifier)] = (
                state,
                engine.position_of(kind, identifier) if state.current_trajectory else None,
            )
    return {
        "time": engine.current_time,
        "elapsed_seconds": elapsed,
        "routes": routes,
        "terminal": terminal,
        "buffers": {b.identifier: engine.inspect_buffer(b.identifier) for b in facility.buffers},
        "execution": asdict(engine.counters),
        "lifecycle": asdict(engine.lifecycle_counters),
        "diagnostics": asdict(engine.diagnostic_summary),
        "peak_pending_rows": recorder.peak_pending_rows,
        "expected_stress": expected_stress,
        "file_sizes": {p.name: p.stat().st_size for p in sorted(output.iterdir())},
    }


def _stationary(position: Position2D, end: float = HORIZON) -> TrajectorySegment:
    return TrajectorySegment(0, position, (0, 0), end, 0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stress", action="store_true")
    parser.add_argument("--mode", choices=tuple(DiagnosticMode), default=DiagnosticMode.RECORD)
    parser.add_argument("--table", action="append", choices=DETAILED_TABLES)
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--row-buffer-limit", type=int, default=8192)
    args = parser.parse_args()
    if args.metadata_only and args.table:
        parser.error("--metadata-only cannot be combined with --table")
    result = run_scenario(
        args.output,
        stress=args.stress,
        mode=DiagnosticMode(args.mode),
        enabled_tables=() if args.metadata_only else tuple(args.table or DETAILED_TABLES),
        row_buffer_limit=args.row_buffer_limit,
    )
    print(
        json.dumps(
            {key: value for key, value in result.items() if key not in ("terminal", "buffers")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
