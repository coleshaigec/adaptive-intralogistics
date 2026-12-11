"""Reproduce synthetic pedestrian characterization and export offline evidence."""

from __future__ import annotations

import argparse
import json
import resource
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from math import fsum, hypot
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from autonomy_at_scale.des import PEDESTRIAN, ROBOT
from autonomy_at_scale.facility import Facility, build_facility
from autonomy_at_scale.pedestrian_execution import PedestrianEngine
from autonomy_at_scale.pedestrian_exposure import Interval, merge_intervals, segment_exposure
from autonomy_at_scale.pedestrian_trips import (
    DEFAULT_TIMETABLE,
    DESTINATIONS,
    Candidate,
    PedestrianTrips,
    Regime,
    Workforce,
)
from autonomy_at_scale.persistence import RunRecorder
from autonomy_at_scale.physical_diagnostics import DiagnosticMode
from autonomy_at_scale.trajectory import TrajectorySegment

type Rows = list[dict[str, Any]]


class _MeasuredEngine(PedestrianEngine):
    """Attribute local monitor work to rejected boundaries in the short comparison."""

    rejected_pair_queries = 0
    rejected_elapsed_intervals = 0
    _elapsed_queries = 0
    _elapsed_interval = 0

    def _observe_elapsed(self, end: float) -> None:
        before = self.diagnostic_summary
        super()._observe_elapsed(end)
        after = self.diagnostic_summary
        self._elapsed_queries = after.diagnostic_pair_queries - before.diagnostic_pair_queries
        self._elapsed_interval = (
            after.diagnostic_intervals_checked - before.diagnostic_intervals_checked
        )

    def _candidate(self, candidate: Candidate) -> None:
        before = self.candidates_rejected
        super()._candidate(candidate)
        if self._monitor is not None and self.candidates_rejected != before:
            # The unchanged external state also receives the normal post-dispatch point check.
            present = Counter(
                kind
                for (kind, _), entity in self._entities.items()
                if entity.current_trajectory is not None
            )
            robots, pedestrians = present[ROBOT], present[PEDESTRIAN]
            self.rejected_pair_queries += (
                self._elapsed_queries + robots * (robots - 1) // 2 + robots * pedestrians
            )
            self.rejected_elapsed_intervals += self._elapsed_interval


def script_robots(engine: PedestrianEngine, facility: Facility, *, mixed: bool) -> None:
    if mixed:
        edge = next(
            edge
            for edge in facility.robot.edges
            if edge.identifier in facility.exposed_edges and "lower_spine" in edge.identifier
        )
        point = facility.robot.vertices[edge.source].position
        engine.register_entity(ROBOT, 0, TrajectorySegment(0, point, (0, 0), engine.horizon, 0))
        engine.schedule_route(32.5, ROBOT, 0, (edge.identifier,))
    else:
        for i in range(3):
            initial = (4, 23 + i)
            engine.register_entity(
                ROBOT, i, TrajectorySegment(0, initial, (0, 0), engine.horizon, 0)
            )
            for first in (100.0, 3000.0, 10000.0, 25000.0):
                engine.schedule_motion_change(first + i, ROBOT, i, (0, 1), first + i + 4)
                engine.schedule_motion_change(first + i + 2, ROBOT, i, (0, -1), first + i + 5)


def run_recorded(
    path: Path,
    seed: int,
    *,
    robots: bool = False,
    mixed: bool = False,
    mode: DiagnosticMode = DiagnosticMode.OFF,
) -> dict[str, Any]:
    facility = build_facility()
    horizon = 180 if mixed else 28800
    tables = ["trajectories", "buffer_events", "workforce"]
    if mode is not DiagnosticMode.OFF:
        tables += ["contact_episodes", "passage_violations"]
    recorder = RunRecorder(
        path,
        run_id=path.name,
        root_seed=seed,
        facility_id="accepted-me570-p1.4b",
        configuration={
            "workforce": 48,
            "diagnostic_mode": mode.value,
            "mixed": mixed,
            "scripted_robots": robots or mixed,
            "model": "P2.3b defaults",
        },
        simulation_start=0,
        intended_end=horizon,
        facility=facility,
        enabled_tables=tables,
    )
    engine_type = _MeasuredEngine if mixed else PedestrianEngine
    engine = engine_type(horizon, facility, root_seed=seed, diagnostic_mode=mode, recorder=recorder)
    workforce = Workforce()
    try:
        begin = perf_counter()
        engine.attach_workforce(PedestrianTrips(facility), workforce)
        if robots or mixed:
            script_robots(engine, facility, mixed=mixed)
        engine.run()
    except BaseException:
        recorder.abort()
        raise
    elapsed = perf_counter() - begin
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "root_seed": seed,
        "seconds": elapsed,
        "clock": engine.current_time,
        "process_peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
        **asdict(engine.counters),
        **asdict(engine.lifecycle_counters),
        "candidate_events": engine.candidates_processed,
        "rejected": engine.candidates_rejected,
        "accepted": engine.candidates_processed - engine.candidates_rejected,
        "pedestrian_installations": engine.pedestrian_installations,
        "peak_behavioral_state": engine.peak_behavioral_state,
        "terminal_pedestrian_ids": sorted(engine._pedestrians),
        "workforce_active_trip_ids": sorted(workforce.active),
        "final_counts": dict(workforce.counts),
        "walking_speed_samples": engine.walking_speed_summary,
        "behavior_events": dict(engine.behavior_counts),
        "diagnostics": asdict(engine.diagnostic_summary),
        "rejected_pair_queries": getattr(engine, "rejected_pair_queries", 0),
        "rejected_elapsed_intervals": getattr(engine, "rejected_elapsed_intervals", 0),
        "artifact_sizes": {p.name: p.stat().st_size for p in sorted(path.iterdir())},
    }


def read_rows(path: Path, name: str) -> Rows:
    return pq.read_table(path / f"{name}.parquet").to_pylist()


def _stats(samples: list[float]) -> dict[str, int | float]:
    if not samples:
        return {"count": 0}
    return {
        "count": len(samples),
        "mean": float(np.mean(samples)),
        "min": min(samples),
        "median": float(np.median(samples)),
        "p90": float(np.quantile(samples, 0.9)),
        "max": max(samples),
    }


def _crossing_intervals(facility: Facility, rows: Rows) -> dict[str, list[Interval]]:
    edges = {
        e.identifier: e for e in facility.robot.edges if e.identifier in facility.exposed_edges
    }
    graph = facility.robot
    result = {}
    for crossing in facility.crossings:
        centrelines = {
            tuple(
                sorted(
                    (
                        graph.vertices[edges[e].source].position,
                        graph.vertices[edges[e].destination].position,
                    )
                )
            )
            for e in crossing.robot_edges
            if e in edges
        }
        intervals = []
        for row in rows:
            motion = TrajectorySegment(
                row["t_start"],
                (row["x0"], row["y0"]),
                (row["vx"], row["vy"]),
                row["t_end"],
                row["generation"],
            )
            for first, last in sorted(centrelines):
                intervals.extend(
                    segment_exposure(motion, first, last, facility.physical.pedestrian_separation)
                )
        result[crossing.identifier] = merge_intervals(intervals)
    return result


def summarize(path: Path, execution: dict[str, Any], *, plots: bool = False) -> dict[str, Any]:
    facility = build_facility()
    model = PedestrianTrips(facility)
    horizon = execution["clock"]
    workforce = read_rows(path, "workforce")
    trajectories = [
        row for row in read_rows(path, "trajectories") if row["entity_kind"] == PEDESTRIAN
    ]
    assert len(trajectories) == execution["pedestrian_installations"]
    assert len({(r["entity_id"], r["generation"]) for r in trajectories}) == len(trajectories)
    assert all(r["t_end"] <= horizon for r in trajectories)
    assert all(sum(r[name] for name in DESTINATIONS) + r["active"] == 48 for r in workforce)
    starts = {r["trip_id"]: r for r in workforce if r["observation"] == "initiation"}
    completions = [r for r in workforce if r["observation"] == "completion"]
    assert len({row["trip_id"] for row in completions}) == len(completions)
    assert all(r["time"] < 28800 for r in starts.values())
    completed_ids = {r["trip_id"] for r in completions}
    assert set(starts) - completed_ids == set(execution["workforce_active_trip_ids"])
    assert {r["pedestrian_id"] for i, r in starts.items() if i not in completed_ids} == set(
        execution["terminal_pedestrian_ids"]
    )
    # Verify each ledger transition against the corresponding before-state row.
    for previous, current in zip(workforce, workforce[1:], strict=False):
        changes = {name: current[name] - previous[name] for name in DESTINATIONS}
        if current["observation"] == "initiation":
            assert (
                changes.pop(current["origin"]) == -1 and current["active"] == previous["active"] + 1
            )
        elif current["observation"] == "completion":
            assert (
                changes.pop(current["destination"]) == 1
                and current["active"] == previous["active"] - 1
            )
        assert all(value == 0 for value in changes.values())
    assert workforce[-1]["time"] == horizon and workforce[-1]["observation"] == "horizon"
    assert (path / "COMPLETE.json").is_file()

    durations = [r["time"] - starts[r["trip_id"]]["time"] for r in completions]
    distances = [model.routes[r["origin"], r["destination"]].distance for r in starts.values()]
    completed_distances = [
        model.routes[r["origin"], r["destination"]].distance for r in completions
    ]
    censored = [horizon - r["time"] for i, r in starts.items() if i not in completed_ids]
    censored_distances = [
        model.routes[r["origin"], r["destination"]].distance
        for i, r in starts.items()
        if i not in completed_ids
    ]
    by_pedestrian: dict[int, Rows] = defaultdict(list)
    for row in trajectories:
        by_pedestrian[row["entity_id"]].append(row)
    walking_seconds = paused_seconds = travelled = 0.0
    complete_pauses = []
    censored_pauses = []
    for segments in by_pedestrian.values():
        segments.sort(key=lambda row: row["generation"])
        for i, segment in enumerate(segments):
            time = segment["t_end"] - segment["t_start"]
            speed = hypot(segment["vx"], segment["vy"])
            if speed:
                walking_seconds += time
                travelled += speed * time
            else:
                paused_seconds += time
                (complete_pauses if i + 1 < len(segments) else censored_pauses).append(time)
    exposures = _crossing_intervals(facility, trajectories)
    crossing_stats = {}
    windows = [(a, min(b, horizon), regime) for a, b, regime in DEFAULT_TIMETABLE if a < horizon]
    groups = {
        "ordinary": {Regime.ORDINARY},
        "outbound": {Regime.COFFEE_OUT, Regime.LUNCH_OUT},
        "return": {Regime.RETURN},
        "break": {Regime.COFFEE, Regime.LUNCH},
    }
    for name, intervals in exposures.items():
        pieces = [end - start for start, end in intervals]
        by_window = [
            {
                "start": a,
                "end": b,
                "regime": regime,
                "exposed_seconds": fsum(max(0, min(hi, b) - max(lo, a)) for lo, hi in intervals),
            }
            for a, b, regime in windows
        ]
        fractions = {}
        for group, regimes in groups.items():
            selected = [row for row in by_window if row["regime"] in regimes]
            duration = fsum(row["end"] - row["start"] for row in selected)
            fractions[group] = (
                fsum(row["exposed_seconds"] for row in selected) / duration if duration else None
            )
        duration = fsum(pieces)
        crossing_stats[name] = {
            "episode_duration": _stats(pieces),
            "exposed_seconds": duration,
            "fraction": duration / horizon,
            "phase_fractions": fractions,
            "windows": by_window,
            "intervals": intervals,
        }
    recovery = {}
    for _, end, regime in windows:
        if regime is Regime.RETURN:
            recovery[str(end)] = {
                str(minutes): next(
                    row["break_room"]
                    for row in reversed(workforce)
                    if row["time"] <= end + 60 * minutes
                )
                for minutes in (2, 5, 10)
                if end + 60 * minutes <= horizon
            }
    break_windows = []
    for start, end, regime in windows:
        if regime not in (Regime.COFFEE, Regime.LUNCH, Regime.RETURN):
            continue
        before = next(row["break_room"] for row in reversed(workforce) if row["time"] <= start)
        subsequent = [
            (row["time"], row["break_room"]) for row in workforce if start < row["time"] < end
        ]
        points = [(start, before), *subsequent]
        weighted = fsum(
            (b[0] - a[0]) * a[1] for a, b in zip(points, [*points[1:], (end, 0)], strict=True)
        )
        break_windows.append(
            {
                "start": start,
                "end": end,
                "regime": regime,
                "initial": before,
                "final_before_boundary": points[-1][1],
                "peak": max(count for _, count in points),
                "mean": weighted / (end - start),
            }
        )
    category = Counter(
        model.schedule.parameters_at(r["time"]).value
        if r["time"] < model.schedule.end
        else "exact horizon"
        for r in completions
    )
    if plots:
        _plots(path.parent, workforce, exposures, durations, windows)
    return {
        **execution,
        "conservation_verified": True,
        "trajectory_rows": len(trajectories),
        "candidate_efficiency": execution["accepted"] / execution["candidate_events"],
        "initiations_by_regime": Counter(
            model.schedule.parameters_at(r["time"]).value for r in starts.values()
        ),
        "completions_by_regime": category,
        "break_recovery": recovery,
        "break_room_windows": break_windows,
        "active_time_weighted": fsum(
            (b["time"] - a["time"]) * a["active"]
            for a, b in zip(workforce, workforce[1:], strict=False)
        )
        / horizon,
        "trip_duration": _stats(durations),
        "route_distance": _stats(completed_distances),
        "accepted_route_distance": _stats(distances),
        "censored_route_distance": _stats(censored_distances),
        "censored_elapsed": _stats(censored),
        "walking_seconds": walking_seconds,
        "paused_seconds": paused_seconds,
        "time_weighted_speed": travelled / walking_seconds,
        "completed_pauses": _stats(complete_pauses),
        "censored_pauses": _stats(censored_pauses),
        "crossings": crossing_stats,
    }


def _plots(output: Path, workforce: Rows, exposures, durations, windows) -> None:
    def axes():
        figure = Figure(figsize=(10, 4.2), layout="constrained")
        FigureCanvasAgg(figure)
        return figure, figure.subplots()

    times = [row["time"] / 3600 for row in workforce]
    figure, ax = axes()
    colors = {
        Regime.ARRIVAL: "#dce3f0",
        Regime.DEPARTURE: "#dce3f0",
        Regime.COFFEE_OUT: "#ffd7aa",
        Regime.LUNCH_OUT: "#ffd7aa",
        Regime.COFFEE: "#f8edab",
        Regime.LUNCH: "#f8edab",
        Regime.RETURN: "#cedfc4",
    }
    labels = {
        Regime.ARRIVAL: "Shift movement",
        Regime.DEPARTURE: "Shift movement",
        Regime.COFFEE_OUT: "Outbound",
        Regime.LUNCH_OUT: "Outbound",
        Regime.COFFEE: "Break",
        Regime.LUNCH: "Break",
        Regime.RETURN: "Return",
    }
    shown = set()
    for a, b, regime in windows:
        if regime in colors:
            label = labels[regime]
            ax.axvspan(
                a / 3600,
                b / 3600,
                color=colors[regime],
                label=label if label not in shown else None,
            )
            shown.add(label)
    ax.step(times, [row["active"] for row in workforce], where="post", color="#263a5f")
    ax.set(xlim=(0, 8), xlabel="Hours since 07:00", ylabel="Active pedestrians")
    ax.legend(ncol=4, fontsize=8)
    figure.savefig(output / "active.png", dpi=170)

    figure, ax = axes()
    for name in DESTINATIONS:
        ax.step(times, [row[name] for row in workforce], where="post", label=name)
    ax.set(xlim=(0, 8), xlabel="Hours since 07:00", ylabel="Workers at destination")
    ax.legend(ncol=4, fontsize=8)
    figure.savefig(output / "locations.png", dpi=170)

    figure, ax = axes()
    for i, intervals in enumerate(exposures.values()):
        ax.broken_barh(
            [(a / 3600, (b - a) / 3600) for a, b in intervals],
            (i - 0.35, 0.7),
            facecolors="#356980",
        )
    ax.set(
        yticks=list(range(len(exposures))),
        yticklabels=list(exposures),
        xlim=(0, 8),
        xlabel="Hours since 07:00",
        ylabel="Crossing",
    )
    figure.savefig(output / "crossings.png", dpi=170)

    figure, ax = axes()
    ax.hist(durations, bins=25, color="#356980", edgecolor="white")
    ax.set(xlabel="Completed trip duration (s)", ylabel="Trips")
    figure.savefig(output / "durations.png", dpi=170)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    result = {}
    for seed, robots in ((570, False), (570, True), (571, False), (572, False)):
        name = f"seed-{seed}" + ("-robots" if robots else "")
        path = args.output / name
        result[name] = summarize(
            path, run_recorded(path, seed, robots=robots), plots=seed == 570 and not robots
        )
        print(name, result[name]["accepted"], result[name]["rejected"], flush=True)
    first, second = (args.output / name for name in ("seed-570", "seed-570-robots"))
    assert read_rows(first, "workforce") == read_rows(second, "workforce")
    assert [r for r in read_rows(first, "trajectories") if r["entity_kind"] == PEDESTRIAN] == [
        r for r in read_rows(second, "trajectories") if r["entity_kind"] == PEDESTRIAN
    ]
    for mode in (DiagnosticMode.OFF, DiagnosticMode.RECORD):
        name = f"mixed-{mode.value}"
        result[name] = run_recorded(args.output / name, 570, mixed=True, mode=mode)
    for table in ("trajectories", "workforce"):
        assert read_rows(args.output / "mixed-off", table) == read_rows(
            args.output / "mixed-record", table
        )
    (args.output / "characterization.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
