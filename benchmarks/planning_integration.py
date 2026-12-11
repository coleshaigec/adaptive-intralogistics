"""Measure port projection, integrated candidate preparation and complete forecast batches."""

from __future__ import annotations

import argparse
import cProfile
import gc
import json
import pstats
import resource
from collections import Counter
from dataclasses import asdict, replace
from itertools import combinations
from math import log
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from autonomy_at_scale.des import ROBOT, DESEngine
from autonomy_at_scale.facility import build_facility
from autonomy_at_scale.information import Channel, IdealLatency, InformationTransport, MessageKind
from autonomy_at_scale.planning import Forecast, JointPlan, ResourceRules, Task
from autonomy_at_scale.planning_conflicts import substitutions
from autonomy_at_scale.planning_integration import (
    ForecastPreparation,
    JobReport,
    RobotReport,
    forecast,
    project,
)
from autonomy_at_scale.production_economics import Economics
from autonomy_at_scale.robot_execution import Control, Fleet
from autonomy_at_scale.route_catalogue import RouteCatalogue
from autonomy_at_scale.trajectory import TrajectorySegment


def stats(values):
    return dict(
        mean=mean(values),
        median=median(values),
        p95=sorted(values)[int(0.95 * (len(values) - 1))],
        max=max(values),
    )


def local_workload(facility, catalogue, rules):
    engine = DESEngine(0, 200, facility=facility)
    fleet = Fleet(
        engine,
        facility.robot,
        Control.from_facility(
            facility,
            margin=0.2,
            sensing=12,
            clearance_margin=0,
            persistent_wait=2,
        ),
    )
    source, target = "r/receiving/dock1", "r/D/dock1"
    position = facility.robot.vertices[source].position
    engine.register_entity(ROBOT, 0, TrajectorySegment(0, position, (0, 0), 200, 0))
    fleet.enlist(0)
    port = fleet.planner_port("local", robot=0)
    incumbent = catalogue.route(source, target)
    assert incumbent is not None
    port.tentative(0, incumbent.edges)
    economics = Economics(log(2) / 10, 4, 0.5)
    times = []
    statuses = Counter()
    for _ in range(100):
        start = perf_counter()
        inputs = project(port, facility, catalogue)
        options = substitutions(inputs.plan, catalogue)
        preparation = ForecastPreparation(inputs, facility, rules)
        outcomes = tuple(
            forecast(inputs, plan, economics, facility, rules, prepared=preparation)
            for plan in options
        )
        times.append(perf_counter() - start)
        statuses.update(option.status for option in outcomes)
    print(
        json.dumps(
            {
                "local_batches": 100,
                "candidates": len(options),
                "batch": stats(times),
                "status": dict(statuses),
            }
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalogue", type=Path)
    parser.add_argument("--batches", type=int, default=100)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()
    facility = build_facility()
    start = perf_counter()
    catalogue = RouteCatalogue.load(args.catalogue, facility)
    load = perf_counter() - start
    start = perf_counter()
    rules = ResourceRules.for_facility(facility, facility.physical.robot_separation)
    print(
        json.dumps(
            {
                "catalogue_load": load,
                "immutable_geometry": perf_counter() - start,
                "catalogue_bytes": catalogue.statistics["array_bytes"],
            }
        )
    )
    if args.local_only:
        local_workload(facility, catalogue, rules)
        return
    docks = tuple(d.vertex for d in facility.docks)
    origins = (*docks, *(b.exit for b in facility.buffers))
    economics = Economics(log(2) / 10, 4, 0.5)
    for size in (5, 10, 20):
        engine = DESEngine(0, 200, facility=facility)
        fleet = Fleet(
            engine,
            facility.robot,
            Control.from_facility(
                facility,
                margin=0.2,
                sensing=12,
                clearance_margin=0,
                persistent_wait=2,
            ),
        )
        bus = InformationTransport(
            engine,
            tuple(
                Channel(source, "central", stream, MessageKind.STATE, IdealLatency())
                for source, stream in (("reporter", "robots"), ("ERP", "jobs"))
            ),
            seed=570,
        )
        robots, jobs = [], []
        for i in range(size):
            place = origins[i]
            target = docks[-(i % len(docks)) - 1]
            robots.append(
                asdict(
                    RobotReport(
                        i,
                        facility.robot.vertices[place].position,
                        (0, 0),
                        None,
                        None,
                        place,
                        i,
                        i % 2 == 0,
                        False,
                    )
                )
            )
            jobs.append(
                asdict(
                    JobReport(
                        i,
                        100,
                        1,
                        2,
                        "assigned",
                        i,
                        target if i % 2 else place,
                        target,
                        120,
                        5,
                        2,
                        2,
                    )
                )
            )
        bus.publish("reporter", "central", "robots", tuple(robots))
        bus.publish("ERP", "central", "jobs", tuple(jobs))
        engine.step()
        engine.step()
        port = fleet.planner_port("central")
        orders = tuple(combinations(range(size), 2))

        def batch(measure=True, port=port, orders=orders):
            start = perf_counter()
            inputs = project(
                port,
                facility,
                catalogue,
                robot_streams=(("reporter", "robots"),),
                production_streams=(("ERP", "jobs"),),
            )
            projection = perf_counter() - start
            start = perf_counter()
            plan = JointPlan(tuple(replace(m, earliest=m.robot * 8) for m in inputs.plan.motions))
            inputs = replace(inputs, plan=plan)
            incumbent = perf_counter() - start
            start = perf_counter()
            candidates = substitutions(plan, catalogue)
            enumeration = perf_counter() - start
            start = perf_counter()
            prepared = ForecastPreparation(inputs, facility, rules)
            geometry = perf_counter() - start
            elapsed = []
            statuses = Counter()
            operations = 0
            for candidate in candidates:
                start = perf_counter()
                outcome = forecast(
                    inputs,
                    candidate,
                    economics,
                    facility,
                    rules,
                    access_order=orders,
                    prepared=prepared,
                )
                if measure:
                    elapsed.append(perf_counter() - start)
                    statuses[outcome.status] += 1
                    operations += outcome.operations
            return (
                projection,
                incumbent,
                enumeration,
                geometry,
                elapsed,
                statuses,
                operations,
                len(candidates),
            )

        def counts():
            observed = Counter(type(obj) for obj in gc.get_objects())
            return {
                obj.__name__: observed[obj]
                for obj in (Task, JointPlan, Forecast, ForecastPreparation)
            }

        gc.collect()
        initial = counts()
        peak = initial.copy()
        measure_names = ("projection", "incumbent", "enumeration", "geometry")
        measurements = {name: [] for name in measure_names}
        total, candidate_times = [], []
        statuses = Counter()
        operations = 0
        repetitions = args.batches if size == 20 else max(15, args.batches // 5)
        for i in range(repetitions):
            start = perf_counter()
            a, b, c, d, elapsed, outcomes, ops, count = batch()
            total.append(perf_counter() - start)
            for name, v in zip(measure_names, (a, b, c, d), strict=True):
                measurements[name].append(v)
            candidate_times.extend(elapsed)
            statuses.update(outcomes)
            operations += ops
            if i % 10 == 0:
                peak = {k: max(v, peak[k]) for k, v in counts().items()}
        gc.collect()
        print(
            json.dumps(
                {
                    "fleet": size,
                    "batches": repetitions,
                    "candidates_per_batch": count,
                    "evaluations": len(candidate_times),
                    "status": dict(statuses),
                    "operations": operations,
                    **{name: stats(values) for name, values in measurements.items()},
                    "candidate": stats(candidate_times),
                    "batch": stats(total),
                    "initial_objects": initial,
                    "peak_objects": peak,
                    "final_objects": counts(),
                    "peak_rss_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                }
            )
        )
        if args.profile and size == 20:
            profile = cProfile.Profile()
            for _ in range(5):
                profile.runcall(batch, False)
            with args.profile.open("w") as stream:
                pstats.Stats(profile, stream=stream).sort_stats("cumulative").print_stats(24)


if __name__ == "__main__":
    main()
