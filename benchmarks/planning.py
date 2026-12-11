"""P3.2 actual-facility controlled route-substitution benchmark."""

from __future__ import annotations

import argparse
import gc
import json
import platform
import resource
import statistics
import sys
import tracemalloc
from collections import Counter
from math import log
from pathlib import Path
from time import perf_counter

from autonomy_at_scale.facility import build_facility
from autonomy_at_scale.planning import (
    Completion,
    Forecast,
    JointPlan,
    Motion,
    Obligation,
    Origin,
    ResourceRules,
    Task,
    evaluate_joint,
)
from autonomy_at_scale.planning_conflicts import ConflictIndex, ConflictPreparation
from autonomy_at_scale.production_economics import Economics
from autonomy_at_scale.route_catalogue import RouteCatalogue


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalogue", type=Path)
    parser.add_argument("--repetitions", type=int, default=100)
    parser.add_argument("--stress", type=int, default=10_000)
    args = parser.parse_args()
    facility = build_facility()
    start = perf_counter()
    catalogue = RouteCatalogue.load(args.catalogue, facility)
    loading = perf_counter() - start
    start = perf_counter()
    rules = ResourceRules.for_facility(facility, facility.physical.robot_separation)
    conflict_index = ConflictIndex(rules)
    geometry = perf_counter() - start
    docks = tuple(d.vertex for d in facility.docks)
    origins = (*docks, *(b.exit for b in facility.buffers))
    economics = Economics(log(2) / 10, 4, 0.5)
    report = {
        "python": sys.version,
        "platform": platform.platform(),
        "catalogue": catalogue.statistics,
        "bytes_disk": args.catalogue.stat().st_size,
        "load_seconds": loading,
        "geometry_seconds": geometry,
    }
    print(json.dumps(report))
    for size in (5, 10, 20):
        start = perf_counter()
        alternatives = [
            catalogue.candidates(origins[i], docks[-(i % len(docks)) - 1]) for i in range(size)
        ]
        plan = JointPlan(
            tuple(
                Motion(i, Origin(routes[0].nodes[0]), routes[0], 1.5, i * 8, 4)
                for i, routes in enumerate(alternatives)
            )
        )
        jobs = tuple(
            Completion(Obligation(i, 100, 1, 2, 0), ((f"{i}:terminal", 5),)) for i in range(size)
        )
        candidates = [plan]
        for robot, routes in enumerate(alternatives):
            candidates.extend(plan.substitute(robot, route) for route in routes[1:])
        # Fixture-defined robot-ID order for each pair of conflicting sweeps.
        precedence = tuple((a, b) for a in range(size) for b in range(a + 1, size))
        geometry_start = perf_counter()
        prepared = ConflictPreparation(conflict_index, plan)
        incumbent_geometry = perf_counter() - geometry_start
        specific_start = perf_counter()
        prepared_orders = [prepared.order(candidate, precedence) for candidate in candidates]
        specific = perf_counter() - specific_start
        orders = [order for order, _ in prepared_orders]
        init = perf_counter() - start
        times = []
        status: Counter[str] = Counter()
        operations = 0
        first = []
        for i in range(max(args.repetitions, len(candidates))):
            candidate = candidates[i % len(candidates)]
            start = perf_counter()
            forecast = evaluate_joint(
                0,
                economics,
                candidate,
                jobs,
                horizon=120,
                delays={},
                rules=rules,
                order=orders[i % len(candidates)],
            )
            times.append(perf_counter() - start)
            status[forecast.status] += 1
            operations += forecast.operations
            if i < len(candidates):
                first.append(
                    {
                        "candidate": i,
                        "routes": [motion.route.identifier for motion in candidate.motions],
                        "status": forecast.status,
                        "detail": forecast.detail,
                        "objective": forecast.objective,
                        "completions": forecast.completions,
                        "cost": [forecast.holding, forecast.lateness, forecast.motion],
                    }
                )
        print(
            json.dumps(
                {
                    "fleet": size,
                    "init_seconds": init,
                    "incumbent_geometry_seconds": incumbent_geometry,
                    "candidate_constraints_seconds": specific,
                    "rebuilt_robot_pairs": sum(count for _, count in prepared_orders),
                    "evaluations": len(times),
                    "mean": statistics.mean(times),
                    "median": statistics.median(times),
                    "p95": sorted(times)[int(0.95 * (len(times) - 1))],
                    "max": max(times),
                    "status": dict(status),
                    "propagations_returned": operations,
                    "incumbent_encounters": sum(len(m.route.encounters) for m in plan.motions),
                    "candidates": first if size == 5 else len(first),
                    "peak_rss_platform_units": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                }
            )
        )
        if size == 5 and args.stress:

            def counts() -> dict[str, int]:
                objects = Counter(type(obj) for obj in gc.get_objects())
                return {kind.__name__: objects[kind] for kind in (Forecast, JointPlan, Task)}

            start = perf_counter()
            gc.collect()
            initial = counts()
            peak_counts = initial.copy()
            rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            for i in range(args.stress):
                evaluate_joint(
                    0, economics, plan, jobs, horizon=120, delays={}, rules=rules, order=orders[0]
                )
                if (i + 1) % 1000 == 0:
                    peak_counts = {
                        name: max(value, peak_counts[name]) for name, value in counts().items()
                    }
            gc.collect()
            final = counts()
            elapsed = perf_counter() - start
            tracemalloc.start()
            for _ in range(20):
                evaluate_joint(
                    0, economics, plan, jobs, horizon=120, delays={}, rules=rules, order=orders[0]
                )
            retained, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            print(
                json.dumps(
                    {
                        "stress": args.stress,
                        "elapsed_seconds": elapsed,
                        "initial_objects": initial,
                        "peak_sampled_objects": peak_counts,
                        "final_objects": final,
                        "initial_rss_high_water": rss_before,
                        "final_rss_high_water": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        "allocation_sample": 20,
                        "retained_python_bytes": retained,
                        "peak_python_bytes": peak,
                    }
                )
            )


if __name__ == "__main__":
    main()
