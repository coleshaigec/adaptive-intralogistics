"""Actual-facility end-to-end centralized decision batches, without plant execution."""

from __future__ import annotations

import argparse
import gc
import json
import platform
import resource
from collections import Counter
from dataclasses import asdict
from math import log
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from autonomy_at_scale.central_optimizer import Candidate, Search, optimize
from autonomy_at_scale.centralized import CentralEngine, Centralized, Configuration
from autonomy_at_scale.facility import build_facility
from autonomy_at_scale.information import IdealLatency
from autonomy_at_scale.planning_integration import JobReport, RobotReport
from autonomy_at_scale.production import Production
from autonomy_at_scale.production_economics import Economics, ErlangService, TransportEstimate
from autonomy_at_scale.robot_execution import Control, Fleet
from autonomy_at_scale.route_catalogue import RouteCatalogue


def summarize(values):
    return dict(
        mean=mean(values),
        median=median(values),
        p95=sorted(values)[int(0.95 * (len(values) - 1))],
        max=max(values),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalogue", type=Path)
    parser.add_argument("--repetitions", type=int, default=100)
    parser.add_argument("--stress", type=int, default=1000)
    args = parser.parse_args()
    facility = build_facility()
    begun = perf_counter()
    catalogue = RouteCatalogue.load(args.catalogue, facility)
    print(json.dumps({"load_seconds": perf_counter() - begun, "platform": platform.platform()}))
    docks = tuple(d.vertex for d in facility.docks)
    bases = (*docks, *(b.exit for b in facility.buffers))
    econ = Economics(log(2) / 10, 4, 0.5)
    for size in (5, 10, 20):
        engine = CentralEngine(30, facility, root_seed=570)
        fleet = Fleet(
            engine,
            facility.robot,
            Control.from_facility(
                facility,
                margin=0.2,
                sensing=12,
                clearance_margin=0,
                persistent_wait=15,
            ),
        )
        from autonomy_at_scale.des import ROBOT
        from autonomy_at_scale.trajectory import TrajectorySegment

        for i, base in enumerate(bases[:size]):
            engine.register_entity(
                ROBOT,
                i,
                TrajectorySegment(0, facility.robot.vertices[base].position, (0, 0), 30, 0),
            )
            fleet.enlist(i)
        service = ErlangService(2, 1)
        model = Production(
            engine,
            econ,
            seed=570,
            pickup=service,
            dropoff=service,
            nominal=TransportEstimate(0, 0, 1.5, 1, 2, 2),
            distances=catalogue,
        )
        controller = Centralized(
            engine,
            fleet,
            model,
            catalogue,
            Configuration(),
            latency=IdealLatency(),
            communication_seed=570,
        )
        # Publish observed-state fixtures. The actual planner reads only delivered state.
        controller.jobs.clear()
        for i, base in enumerate(bases[:size]):
            target = docks[-(i % len(docks)) - 1]
            row = RobotReport(
                i, facility.robot.vertices[base].position, (0, 0), None, None, base, i, True, False
            )
            controller.info.publish(f"robot:{i}", "central", "pose", asdict(row))
            job = JobReport(i, 100, 1, 2, "assigned", i, base, target, 120, 5, 2, 2)
            controller.info.publish(
                "ERP",
                "central",
                "operation",
                {"job": i, "reason": "release", "report": asdict(job)},
            )
        # Stop after delivered observation events at t=0, before applying physical commands.
        while len(controller.jobs) < size:
            engine.step()
        times, prep, evals, projection = [], [], [], []
        counts: Counter[str] = Counter()
        statuses: Counter[str] = Counter()
        for _ in range(args.repetitions):
            start = perf_counter()
            inputs = controller._input()
            projection.append(perf_counter() - start)
            search = optimize(inputs, catalogue, facility, controller.rules, econ)
            times.append(perf_counter() - start)
            prep.append(search.preparation_seconds)
            evals.append(search.evaluation_seconds)
            counts["candidates"] += len(search.candidates)
            counts["smith_candidates"] += sum(bool(c.gates) for c in search.candidates)
            counts["smith_selected"] += bool(search.selected.gates)
            counts["continuation"] += sum(bool(c.value.continuation) for c in search.candidates)
            counts["operations"] += sum(c.value.operations for c in search.candidates)
            statuses.update(c.value.status for c in search.candidates)
        print(
            json.dumps(
                {
                    "fleet": size,
                    "calls": len(times),
                    "total": summarize(times),
                    "preparation": summarize(prep),
                    "evaluation": summarize(evals),
                    "projection": summarize(projection),
                    "eligible": len(inputs.plan.motions),
                    "counts": dict(counts),
                    "statuses": dict(statuses),
                    "peak_rss_platform_units": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                }
            )
        )
        if size == 5 and args.stress:

            def objects():
                gc.collect()
                active = Counter(type(item) for item in gc.get_objects())
                return {cls.__name__: active[cls] for cls in (Candidate, Search)}

            initial = objects()
            peak = initial.copy()
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            start = perf_counter()
            for i in range(args.stress):
                optimize(inputs, catalogue, facility, controller.rules, econ)
                if i % 100 == 0:
                    peak = {key: max(value, peak[key]) for key, value in objects().items()}
            print(
                json.dumps(
                    {
                        "stress": args.stress,
                        "seconds": perf_counter() - start,
                        "initial": initial,
                        "peak": peak,
                        "final": objects(),
                        "rss_before": rss,
                        "rss_after": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    }
                )
            )


if __name__ == "__main__":
    main()
