"""Decision-path fixture with actual-facility geometry and delivered intentions."""

from __future__ import annotations

import argparse
import json
import resource
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from centralized import summarize

from autonomy_at_scale.central_optimizer import optimize
from autonomy_at_scale.centralized import CentralEngine, Configuration
from autonomy_at_scale.decentralized import Decentralized
from autonomy_at_scale.des import ROBOT
from autonomy_at_scale.facility import build_facility
from autonomy_at_scale.information import IdealLatency
from autonomy_at_scale.planning_integration import JobReport, RobotReport
from autonomy_at_scale.production import Job, Leg, Production
from autonomy_at_scale.production_economics import Economics, ErlangService, TransportEstimate
from autonomy_at_scale.robot_execution import Control, Fleet
from autonomy_at_scale.route_catalogue import RouteCatalogue
from autonomy_at_scale.trajectory import TrajectorySegment


def fixture(catalogue, facility, count):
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
    docks = tuple(d.vertex for d in facility.docks)
    bases = (*docks, *(b.exit for b in facility.buffers))
    for i, base in enumerate(bases[:count]):
        engine.register_entity(
            ROBOT, i, TrajectorySegment(0, facility.robot.vertices[base].position, (0, 0), 30, 0)
        )
        fleet.enlist(i)
    economics = Economics(0.01, 4, 0.5)
    service = ErlangService(2, 1)
    production = Production(
        engine,
        economics,
        seed=570,
        pickup=service,
        dropoff=service,
        nominal=TransportEstimate(0, 0, 1.5, 1, 2, 2),
        distances=catalogue,
    )
    policy = Decentralized(
        engine,
        fleet,
        production,
        catalogue,
        Configuration(),
        latency=IdealLatency(),
        communication_seed=570,
    )
    production.release(Job(0, 0, 100, 1, 2, (Leg(docks[9], docks[-1]),)))
    production.assign(0, 0)
    for i, base in enumerate(bases[:count]):
        destination = docks[-(i % len(docks)) - 1]
        route = catalogue.route(base, destination)
        assert route is not None
        job = JobReport(
            i, 100, 1, 2, "assigned", i, docks[9] if i == 0 else base, destination, 120, 5, 2, 2
        )
        policy.info.publish(
            "ERP", "robot:0", "operation", {"job": i, "reason": "release", "report": asdict(job)}
        )
        if i:
            pose = RobotReport(
                i,
                facility.robot.vertices[base].position,
                (0, 0),
                None,
                None,
                base,
                i,
                True,
                False,
                tentative=route.edges,
            )
            policy.info.publish(
                f"robot:{i}",
                "robot:0",
                "pose",
                {
                    **asdict(pose),
                    "intention_generation": 0,
                    "yield_edge": None,
                    "yield_until": None,
                },
            )
    while len(policy.agents[0].jobs) < count or len(policy.agents[0].last_intention) < count - 1:
        assert engine.step() is not None
    return policy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("catalogue", type=Path)
    parser.add_argument("--repetitions", type=int, default=100)
    args = parser.parse_args()
    facility = build_facility()
    catalogue = RouteCatalogue.load(args.catalogue, facility)
    for count in (5, 10, 20):
        policy = fixture(catalogue, facility, count)
        timing, projection, prep, evaluation = [], [], [], []
        totals = Counter()
        status = Counter()
        for _ in range(args.repetitions):
            start = perf_counter()
            inputs = policy._local_input(0)
            projection.append(perf_counter() - start)
            result = optimize(
                inputs, catalogue, facility, policy.rules, policy.production.economics, robot=0
            )
            timing.append(perf_counter() - start)
            prep.append(result.preparation_seconds)
            evaluation.append(result.evaluation_seconds)
            totals["route_candidates"] += sum(not c.sequencing for c in result.candidates)
            totals["yield_candidates"] += sum(c.sequencing for c in result.candidates)
            totals["continuation"] += sum(bool(c.value.continuation) for c in result.candidates)
            status.update(c.value.status for c in result.candidates)
        print(
            json.dumps(
                dict(
                    fleet=count,
                    remote=sum(m.robot != 0 for m in inputs.plan.motions),
                    jobs=len(inputs.jobs),
                    calls=args.repetitions,
                    total=summarize(timing),
                    projection=summarize(projection),
                    preparation=summarize(prep),
                    evaluation=summarize(evaluation),
                    totals=dict(totals),
                    statuses=dict(status),
                    peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                )
            )
        )


if __name__ == "__main__":
    main()
