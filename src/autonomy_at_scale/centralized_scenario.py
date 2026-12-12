"""Reproduce the synthetic centralized facility integration and its realized ledger."""

from __future__ import annotations

import argparse
import json
import resource
from dataclasses import asdict
from math import log
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

from autonomy_at_scale.centralized import CentralEngine, Centralized, Configuration
from autonomy_at_scale.decentralized import Decentralized
from autonomy_at_scale.facility import build_facility
from autonomy_at_scale.information import ErlangLatency
from autonomy_at_scale.parking import Parking, initial_parking
from autonomy_at_scale.pedestrian_trips import PedestrianTrips, Workforce
from autonomy_at_scale.persistence import RunRecorder
from autonomy_at_scale.production import Job, Leg, Operation, Production
from autonomy_at_scale.production_economics import Economics, ErlangService, TransportEstimate
from autonomy_at_scale.random_streams import make_rng
from autonomy_at_scale.robot_execution import Control, Fleet
from autonomy_at_scale.route_catalogue import RouteCatalogue
from autonomy_at_scale.stochastic import (
    CTMCGenerator,
    IntensityVector,
    ParameterSchedule,
    iter_arrivals,
    iter_modulation,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from autonomy_at_scale.event_calendar import Event

RATE_LOW, RATE_HIGH = 1 / 250, 1 / 150


class Workday(CentralEngine):
    arrivals: Iterator[Job] | None = None

    def next_release(self) -> None:
        job = next(self.arrivals, None) if self.arrivals is not None else None
        if job is not None:
            assert self._production is not None
            self._production.schedule_release(job)

    def _dispatch(self, event: Event) -> None:
        super()._dispatch(event)
        if isinstance(event.payload, Job):
            self.next_release()


def run(
    output: Path, archive: Path, *, horizon: float, seed: int, architecture: str = "centralized"
) -> dict:
    if architecture not in ("centralized", "decentralized"):
        raise ValueError("unknown coordination architecture")
    facility = build_facility()
    catalogue = RouteCatalogue.load(archive, facility)
    config = Configuration()
    communication = ErlangLatency(2, 1.0)
    operation = ErlangService(2, 1 / 6)
    handling = ErlangService(2, 1)
    economics = Economics(log(2) / 60, 4, 0.5)
    initial = initial_parking(facility, 5)
    parking_service = ErlangService(2, 2)
    docks = tuple(dock.vertex for dock in facility.docks)
    # A documented fixture stream: two fixed cross-facility flows, using dock 2
    # where available so starting robots do not obstruct every pickup.
    flows = (
        ("r/receiving/dock2", "r/D/dock2"),
        ("r/D/dock2", "r/A/dock2"),
        ("r/A/dock2", "r/C/dock2"),
        ("r/C/dock2", "r/dispatch/dock2"),
        ("r/dispatch/dock2", "r/B/dock2"),
        ("r/B/dock2", "r/receiving/dock2"),
    )
    assert all(source in docks and target in docks for source, target in flows)
    configuration = {
        "seed": seed,
        "architecture": architecture,
        "horizon": horizon,
        "fleet": list(initial),
        "parking_fixture_entry_exit": asdict(parking_service),
        "flows": [list(flow) for flow in flows],
        "policy": asdict(config),
        "communications": asdict(communication),
        "arrival_rates": [RATE_LOW, RATE_HIGH],
        "modulation_rates": [1 / 600, 1 / 900],
        "holding": 1.0,
        "lateness_weight": 2.0,
        "deadline_allowance": 2.0,
        "operation": asdict(operation),
        "handling": asdict(handling),
        "economics": asdict(economics),
        "robot_sensing_m": 12.0,
        "separation_margin_m": 0.2,
        "persistent_wait_s": 15.0,
    }
    recorder = RunRecorder(
        output,
        run_id=f"{architecture}-{seed}-{horizon:g}",
        root_seed=seed,
        facility_id="accepted",
        configuration=configuration,
        simulation_start=0,
        intended_end=horizon,
        facility=facility,
        enabled_tables=(
            "trajectories",
            "buffer_events",
            "workforce",
            "execution",
            "production",
            "communication",
            "contact_episodes",
            "passage_violations",
        ),
    )
    start = perf_counter()
    engine = Workday(horizon, facility, root_seed=seed, recorder=recorder)
    engine.attach_workforce(PedestrianTrips(facility), Workforce())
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
    for identifier, buffer in enumerate(initial):
        engine.register_parked_robot(identifier, buffer)
        fleet.enlist(identifier)
    parking = Parking(
        fleet, catalogue, facility, entry=parking_service, exit=parking_service, seed=seed
    )
    model = Production(
        engine,
        economics,
        seed=seed,
        pickup=handling,
        dropoff=handling,
        nominal=TransportEstimate(
            0, 0, facility.physical.robot_speed, 1, handling.mean, handling.mean
        ),
        distances=catalogue,
    )
    controller_type = Decentralized if architecture == "decentralized" else Centralized
    controller = controller_type(
        engine,
        fleet,
        model,
        catalogue,
        config,
        latency=communication,
        communication_seed=seed,
        parking=parking,
    )
    modulation = iter_modulation(
        ParameterSchedule(
            ((0, horizon, CTMCGenerator([[-1 / 600, 1 / 600], [1 / 900, -1 / 900]])),)
        ),
        0,
        make_rng(seed, "p3.3.fixture.production.modulation"),
        0,
        horizon,
    )
    arrivals = iter_arrivals(
        modulation,
        IntensityVector([RATE_LOW, RATE_HIGH]),
        make_rng(seed, "p3.3.fixture.production.arrival"),
    )

    def jobs():
        for i, time in enumerate(arrivals):
            origin, target = flows[i % len(flows)]
            yield model.synthetic_job(
                i, time, 1, 2, (Leg(origin, target), Operation(target, operation)), 2
            )

    engine.arrivals = jobs()
    engine.next_release()
    engine.run()
    distance = model.distance_by_robot()
    result = {
        "configuration": configuration,
        "time": engine.current_time,
        "host_seconds": perf_counter() - start,
        "jobs_released": model.released,
        "jobs_completed": model.completed,
        "transport_released": model._next_request,
        "violations": model.violations,
        "costs": asdict(model.costs()),
        "distance": distance,
        "unloaded_motion_cost": economics.eta * sum(pair[0] for pair in distance.values()),
        "loaded_motion_cost": economics.eta * sum(pair[1] for pair in distance.values()),
        "des": asdict(engine.counters),
        "diagnostics": asdict(engine.diagnostic_summary),
        "fleet": {
            "denied": fleet.denied,
            "admitted": fleet.admitted,
            "clearances": fleet.clearances,
            "blocked_seconds": dict(fleet.blocked_seconds),
            "parking_distance": fleet.parking_distance,
            "pedestrian_wait": fleet.pedestrian_wait_seconds,
            "deadlocks": fleet.deadlocks,
            "stops": fleet.stops,
            "resumptions": fleet.resumptions,
        },
        "optimizer": dict(controller.stats),
        "requests": dict(controller.replan.requests),
        "coalesced": controller.replan.coalesced,
        "deferrals": controller.replan.deferrals,
        "statuses": dict(controller.statuses),
        "last_routes": controller.last_result,
        "last_objective": controller.last_objective,
        "deliberate_wait": controller.stats["deliberate_wait_ns"] / 1e9
        + sum(horizon - began for began in controller._deliberate.values()),
        "minimum_call_gap": controller.minimum_call_gap if controller.stats["calls"] > 1 else None,
        "peak_rss_platform_units": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "artifact_bytes": sum(p.stat().st_size for p in output.iterdir() if p.is_file()),
    }
    if isinstance(controller, Decentralized):
        result["agents"] = {
            robot: {
                **dict(agent.stats),
                "coalesced": agent.clock.coalesced,
                "deferrals": agent.clock.deferrals,
                "requests": dict(agent.clock.requests),
                "cached_intentions": len(agent.last_intention),
            }
            for robot, agent in controller.agents.items()
        }
        result["coalesced"] = sum(agent.clock.coalesced for agent in controller.agents.values())
        result["deferrals"] = sum(agent.clock.deferrals for agent in controller.agents.values())
    (output / "central-summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("catalogue", type=Path)
    parser.add_argument("--horizon", type=float, default=28800)
    parser.add_argument("--seed", type=int, default=570)
    parser.add_argument(
        "--architecture", choices=("centralized", "decentralized"), default="centralized"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                args.output,
                args.catalogue,
                horizon=args.horizon,
                seed=args.seed,
                architecture=args.architecture,
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
