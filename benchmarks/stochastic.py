"""Standalone P1.3 random-stream and stochastic sampling baselines."""

import argparse
import json
import os
import platform
import sys
from collections.abc import Callable, Iterator
from math import isfinite
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import median
from time import perf_counter, process_time
from uuid import uuid4

import numpy as np
from numpy.random import Generator

from autonomy_at_scale.random_streams import make_rng
from autonomy_at_scale.stochastic import (
    CTMCGenerator,
    IntensityVector,
    ParameterSchedule,
    RegimeInterval,
    iter_arrivals,
    iter_modulation,
    sample_ctmc_transition,
    sample_erlang,
    sample_poisson_interarrival,
)

SEED = 570
REPETITIONS = 3
STREAMS = 10_000
SAMPLES = 100_000
HORIZON = 10_000.0
type Checksum = int | float | tuple[int, float] | tuple[int, int, float, float]


def benchmark[T](
    setup: Callable[[], T], run: Callable[[T], Checksum], counts: dict[str, int] | None = None
) -> dict[str, object]:
    expected = run(setup())
    if counts is None:
        assert isinstance(expected, tuple) and len(expected) == 4
        counts = {"intervals": expected[0], "arrivals": expected[1]}
    samples = []
    for _ in range(REPETITIONS):
        fixture = setup()
        wall_start, cpu_start = perf_counter(), process_time()
        actual = run(fixture)
        seconds = perf_counter() - wall_start
        cpu_seconds = process_time() - cpu_start
        assert actual == expected
        samples.append(
            {
                "seconds": seconds,
                "cpu_seconds": cpu_seconds,
                **{f"{name}_per_second": count / seconds for name, count in counts.items()},
            }
        )
    return {
        "counts": counts,
        "checksum": expected,
        "samples": samples,
        "summary": {
            key: {
                "median": median(row[key] for row in samples),
                "min": min(row[key] for row in samples),
                "max": max(row[key] for row in samples),
            }
            for key in samples[0]
        },
    }


def stream_construction() -> dict[str, dict[str, object]]:
    identities = tuple((index,) for index in range(STREAMS))
    name = "B01"

    def first(identity: tuple[int, ...]) -> int:
        return int(make_rng(SEED, name, identity).bit_generator.random_raw())

    def construct(keys: tuple[tuple[int, ...], ...]) -> int:
        return sum(first(key) for key in keys)

    def draw(rng: Generator) -> int:
        return sum(int(rng.bit_generator.random_raw()) for _ in identities)

    expected = {key: first(key) for key in identities}
    assert expected == {key: first(key) for key in reversed(identities)}
    results = {
        "construct_and_draw": benchmark(lambda: identities, construct, {"operations": STREAMS}),
        "persistent_draw": benchmark(lambda: make_rng(SEED, name), draw, {"operations": STREAMS}),
    }
    assert results["construct_and_draw"]["checksum"] == sum(expected.values())
    return results


def scalar_sampling() -> dict[str, dict[str, object]]:
    generator = CTMCGenerator(((-4, 1, 3), (0, 0, 0), (0, 0, 0)))

    def erlang(rng: Generator) -> float:
        total = 0.0
        for _ in range(SAMPLES):
            duration = sample_erlang(rng, 4, 2)
            assert duration > 0 and isfinite(duration)
            total += duration
        return total

    def ctmc(rng: Generator) -> tuple[int, float]:
        total = 0.0
        destination_1 = 0
        for _ in range(SAMPLES):
            transition = sample_ctmc_transition(generator, 0, rng)
            assert transition is not None
            duration, destination = transition
            assert duration > 0 and isfinite(duration) and destination in (1, 2)
            total += duration
            destination_1 += destination == 1
        return destination_1, total

    def poisson(rng: Generator) -> float:
        total = 0.0
        for _ in range(SAMPLES):
            duration = sample_poisson_interarrival(rng, 4)
            assert duration is not None and duration > 0 and isfinite(duration)
            total += duration
        return total

    return {
        "erlang": benchmark(lambda: make_rng(SEED, "B02-erlang"), erlang, {"samples": SAMPLES}),
        "ctmc": benchmark(lambda: make_rng(SEED, "B02-ctmc"), ctmc, {"samples": SAMPLES}),
        "poisson": benchmark(lambda: make_rng(SEED, "B02-poisson"), poisson, {"samples": SAMPLES}),
    }


def streaming_mmpp() -> dict[str, dict[str, object]]:
    schedule = ParameterSchedule([(0, HORIZON, CTMCGenerator([[-2, 2], [3, -3]]))])
    intensities = IntensityVector([2, 5])

    def setup() -> tuple[Generator, Generator]:
        return make_rng(SEED, "B03-mod"), make_rng(SEED, "B03-arr")

    def consume(generators: tuple[Generator, Generator]) -> tuple[int, int, float, float]:
        regimes, arrivals = generators
        start = end = 0.0
        intervals = count = 0
        integrated = checksum = 0.0

        def trace() -> Iterator[RegimeInterval]:
            nonlocal intervals, start, end, integrated
            for left, right, state in iter_modulation(schedule, 0, regimes, 0, HORIZON):
                assert left == end and left < right <= HORIZON
                start, end = left, right
                intervals += 1
                integrated += (right - left) * intensities[state]
                yield left, right, state

        for arrival in iter_arrivals(trace(), intensities, arrivals):
            assert start <= arrival < end
            count += 1
            checksum += arrival
        assert end == HORIZON
        return intervals, count, integrated, checksum

    return {"streaming": benchmark(setup, consume)}


def peak_rss() -> int:
    peak = getrusage(RUSAGE_SELF).ru_maxrss
    return peak * (1024 if sys.platform == "linux" else 1)


def cgroup_limit(name: str) -> str | None:
    try:
        return (Path("/sys/fs/cgroup") / name).read_text().strip()
    except OSError:
        return None


def main() -> None:
    workloads = {"B01": stream_construction, "B02": scalar_sampling, "B03": streaming_mmpp}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=workloads)
    options = parser.parse_args()
    baseline = peak_rss()
    results = workloads[options.workload]()
    print(
        json.dumps(
            {
                "schema_version": 1,
                "run_id": str(uuid4()),
                "benchmark": f"P1.3-{options.workload}",
                "seed": SEED,
                "repetitions": REPETITIONS,
                "warmups": 1,
                "horizon_seconds": HORIZON if options.workload == "B03" else None,
                "revision": os.getenv("P13_GIT_REVISION"),
                "worktree": os.getenv("P13_WORKTREE_STATE"),
                "image": os.getenv("P13_IMAGE_ID"),
                "python": sys.version,
                "numpy": np.__version__,
                "platform": platform.platform(),
                "architecture": platform.machine(),
                "logical_cpus": os.cpu_count(),
                "cpu_limit": cgroup_limit("cpu.max"),
                "memory_limit": cgroup_limit("memory.max"),
                "initial_peak_rss_bytes": baseline,
                "final_peak_rss_bytes": peak_rss(),
                "results": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
