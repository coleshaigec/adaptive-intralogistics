"""Synthetic P1.2 primitive baselines with independent fixture checks."""

import argparse
import json
import os
import platform
import sys
from collections.abc import Callable
from pathlib import Path
from random import Random
from resource import RUSAGE_SELF, getrusage
from statistics import median
from time import perf_counter, process_time
from uuid import uuid4

from autonomy_at_scale.collision import first_contact_time, has_contact
from autonomy_at_scale.trajectory import Position2D, TrajectorySegment, position_at

COUNT = 100_000
SEGMENTS = 1_000
REPETITIONS = 3
SEED = 570
type Checksum = float | int | tuple[int, float]
type Worker = Callable[[], Checksum]


def position_workload() -> tuple[Worker, Checksum, Callable[[], None]]:
    rng = Random(SEED)
    inputs = [
        (
            rng.randrange(64) / 4,
            (rng.randrange(-64, 65) / 4, rng.randrange(-64, 65) / 4),
            (rng.randrange(-16, 17) / 4, rng.randrange(-16, 17) / 4),
            rng.randrange(1, 65) / 4,
            generation,
        )
        for generation in range(SEGMENTS)
    ]
    segments = [
        TrajectorySegment(start, position, velocity, start + duration, generation)
        for start, position, velocity, duration, generation in inputs
    ]
    queries = []
    expected = 0.0
    for index in range(COUNT):
        segment_index = index % SEGMENTS
        start, (x, y), (vx, vy), duration, _ = inputs[segment_index]
        elapsed = duration * rng.randrange(257) / 256
        queries.append((segments[segment_index], start + elapsed))
        expected += (x + vx * elapsed) + 2 * (y + vy * elapsed)

    def evaluate() -> float:
        checksum = 0.0
        for item, time in queries:
            x, y = position_at(item, time)
            checksum += x + 2 * y
        return checksum

    def verify_fields() -> None:
        for item, (start, position, velocity, duration, generation) in zip(
            segments, inputs, strict=True
        ):
            assert (item.t0, item.x0, item.velocity, item.t_end, item.generation) == (
                start,
                position,
                velocity,
                start + duration,
                generation,
            )

    return evaluate, expected, verify_fields


def segment(
    start: float, end: float, position: Position2D, velocity: Position2D = (0.0, 0.0)
) -> TrajectorySegment:
    return TrajectorySegment(start, position, velocity, end, 0)


def boolean_workload() -> tuple[Worker, Checksum, Callable[[], None]]:
    fixtures = []
    for index in range(COUNT):
        family = index % 4
        start = (index % 31) / 4
        offset = float(index % 47)
        reach = float(2 + index % 7)
        threshold = 1.0
        match family:
            case 0:
                a = segment(start, start + 10, (offset, 2), (1, 0))
                b = segment(start, start + 10, (offset + reach, 0))
                expected = False
            case 1:
                a = segment(start, start + 10, (offset, 0), (1, 0))
                b = segment(start, start + 10, (offset + reach, 0))
                expected = True
            case 2:
                expected = index % 8 == 2
                a = segment(start, start + 10, (offset, 0), (0, 1))
                b = segment(start, start + 10, (offset, 0.5 if expected else 2), (0, 1))
            case _:
                a = segment(start, start + 2, (offset, 0))
                b = segment(start + 3, start + 10, (offset, 0))
                expected = False
        fixtures.append((a, b, threshold, expected))

    def evaluate() -> int:
        count = 0
        for a, b, threshold, _ in fixtures:
            count += has_contact(a, b, threshold)
        return count

    def verify_cases() -> None:
        for a, b, threshold, expected in fixtures:
            assert has_contact(a, b, threshold) is expected

    return evaluate, sum(expected for _, _, _, expected in fixtures), verify_cases


def first_contact_workload() -> tuple[Worker, Checksum, Callable[[], None]]:
    fixtures = []
    for index in range(COUNT):
        family = index % 4
        start = (index % 31) / 4
        offset = float(index % 47)
        reach = float(2 + index % 7)
        threshold = 1.0
        b = segment(start, start + 10, (offset, 0))
        expected: float | None
        match family:
            case 0:
                a = segment(start, start + 10, (offset + 0.5, 0), (1, 0))
                expected = start
            case 1:
                a = segment(start, start + 10, (offset - reach, 0), (1, 0))
                expected = start + reach - threshold
            case 2:
                a = segment(start, start + 10, (offset - reach, 1), (1, 0))
                expected = start + reach
            case _:
                a = segment(start, start + 0.5, (offset - reach, 0), (1, 0))
                expected = None
        fixtures.append((a, b, threshold, expected))

    def evaluate() -> tuple[int, float]:
        count = 0
        checksum = 0.0
        for a, b, threshold, _ in fixtures:
            actual = first_contact_time(a, b, threshold)
            if actual is not None:
                count += 1
                checksum += actual
        return count, checksum

    def verify_cases() -> None:
        for a, b, threshold, expected in fixtures:
            assert first_contact_time(a, b, threshold) == expected

    expected_times = (expected for _, _, _, expected in fixtures if expected is not None)
    expected_count = sum(expected is not None for _, _, _, expected in fixtures)
    return evaluate, (expected_count, sum(expected_times)), verify_cases


def limit(name: str) -> str | None:
    try:
        return (Path("/sys/fs/cgroup") / name).read_text().strip()
    except OSError:
        return None


def main() -> None:
    workloads = {
        "B01": position_workload,
        "B02": boolean_workload,
        "B03": first_contact_workload,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=workloads)
    options = parser.parse_args()

    evaluate, expected, verify_cases = workloads[options.workload]()
    assert evaluate() == expected  # Untimed workload warm-up.
    verify_cases()
    samples = []
    for _ in range(REPETITIONS):
        wall_start, cpu_start = perf_counter(), process_time()
        checksum = evaluate()
        wall_seconds = perf_counter() - wall_start
        cpu_seconds = process_time() - cpu_start
        assert checksum == expected
        samples.append(
            {
                "seconds": wall_seconds,
                "cpu_seconds": cpu_seconds,
                "queries_per_second": COUNT / wall_seconds,
            }
        )
    verify_cases()
    peak_rss = getrusage(RUSAGE_SELF).ru_maxrss
    print(
        json.dumps(
            {
                "schema_version": 1,
                "run_id": str(uuid4()),
                "benchmark": f"P1.2-{options.workload}",
                "query_count": COUNT,
                "repetitions": REPETITIONS,
                "warmups": 1,
                "seed": SEED if options.workload == "B01" else None,
                "segment_count": SEGMENTS if options.workload == "B01" else None,
                "checksum": expected,
                "code_revision": os.getenv("P12_GIT_REVISION"),
                "worktree_state": os.getenv("P12_WORKTREE_STATE"),
                "image_id": os.getenv("P12_IMAGE_ID"),
                "platform": platform.platform(),
                "architecture": platform.machine(),
                "python": sys.version,
                "logical_cpus": os.cpu_count(),
                "cpu_limit": limit("cpu.max"),
                "memory_limit": limit("memory.max"),
                "peak_rss_bytes": peak_rss * (1024 if sys.platform == "linux" else 1),
                "samples": samples,
                "summary": {
                    key: {
                        "median": median(row[key] for row in samples),
                        "min": min(row[key] for row in samples),
                        "max": max(row[key] for row in samples),
                    }
                    for key in samples[0]
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
