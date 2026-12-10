"""Run the P1.1 calendar workloads and print raw measurements as JSON."""

import json
import os
import platform
import sys
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from random import Random
from resource import RUSAGE_SELF, getrusage
from statistics import median
from time import perf_counter, process_time
from uuid import uuid4

from autonomy_at_scale.event_calendar import Event, EventCalendar

SIZES = (1_000, 10_000, 100_000)
REPETITIONS = 3
SEED = 570


def memory() -> dict[str, int | None]:
    # Linux statm is a kernel estimate of current RSS, in pages.
    current = None
    if sys.platform == "linux":
        try:
            resident_pages = int(Path("/proc/self/statm").read_text().split()[1])
            current = resident_pages * os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError, IndexError):
            pass
    peak = getrusage(RUSAGE_SELF).ru_maxrss
    return {
        "current_rss_bytes": current,
        "peak_rss_bytes": peak * (1024 if sys.platform == "linux" else 1),
    }


def settings_file(path: str) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def summary(values: list[float]) -> dict[str, float]:
    return {"median": median(values), "min": min(values), "max": max(values)}


def insertion_retrieval() -> list[dict[str, object]]:
    results = []
    for size in SIZES:
        rng = Random(SEED)
        inputs = [
            (
                float(rng.randrange(128)) if index % 2 == 0 else rng.random() * 128,
                rng.randrange(-4, 5),
                index,
            )
            for index in range(size)
        ]
        expected = sorted(inputs)
        samples = []
        for _ in range(REPETITIONS):
            calendar = EventCalendar()
            popped: list[Event | None] = [None] * size
            wall_start, cpu_start = perf_counter(), process_time()
            for timestamp, precedence, payload in inputs:
                calendar.schedule(timestamp, precedence, 0, payload)
            insert_seconds = perf_counter() - wall_start
            insert_cpu_seconds = process_time() - cpu_start
            assert len(calendar) == size
            wall_start, cpu_start = perf_counter(), process_time()
            for index in range(size):
                popped[index] = calendar.pop()
            pop_seconds = perf_counter() - wall_start
            pop_cpu_seconds = process_time() - cpu_start
            assert len(calendar) == 0
            for event, row in zip(popped, expected, strict=True):
                assert event is not None
                _, _, payload = row
                assert (event.time, event.precedence, event.sequence_id) == row
                assert event.kind == 0 and event.payload == payload
            samples.append(
                {
                    "insert_seconds": insert_seconds,
                    "pop_seconds": pop_seconds,
                    "insert_cpu_seconds": insert_cpu_seconds,
                    "pop_cpu_seconds": pop_cpu_seconds,
                    "insertions_per_second": size / insert_seconds,
                    "retrievals_per_second": size / pop_seconds,
                }
            )
            del popped
        results.append(
            {
                "size": size,
                "samples": samples,
                "summary": {
                    metric: summary([sample[metric] for sample in samples]) for metric in samples[0]
                },
            }
        )
    return results


@dataclass(slots=True)
class SyntheticEntity:
    identifier: int = 1
    generation: int = 0


def lazy_growth() -> dict[str, object]:
    calendar = EventCalendar()
    entity = SyntheticEntity()
    observations = [{"size": 0, **memory()}]
    previous = 0
    wall_total = cpu_total = 0.0
    for size in SIZES:
        wall_start, cpu_start = perf_counter(), process_time()
        for _ in range(previous, size):
            entity.generation += 1
            calendar.schedule(
                float(entity.generation), 0, 0, (entity.identifier, entity.generation)
            )
        wall_total += perf_counter() - wall_start
        cpu_total += process_time() - cpu_start
        assert len(calendar) == size
        observations.append({"size": len(calendar), **memory()})
        previous = size
    valid_payload = (entity.identifier, entity.generation)
    matching = 0
    for generation in range(1, SIZES[-1] + 1):
        event = calendar.pop()
        assert event.sequence_id == generation - 1
        assert event.payload == (entity.identifier, generation)
        matching += event.payload == valid_payload
    assert matching == 1 and len(calendar) == 0
    return {
        "observations": observations,
        "schedule_seconds": wall_total,
        "schedule_cpu_seconds": cpu_total,
        "valid_events": matching,
    }


def compaction() -> list[dict[str, object]]:
    results = []
    for size in SIZES:
        for tenths in (1, 5, 9):
            samples = []
            for _ in range(REPETITIONS):
                calendar = EventCalendar()
                for index in range(size):
                    calendar.schedule(float(size - index), index % 7, 0, index)

                def retain(event: Event, retention_tenths: int = tenths) -> bool:
                    return event.sequence_id % 10 < retention_tenths

                before = len(calendar)
                before_memory = memory() if size == SIZES[-1] else None
                wall_start, cpu_start = perf_counter(), process_time()
                removed = calendar.compact(retain)
                seconds = perf_counter() - wall_start
                cpu_seconds = process_time() - cpu_start
                after_memory = memory() if size == SIZES[-1] else None
                after = len(calendar)
                expected = [index for index in reversed(range(size)) if index % 10 < tenths]
                assert before == size and after == len(expected) and removed == size - len(expected)
                for index in expected:
                    event = calendar.pop()
                    assert (event.time, event.precedence, event.sequence_id) == (
                        float(size - index),
                        index % 7,
                        index,
                    )
                    assert event.kind == 0 and event.payload == index
                assert len(calendar) == 0
                samples.append(
                    {
                        "seconds": seconds,
                        "cpu_seconds": cpu_seconds,
                        "before": before,
                        "after": after,
                        "removed": removed,
                        "before_memory": before_memory,
                        "after_memory": after_memory,
                    }
                )
            results.append(
                {
                    "size": size,
                    "retain_percent": tenths * 10,
                    "samples": samples,
                    "seconds": summary([float(sample["seconds"]) for sample in samples]),
                }
            )
    return results


def main() -> None:
    workloads = {"B01": insertion_retrieval, "B02": lazy_growth, "B03": compaction}
    if len(sys.argv) != 2 or sys.argv[1] not in workloads:
        raise SystemExit("usage: python benchmarks/event_calendar.py B01|B02|B03")
    workload = sys.argv[1]
    print(
        json.dumps(
            {
                "schema_version": 1,
                "run_id": str(uuid4()),
                "benchmark": f"P1.1-{workload}",
                "code_revision": os.getenv("P11_GIT_REVISION"),
                "worktree_state": os.getenv("P11_WORKTREE_STATE"),
                "environment": {
                    "python": sys.version,
                    "platform": platform.platform(),
                    "architecture": platform.machine(),
                    "package_version": version("autonomy_at_scale"),
                    "locked_container": os.getenv("P0_CONTAINER") == "1",
                    "cpu_limit": settings_file("/sys/fs/cgroup/cpu.max"),
                    "memory_limit": settings_file("/sys/fs/cgroup/memory.max"),
                    "logical_cpus": os.cpu_count(),
                },
                "seed": SEED if workload == "B01" else None,
                "results": workloads[workload](),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
