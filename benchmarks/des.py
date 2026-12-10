"""P2.1a-B01. Run once in a fresh process per measured repetition."""

import argparse
import hashlib
import json
import os
import platform
import resource
from dataclasses import asdict
from pathlib import Path
from time import perf_counter, process_time

from autonomy_at_scale.des import DESEngine
from autonomy_at_scale.physical_diagnostics import DiagnosticMode
from autonomy_at_scale.trajectory import TrajectorySegment

ENTITIES = 48
PER_KIND = 24
PAIRS = 50_000
HORIZON = 4 * PAIRS


def _read_text(path: str) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def _rss() -> int | None:
    statm = _read_text("/proc/self/statm")
    if statm is None:
        return None
    return int(statm.split()[1]) * os.sysconf("SC_PAGE_SIZE")


def _peak_rss() -> int:
    high_water = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(high_water * (1024 if platform.system() == "Linux" else 1))


def _execute() -> DESEngine:
    engine = DESEngine(0, HORIZON, diagnostic_mode=DiagnosticMode.OFF)
    for index in range(ENTITIES):
        kind, entity = divmod(index, PER_KIND)
        engine.register_entity(
            kind, entity, TrajectorySegment(0, (entity, 4 * kind), (0, 0), HORIZON, 0)
        )
    for pair in range(PAIRS):
        kind, entity = divmod(pair % ENTITIES, PER_KIND)
        start = 4 * pair
        engine.schedule_motion_change(start + 1, kind, entity, (1 + kind, 0), start + 3)
        engine.schedule_motion_change(start + 2, kind, entity, (0, 2 + kind), start + 3)
        for offset in (1, 2, 3):
            event = engine.step()
            assert event is not None and event.time == start + offset
        assert engine.calendar_size == 0
    engine.run()
    return engine


def _expected_state() -> list[dict[str, object]]:
    cycles, remainder = divmod(PAIRS, ENTITIES)
    expected = []
    for index in range(ENTITIES):
        kind, entity = divmod(index, PER_KIND)
        pairs = cycles + int(index < remainder)
        end_of_last_motion = 4 * (index + (pairs - 1) * ENTITIES) + 3
        position = (entity + pairs * (1 + kind), 4 * kind + pairs * (2 + kind))
        expected.append(
            {
                "kind": kind,
                "id": entity,
                "position": position,
                "generation": 3 * pairs,
                "reference_position": position,
                "velocity": (0, 0),
                "t0": end_of_last_motion,
                "t_end": HORIZON,
            }
        )
    return expected


def _verify(engine: DESEngine, expected: list[dict[str, object]]) -> dict[str, object]:
    actual = []
    assert engine.finalized and engine.current_time == HORIZON
    assert engine.entity_count == ENTITIES and engine.calendar_size == 0
    for index in range(ENTITIES):
        kind, entity = divmod(index, PER_KIND)
        segment = engine.inspect_entity(kind, entity).current_trajectory
        assert segment is not None
        assert segment.t0 <= engine.current_time <= segment.t_end
        actual.append(
            {
                "kind": kind,
                "id": entity,
                "position": engine.position_of(kind, entity),
                "generation": segment.generation,
                "reference_position": segment.x0,
                "velocity": segment.velocity,
                "t0": segment.t0,
                "t_end": segment.t_end,
            }
        )
    assert actual == expected
    counters = asdict(engine.counters)
    expected_counts = {
        "valid_events_processed": 3 * PAIRS,
        "stale_events_discarded": PAIRS,
        "trajectory_installations": ENTITIES + 3 * PAIRS,
        "peak_calendar_size": 2,
    }
    assert counters == expected_counts
    collections = sorted(
        name
        for name, value in vars(engine).items()
        if not isinstance(value, (float, int, type(None)))
    )
    assert collections == ["_buffers", "_calendar", "_entities", "_initial_pedestrians", "_routes"]
    assert not engine._buffers and not engine._routes
    assert engine._initial_pedestrians == set(range(PER_KIND))
    assert len(engine._entities) == ENTITIES and engine._calendar._heap == []
    digest = hashlib.sha256(json.dumps(actual, sort_keys=True).encode()).hexdigest()
    return {
        "observed_counters": counters,
        "expected_counters": expected_counts,
        "expected_terminal_state": expected,
        "actual_terminal_state": actual,
        "logical_sha256": digest,
        "final_time": engine.current_time,
        "engine_nonscalar_fields": collections,
        "final_calendar_size": engine.calendar_size,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repetition", type=int)
    parser.add_argument("--revision")
    options = parser.parse_args()
    expected = _expected_state()
    baseline = _rss()
    baseline_peak = _peak_rss()
    wall_start, cpu_start = perf_counter(), process_time()
    engine = _execute()
    seconds = perf_counter() - wall_start
    cpu_seconds = process_time() - cpu_start
    peak = _peak_rss()
    verified = _verify(engine, expected)
    counters = engine.counters
    retrievals = counters.valid_events_processed + counters.stale_events_discarded
    print(
        json.dumps(
            {
                "benchmark": "P2.1a-B01",
                "workload": "scripted-pairs-v1",
                "repetition": options.repetition,
                "revision": options.revision,
                "robots": PER_KIND,
                "pedestrians": PER_KIND,
                "commands": 2 * PAIRS,
                "wall_seconds": seconds,
                "cpu_seconds": cpu_seconds,
                "calendar_retrievals": retrievals,
                "valid_events_per_second": counters.valid_events_processed / seconds,
                "calendar_retrievals_per_second": retrievals / seconds,
                "baseline_rss_bytes": baseline,
                "baseline_peak_rss_bytes": baseline_peak,
                "peak_rss_bytes": peak,
                "python": platform.python_version(),
                "platform": platform.platform(),
                "architecture": platform.machine(),
                "cpu_limit": _read_text("/sys/fs/cgroup/cpu.max"),
                "memory_limit": _read_text("/sys/fs/cgroup/memory.max"),
                **verified,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
