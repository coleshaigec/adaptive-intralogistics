"""P1.5-B01. Invoke once per repetition with a fresh output directory."""

import argparse
import hashlib
import json
import os
import platform
import resource
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from autonomy_at_scale.persistence import TRAJECTORY_SCHEMA, RunRecorder
from autonomy_at_scale.trajectory import TrajectorySegment

ROWS = 1_000_000
LIMIT = 8192
ENTITIES = 4096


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


def _write(directory: Path, revision: str | None) -> tuple[dict[str, float], int]:
    clock, cpu = perf_counter(), process_time()
    run = RunRecorder(
        directory,
        run_id=directory.name,
        root_seed=570,
        facility_id="synthetic-b01",
        configuration={"rows": ROWS, "workload": "P1.5-B01-deterministic-v1"},
        simulation_start=0,
        intended_end=ROWS / 8 + 2,
        enabled_tables=("trajectories",),
        row_buffer_limit=LIMIT,
        compression="zstd",
        compression_level=1,
        git_revision=revision,
    )
    for i in range(ROWS):
        epoch, identity = divmod(i, ENTITIES)
        start = i / 8
        vx, vy = ((0, 0), (1, 0), (-1, 0.5), (0, -0.5))[i % 4]
        segment = TrajectorySegment(
            start, ((i % 257 - 128) / 4, (i % 127 - 63) / 2), (vx, vy), start + 2, epoch
        )
        run.record_trajectory(identity, epoch % 2, segment, start + 1)
    run.finalize((ROWS - 1) / 8 + 1)
    return {"wall_seconds": perf_counter() - clock, "cpu_seconds": process_time() - cpu}, (
        run.peak_pending_rows["trajectories"]
    )


def _verify(path: Path) -> dict[str, object]:
    start = perf_counter()
    digest = hashlib.sha256()
    count = 0
    sums = np.zeros(3, dtype=np.int64)
    with pq.ParquetFile(path) as artifact:
        assert artifact.schema_arrow == TRAJECTORY_SCHEMA
        assert artifact.metadata.num_rows == ROWS
        groups = [artifact.metadata.row_group(i).num_rows for i in range(artifact.num_row_groups)]
        full_groups, residual = divmod(ROWS, LIMIT)
        assert groups == [LIMIT] * full_groups + [residual]
        codecs = {
            artifact.metadata.row_group(i).column(j).compression
            for i in range(artifact.num_row_groups)
            for j in range(len(TRAJECTORY_SCHEMA))
        }
        assert codecs == {"ZSTD"}
        for batch in artifact.iter_batches(batch_size=LIMIT, use_threads=False):
            i = np.arange(count, count + batch.num_rows, dtype=np.int64)
            columns = [column.to_numpy(zero_copy_only=False) for column in batch.columns]
            remainder = i % 4
            reference = [
                i % ENTITIES,
                (i // ENTITIES) % 2,
                i // ENTITIES,
                i * 0.125,
                (i + 8) * 0.125,
                (i % 257 - 128) * 0.25,
                (i % 127 - 63) * 0.5,
                (remainder == 1).astype(int) - (remainder == 2),
                ((remainder == 2).astype(int) - (remainder == 3)) * 0.5,
            ]
            for observed, expected in zip(columns, reference, strict=True):
                np.testing.assert_array_equal(observed, expected)
                digest.update(
                    observed.astype(observed.dtype.newbyteorder("<"), copy=False).tobytes()
                )
            sums += [columns[0].sum(), columns[2].sum(), (columns[4] * 8).astype("int64").sum()]
            count += batch.num_rows
    cycles, tail = divmod(ROWS, ENTITIES)
    expected_checksum = [
        cycles * (ENTITIES - 1) * ENTITIES // 2 + (tail - 1) * tail // 2,
        ENTITIES * cycles * (cycles - 1) // 2 + tail * cycles,
        (ROWS - 1) * ROWS // 2 + 8 * ROWS,
    ]
    assert count == ROWS and sums.tolist() == expected_checksum
    return {
        "verified_rows": count,
        "row_groups": len(groups),
        "full_group_size": LIMIT,
        "last_group_size": groups[-1],
        "schema": str(TRAJECTORY_SCHEMA),
        "observed_checksum": sums.tolist(),
        "expected_checksum": expected_checksum,
        "logical_sha256": digest.hexdigest(),
        "read_verify_seconds": perf_counter() - start,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new replication directory")
    parser.add_argument("--revision")
    options = parser.parse_args()
    baseline = _rss()
    baseline_peak = _peak_rss()
    writing, pending = _write(options.directory, options.revision)
    write_peak = _peak_rss()
    end_write_rss = _rss()
    assert pending == LIMIT
    path = options.directory / "trajectories.parquet"
    print(
        json.dumps(
            {
                "repetition": options.directory.name,
                "workload": "P1.5-B01-deterministic-v1",
                "revision": options.revision,
                "rows": ROWS,
                "row_buffer_limit": LIMIT,
                "compression": "zstd",
                "compression_level": 1,
                **writing,
                "records_per_second": ROWS / writing["wall_seconds"],
                "file_bytes": path.stat().st_size,
                "baseline_rss_bytes": baseline,
                "baseline_peak_rss_bytes": baseline_peak,
                "write_peak_rss_bytes": write_peak,
                "end_write_rss_bytes": end_write_rss,
                "max_pending_rows": pending,
                **_verify(path),
                "final_peak_rss_bytes": _peak_rss(),
                "python_version": platform.python_version(),
                "platform": platform.platform(),
                "architecture": platform.machine(),
                "numpy_version": np.__version__,
                "pyarrow_version": pa.__version__,
                "cpu_limit": _read_text("/sys/fs/cgroup/cpu.max"),
                "memory_limit": _read_text("/sys/fs/cgroup/memory.max"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
