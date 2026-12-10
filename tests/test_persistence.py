import gc
import json
import subprocess
import sys
import weakref
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from autonomy_at_scale import persistence
from autonomy_at_scale.persistence import (
    BUFFER_EVENT_SCHEMA,
    TRAJECTORY_SCHEMA,
    ParquetRecordWriter,
    RunRecorder,
)
from autonomy_at_scale.trajectory import TrajectorySegment, position_at

SIMPLE = pa.schema(
    [
        pa.field("identifier", pa.int64(), nullable=False),
        pa.field("value", pa.float64(), nullable=False),
    ]
)


def _evidence(test: str, **observed: object) -> None:
    print("P15_EVIDENCE " + json.dumps({"test": test, **observed}))


def _groups(path: Path) -> list[int]:
    with pq.ParquetFile(path) as artifact:
        return [artifact.metadata.row_group(i).num_rows for i in range(artifact.num_row_groups)]


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _run(
    path: Path,
    enabled: tuple[str, ...] = ("trajectories", "buffer_events"),
    *,
    buffer_ids: frozenset[str] = frozenset(("B1", "B2")),
) -> RunRecorder:
    return RunRecorder(
        path,
        run_id="verification-run",
        root_seed=570,
        facility_id="synthetic-facility-v1",
        configuration={"robot_count": 2},
        simulation_start=0,
        intended_end=100,
        enabled_tables=enabled,
        buffer_ids=buffer_ids,
    )


def _segment() -> TrajectorySegment:
    return TrajectorySegment(10, (3, -2), (2, 1), 20, 7)


def test_p1_5_t01_incremental_row_groups(tmp_path: Path) -> None:
    path = tmp_path / "records.parquet"
    records = [{"identifier": i, "value": i / 2} for i in range(10)]
    writer = ParquetRecordWriter(path, SIMPLE, row_buffer_limit=4)
    flush_points = []
    for position, item in enumerate(records, 1):
        previous = writer.rows_written
        writer.append(item)
        assert writer.pending_rows <= 4
        if writer.rows_written != previous:
            assert writer.rows_written == position and writer.pending_rows == 0
            flush_points.append(position)
    assert flush_points == [4, 8]
    assert writer.pending_rows == 2 and writer.peak_pending_rows == 4
    assert not path.exists() and writer.partial_path.exists()
    writer.close()
    assert writer.rows_written == 10 and writer.pending_rows == 0
    assert _groups(path) == [4, 4, 2]
    assert pq.read_table(path).to_pylist() == records
    _evidence(
        "T01", flush_points=flush_points, row_groups=_groups(path), peak=writer.peak_pending_rows
    )


def test_p1_5_t02_manual_flush_and_empty_artifacts(tmp_path: Path) -> None:
    path = tmp_path / "flush.parquet"
    with ParquetRecordWriter(path, SIMPLE, row_buffer_limit=4) as writer:
        writer.append({"identifier": 0, "value": 0.0})
        writer.append({"identifier": 1, "value": 0.5})
        writer.flush()
        writer.flush()
        writer.append({"identifier": 2, "value": 1.0})
    assert pq.read_table(path).num_rows == 3
    assert _groups(path) == [2, 1]
    empty = tmp_path / "empty.parquet"
    ParquetRecordWriter(empty, SIMPLE).close()
    table = pq.read_table(empty)
    assert table.num_rows == 0 and table.schema == SIMPLE
    assert _groups(empty) == []
    _evidence(
        "T02", row_groups=_groups(path), empty_groups=_groups(empty), empty_schema=str(table.schema)
    )


def test_p1_5_t03_schema_and_snapshot(tmp_path: Path) -> None:
    path = tmp_path / "snapshot.parquet"
    malformed = [
        {"value": 1.0},
        {"identifier": 1, "value": 1.0, "extra": 0},
        {"identifier": "1", "value": 1.0},
        {"identifier": None, "value": 1.0},
        {"identifier": 1, "value": [1.0]},
    ]
    with ParquetRecordWriter(path, SIMPLE, row_buffer_limit=4) as writer:
        for item in malformed:
            with pytest.raises((TypeError, ValueError)):
                writer.append(item)
            assert writer.pending_rows == 0
        owned = {"identifier": 7, "value": 3.5}
        writer.append(owned)
        owned.update(identifier=99, value=99.0)
    table = pq.read_table(path)
    assert table.schema == SIMPLE
    assert table.to_pylist() == [{"identifier": 7, "value": 3.5}]
    _evidence("T03", rejected=len(malformed), rows=table.to_pylist())


def _record_position(row: dict[str, Any], time: float) -> tuple[float, float]:
    elapsed = time - row["t_start"]
    return row["x0"] + row["vx"] * elapsed, row["y0"] + row["vy"] * elapsed


def test_p1_5_t04_realized_truncation(tmp_path: Path) -> None:
    directory = tmp_path / "truncated"
    recorder = _run(directory, ("trajectories",))
    segment = _segment()
    for invalid in (9, 21, float("nan")):
        with pytest.raises(ValueError):
            recorder.record_trajectory(12, 0, segment, invalid)
    recorder.record_trajectory(12, 0, segment, 14)
    recorder.finalize(14)
    rows = pq.read_table(directory / "trajectories.parquet").to_pylist()
    assert rows == [
        {
            "entity_id": 12,
            "entity_kind": 0,
            "generation": 7,
            "t_start": 10,
            "t_end": 14,
            "x0": 3,
            "y0": -2,
            "vx": 2,
            "vy": 1,
        }
    ]
    endpoint = _record_position(rows[0], rows[0]["t_end"])
    assert endpoint == (11, 2)
    assert segment.t_end == 20 and position_at(segment, 20) == (23, 8)
    _evidence("T04", row=rows[0], endpoint=endpoint, original_end=segment.t_end)


def test_p1_5_t05_independent_trajectory_round_trip(tmp_path: Path) -> None:
    directory = tmp_path / "multi"
    recorder = _run(directory, ("trajectories",))
    records = [
        (1, 0, 0, 0, 5, 0, 0, 1, 0),
        (2, 0, 0, 0, 6, 10, 0, -1, 0),
        (1, 0, 1, 5, 8, 5, 0, 0, 0),
        (1, 1, 0, 1, 10, 2, -3, 0, 1),
    ]
    names = ("entity_id", "entity_kind", "generation", "t_start", "t_end", "x0", "y0", "vx", "vy")
    for entity_id, entity_kind, generation, start, end, x, y, vx, vy in records:
        recorder.record_trajectory(
            entity_id, entity_kind, TrajectorySegment(start, (x, y), (vx, vy), end, generation), end
        )
    recorder.finalize(10)
    rows = pq.read_table(directory / "trajectories.parquet").to_pylist()
    assert rows == [dict(zip(names, values, strict=True)) for values in records]
    assert [(r["entity_kind"], r["entity_id"]) for r in rows] == [(0, 1), (0, 2), (0, 1), (1, 1)]
    assert [r["t_start"] for r in rows] == [0, 0, 5, 1]
    assert _record_position(rows[0], 5) == _record_position(rows[2], 5) == (5, 0)
    assert _record_position(rows[2], 8) == (5, 0)
    assert _record_position(rows[3], 4) == (2, 0)
    _evidence("T05", rows=rows)


def test_p1_5_t06_trajectory_schema_and_invalid_values(tmp_path: Path) -> None:
    directory = tmp_path / "schema"
    recorder = _run(directory, ("trajectories",))
    for entity, kind, end in [(-1, 0, 14), (True, 0, 14), (1.25, 0, 14), (1, 2, 14), (1, 0, 21)]:
        with pytest.raises((TypeError, ValueError)):
            recorder.record_trajectory(entity, kind, _segment(), end)  # pyright: ignore[reportArgumentType]
    recorder.record_trajectory(1, 0, TrajectorySegment(2, (1, 1), (0, 0), 2, 0), 2)
    recorder.finalize(2)
    table = pq.read_table(directory / "trajectories.parquet")
    expected = pa.schema(
        [
            pa.field("entity_id", pa.int64(), False),
            pa.field("entity_kind", pa.int8(), False),
            pa.field("generation", pa.int64(), False),
            *(
                pa.field(name, pa.float64(), False)
                for name in ("t_start", "t_end", "x0", "y0", "vx", "vy")
            ),
        ]
    )
    assert table.schema == expected and table.num_rows == 1
    assert table.to_pylist()[0] == {
        "entity_id": 1,
        "entity_kind": 0,
        "generation": 0,
        "t_start": 2,
        "t_end": 2,
        "x0": 1,
        "y0": 1,
        "vx": 0,
        "vy": 0,
    }
    _evidence("T06", schema=str(table.schema), row=table.to_pylist()[0])


def test_p1_5_t07_logical_membership_reconstruction(tmp_path: Path) -> None:
    directory = tmp_path / "members"
    recorder = _run(directory)
    inputs = [
        (0, 0, 10, "B1", 0),
        (0, 1, 11, "B1", 0),
        (5, 2, 12, "B1", 0),
        (5, 3, 10, "B1", 1),
        (7, 4, 10, "B2", 0),
        (8, 5, 11, "B1", 1),
        (9, 6, 12, "B1", 1),
    ]
    for event in inputs:
        recorder.record_buffer_event(*event)
    recorder.finalize(9)
    rows = pq.read_table(directory / "buffer_events.parquet").to_pylist()
    names = ("time", "sequence_id", "robot_id", "buffer_id", "event_kind")
    assert rows == [dict(zip(names, values, strict=True)) for values in inputs]
    membership = defaultdict(set)
    b1, b2 = [], []
    for row in sorted(rows, key=lambda item: (item["time"], item["sequence_id"])):
        robots = membership[row["buffer_id"]]
        if row["event_kind"] == 0:
            robots.add(row["robot_id"])
        else:
            robots.remove(row["robot_id"])
        b1.append(len(membership["B1"]))
        b2.append(len(membership["B2"]))
    assert b1 == [1, 2, 3, 2, 2, 1, 0] and b2 == [0, 0, 0, 0, 1, 1, 1]
    assert dict(membership) == {"B1": set(), "B2": {10}}
    assert not any("occupancy" in key or "membership" in key for key in vars(recorder))
    assert pq.read_table(directory / "trajectories.parquet").num_rows == 0
    _evidence("T07", B1=b1, B2=b2, final_B2=sorted(membership["B2"]), trajectory_rows=0)


def test_p1_5_t08_buffer_validation_and_schema(tmp_path: Path) -> None:
    directory = tmp_path / "custom"
    recorder = _run(directory, ("buffer_events",), buffer_ids=frozenset(("custom-A",)))
    invalid = [
        (-1, 0, 10, "custom-A", 0),
        (float("nan"), 0, 10, "custom-A", 0),
        (0, 0, -1, "custom-A", 0),
        (0, True, 10, "custom-A", 0),
        (0, 0, 10, "B1", 0),
        (0, 0, 10, "custom-A", 2),
    ]
    for event in invalid:
        with pytest.raises((TypeError, ValueError)):
            recorder.record_buffer_event(*event)
    recorder.record_buffer_event(1.5, 17, 10, "custom-A", 0)
    recorder.finalize(2)
    table = pq.read_table(directory / "buffer_events.parquet")
    assert table.schema == pa.schema(
        [
            pa.field("time", pa.float64(), False),
            pa.field("sequence_id", pa.int64(), False),
            pa.field("robot_id", pa.int64(), False),
            pa.field("buffer_id", pa.string(), False),
            pa.field("event_kind", pa.int8(), False),
        ]
    )
    assert table.to_pylist() == [
        {"time": 1.5, "sequence_id": 17, "robot_id": 10, "buffer_id": "custom-A", "event_kind": 0}
    ]
    _evidence("T08", schema=str(table.schema), rows=table.to_pylist())


def test_p1_5_t09_finalize_metadata(tmp_path: Path) -> None:
    directory = tmp_path / "complete"
    recorder = _run(directory)
    recorder.record_trajectory(12, 0, _segment(), 14)
    recorder.record_trajectory(13, 1, _segment(), 15)
    recorder.record_buffer_event(2, 0, 12, "B1", 0)
    assert not (directory / "COMPLETE.json").exists()
    assert sorted(path.suffix for path in directory.iterdir()) == [".json", ".partial", ".partial"]
    recorder.finalize(80)
    assert {path.name for path in directory.iterdir()} == {
        "metadata.json",
        "trajectories.parquet",
        "buffer_events.parquet",
        "COMPLETE.json",
    }
    metadata, marker = (_json(directory / name) for name in ("metadata.json", "COMPLETE.json"))
    for key, value in {
        "run_id": "verification-run",
        "root_seed": 570,
        "facility_id": "synthetic-facility-v1",
        "simulation_start": 0,
        "intended_end": 100,
        "configuration": {"robot_count": 2},
        "artifact_contract_version": 1,
        "table_schema_versions": {"trajectories": 1, "buffer_events": 1},
        "enabled_tables": ["trajectories", "buffer_events"],
    }.items():
        assert metadata[key] == value
    assert marker == {
        "artifact_contract_version": 1,
        "run_id": "verification-run",
        "actual_end_time": 80,
        "artifacts": {
            "metadata": "metadata.json",
            "trajectories": "trajectories.parquet",
            "buffer_events": "buffer_events.parquet",
        },
        "row_counts": {"trajectories": 2, "buffer_events": 1},
    }
    assert pq.read_table(directory / "trajectories.parquet").num_rows == 2
    assert pq.read_table(directory / "buffer_events.parquet").num_rows == 1
    with pytest.raises(FileExistsError):
        _run(directory)
    _evidence("T09", metadata=metadata, marker=marker)


def test_p1_5_t10_finalization_failure_and_abort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = tmp_path / "failed"
    recorder = _run(directory)
    recorder.record_trajectory(12, 0, _segment(), 14)
    recorder.record_buffer_event(2, 0, 12, "B1", 0)
    close = ParquetRecordWriter.close

    def fail_buffer(self: ParquetRecordWriter) -> None:
        if self.destination.name == "buffer_events.parquet":
            raise OSError("injected close failure")
        close(self)

    monkeypatch.setattr(ParquetRecordWriter, "close", fail_buffer)
    with pytest.raises(OSError, match="injected"):
        recorder.finalize(80)
    assert not (directory / "COMPLETE.json").exists()
    assert not (directory / "buffer_events.parquet").exists()
    original = (directory / "trajectories.parquet").read_bytes()
    with pytest.raises(FileExistsError):
        ParquetRecordWriter(directory / "trajectories.parquet", TRAJECTORY_SCHEMA)
    assert (directory / "trajectories.parquet").read_bytes() == original
    with pytest.raises(RuntimeError, match="aborted"):
        recorder.finalize(80)

    aborted = tmp_path / "aborted"
    stopped = _run(aborted)
    stopped.record_trajectory(12, 0, _segment(), 14)
    stopped.record_buffer_event(2, 0, 12, "B1", 0)
    stopped.abort()
    assert not (aborted / "COMPLETE.json").exists()
    assert not list(aborted.glob("*.parquet"))
    assert len(list(aborted.glob("*.partial"))) == 2
    _evidence(
        "T10",
        failed=sorted(path.name for path in directory.iterdir()),
        aborted=sorted(path.name for path in aborted.iterdir()),
    )


def test_p1_5_t11_enabled_empty_and_disabled(tmp_path: Path) -> None:
    for index, enabled in enumerate([("trajectories",), ("trajectories", "buffer_events"), ()]):
        directory = tmp_path / str(index)
        recorder = _run(directory, enabled)
        if index == 0:
            recorder.record_trajectory(12, 0, _segment(), 14)
        if "buffer_events" not in enabled:
            recorder.record_buffer_event(float("nan"), -1, -1, "ignored", 99)
        if "trajectories" not in enabled:
            recorder.record_trajectory(-1, 99, _segment(), -1)
        assert recorder.pending_rows == {name: int(index == 0) for name in enabled}
        recorder.finalize(80)
        assert _json(directory / "metadata.json")["enabled_tables"] == list(enabled)
        assert set(_json(directory / "COMPLETE.json")["row_counts"]) == set(enabled)
        for name, schema in [
            ("trajectories", TRAJECTORY_SCHEMA),
            ("buffer_events", BUFFER_EVENT_SCHEMA),
        ]:
            path = directory / f"{name}.parquet"
            assert path.exists() is (name in enabled)
            if name in enabled:
                table = pq.read_table(path)
                assert table.num_rows == int(index == 0) and table.schema == schema
        _evidence("T11", enabled=enabled, files=sorted(path.name for path in directory.iterdir()))


def test_p1_5_t12_independent_concurrent_processes(tmp_path: Path) -> None:
    child = """
import sys
from autonomy_at_scale.persistence import RunRecorder
from autonomy_at_scale.trajectory import TrajectorySegment
directory, offset = sys.argv[1], int(sys.argv[2])
run = RunRecorder(directory, run_id=str(offset), root_seed=0, facility_id="synthetic",
                  configuration={}, simulation_start=0, intended_end=1,
                  enabled_tables=("trajectories",), row_buffer_limit=64)
segment = TrajectorySegment(0, (0, 0), (0, 0), 1, 0)
for entity in range(offset, offset + 1000):
    run.record_trajectory(entity, 0, segment, 1)
run.finalize(1)
"""
    a, b = tmp_path / "a", tmp_path / "b"
    with (
        subprocess.Popen(
            [sys.executable, "-c", child, str(a), "0"], stderr=subprocess.PIPE
        ) as first,
        subprocess.Popen(
            [sys.executable, "-c", child, str(b), "1000"], stderr=subprocess.PIPE
        ) as second,
    ):
        for process in (first, second):
            _, stderr = process.communicate(timeout=60)
            assert process.returncode == 0, stderr.decode()
    for directory, offset in ((a, 0), (b, 1000)):
        ids = pq.read_table(directory / "trajectories.parquet", columns=["entity_id"])[
            0
        ].to_pylist()
        assert ids == list(range(offset, offset + 1000))
        marker = _json(directory / "COMPLETE.json")
        assert marker["run_id"] == str(offset) and marker["row_counts"] == {"trajectories": 1000}
        assert marker["artifacts"]["trajectories"] == "trajectories.parquet"
        assert not list(directory.glob("*.partial"))
        _evidence("T12", count=len(ids), first=ids[0], last=ids[-1], marker=marker)


def test_p1_5_t13_pending_bound_and_batch_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    table_refs = []
    native = pq.ParquetWriter

    class ObservedWriter(native):
        def write_table(self, table: pa.Table, row_group_size: int | None = None) -> None:
            table_refs.append(weakref.ref(table))
            super().write_table(table, row_group_size=row_group_size)

    monkeypatch.setattr(persistence.pq, "ParquetWriter", ObservedWriter)
    path = tmp_path / "bounded.parquet"
    with ParquetRecordWriter(path, SIMPLE, row_buffer_limit=128) as writer:
        for i in range(100_000):
            writer.append({"identifier": i, "value": i / 2})
            assert writer.pending_rows <= 128
    assert writer.peak_pending_rows == 128 and writer.rows_written == 100_000
    gc.collect()
    assert len(table_refs) == 782 and all(ref() is None for ref in table_refs)
    assert _groups(path) == [128] * 781 + [32]
    with pq.ParquetFile(path) as artifact:
        assert artifact.metadata.num_rows == 100_000
        assert artifact.read_row_group(0).to_pylist()[0] == {"identifier": 0, "value": 0}
        assert artifact.read_row_group(781).to_pylist()[-1] == {
            "identifier": 99999,
            "value": 49999.5,
        }
        checksum = sum(
            sum(batch.column(0).to_pylist())
            for batch in artifact.iter_batches(batch_size=4096, columns=["identifier"])
        )
    assert checksum == 4_999_950_000
    _evidence(
        "T13",
        full_groups=781,
        full_group_size=128,
        last_group_size=32,
        checksum=checksum,
        pending_peak=writer.peak_pending_rows,
        tables_released=len(table_refs),
    )


def test_p1_5_t14_deliberate_schema_extension(tmp_path: Path) -> None:
    a = pa.schema([pa.field("identifier", pa.int64())])
    b = a.append(pa.field("additional_metric", pa.float64()))
    with (
        ParquetRecordWriter(tmp_path / "a.parquet", a) as first,
        ParquetRecordWriter(tmp_path / "b.parquet", b) as second,
    ):
        first.append({"identifier": 1})
        with pytest.raises(ValueError, match="unexpected"):
            first.append({"identifier": 2, "additional_metric": 3.25})
        second.append({"identifier": 2, "additional_metric": 3.25})
    first_table, second_table = (pq.read_table(tmp_path / f"{name}.parquet") for name in ("a", "b"))
    assert first_table.schema == a and second_table.schema == b
    assert first_table.to_pylist() == [{"identifier": 1}]
    assert second_table.to_pylist() == [{"identifier": 2, "additional_metric": 3.25}]
    _evidence("T14", A=str(first_table.schema), B=str(second_table.schema))


def test_competing_standalone_writers_cannot_overwrite(tmp_path: Path) -> None:
    path = tmp_path / "race.parquet"
    first, second = (ParquetRecordWriter(path, SIMPLE) for _ in range(2))
    assert first.partial_path != second.partial_path
    first.append({"identifier": 1, "value": 1.0})
    second.append({"identifier": 2, "value": 2.0})
    first.close()
    with pytest.raises(FileExistsError):
        second.close()
    assert pq.read_table(path).to_pylist() == [{"identifier": 1, "value": 1.0}]
    assert second.partial_path.exists()


def test_automatic_flush_failure_cannot_finalize_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = tmp_path / "write-failed"

    def fail(*args: Any, **kwargs: Any) -> None:
        raise OSError("injected write failure")

    monkeypatch.setattr(pq.ParquetWriter, "write_table", fail)
    run = RunRecorder(
        directory,
        run_id="failed",
        root_seed=0,
        facility_id="test",
        configuration={},
        simulation_start=0,
        intended_end=20,
        enabled_tables=("trajectories",),
        row_buffer_limit=1,
    )
    with pytest.raises(OSError, match="injected write failure"):
        run.record_trajectory(1, 0, _segment(), 14)
    with pytest.raises(RuntimeError, match="aborted"):
        run.finalize(20)
    assert not (directory / "COMPLETE.json").exists()
    assert not (directory / "trajectories.parquet").exists()


def test_buffer_ids_can_be_taken_from_accepted_facility(tmp_path: Path) -> None:
    from autonomy_at_scale.facility import build_facility

    ids = frozenset(buffer.identifier for buffer in build_facility().buffers)
    directory = tmp_path / "facility-ids"
    run = _run(directory, ("buffer_events",), buffer_ids=ids)
    for sequence, name in enumerate(sorted(ids)):
        run.record_buffer_event(0, sequence, sequence, name, 0)
    run.finalize(0)
    assert pq.read_table(directory / "buffer_events.parquet")["buffer_id"].to_pylist() == sorted(
        ids
    )
