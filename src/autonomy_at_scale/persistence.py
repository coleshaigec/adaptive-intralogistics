"""Bounded, append-order Parquet recording for independent simulation replications."""

from __future__ import annotations

import json
import os
import platform
from collections.abc import Collection, Mapping
from contextlib import ExitStack, suppress
from math import isfinite
from numbers import Integral, Real
from pathlib import Path
from tempfile import mkstemp
from types import TracebackType
from typing import TYPE_CHECKING, Self

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from autonomy_at_scale.trajectory import TrajectorySegment

if TYPE_CHECKING:
    from autonomy_at_scale.facility import Facility

ARTIFACT_CONTRACT_VERSION = 1
TRAJECTORY_SCHEMA_VERSION = 1
BUFFER_EVENT_SCHEMA_VERSION = 1
ROBOT = 0
PEDESTRIAN = 1
MEMBERSHIP_ENTRY = 0
MEMBERSHIP_EXIT = 1

TRAJECTORY_SCHEMA = pa.schema(
    [
        pa.field("entity_id", pa.int64(), nullable=False),
        pa.field("entity_kind", pa.int8(), nullable=False),
        pa.field("generation", pa.int64(), nullable=False),
        pa.field("t_start", pa.float64(), nullable=False),
        pa.field("t_end", pa.float64(), nullable=False),
        pa.field("x0", pa.float64(), nullable=False),
        pa.field("y0", pa.float64(), nullable=False),
        pa.field("vx", pa.float64(), nullable=False),
        pa.field("vy", pa.float64(), nullable=False),
    ]
)

BUFFER_EVENT_SCHEMA = pa.schema(
    [
        pa.field("time", pa.float64(), nullable=False),
        pa.field("sequence_id", pa.int64(), nullable=False),
        pa.field("robot_id", pa.int64(), nullable=False),
        pa.field("buffer_id", pa.string(), nullable=False),
        pa.field("event_kind", pa.int8(), nullable=False),
    ]
)

CONTACT_EPISODE_SCHEMA = pa.schema(
    [
        pa.field("entity_a_kind", pa.int8(), nullable=False),
        pa.field("entity_a_id", pa.int64(), nullable=False),
        pa.field("entity_b_kind", pa.int8(), nullable=False),
        pa.field("entity_b_id", pa.int64(), nullable=False),
        pa.field("t_start", pa.float64(), nullable=False),
        pa.field("t_end", pa.float64(), nullable=False),
        pa.field("duration", pa.float64(), nullable=False),
        pa.field("min_separation", pa.float64(), nullable=False),
        pa.field("required_separation", pa.float64(), nullable=False),
        pa.field("termination_reason", pa.int8(), nullable=False),
    ]
)
PASSAGE_VIOLATION_SCHEMA = pa.schema(
    [
        pa.field("resource_id", pa.string(), nullable=False),
        pa.field("t_start", pa.float64(), nullable=False),
        pa.field("t_end", pa.float64(), nullable=False),
        pa.field("duration", pa.float64(), nullable=False),
        pa.field("peak_occupancy", pa.int64(), nullable=False),
        pa.field("horizon_censored", pa.bool_(), nullable=False),
    ]
)

WORKFORCE_SCHEMA = pa.schema(
    [
        pa.field("time", pa.float64(), nullable=False),
        pa.field("observation", pa.string(), nullable=False),
        pa.field("trip_id", pa.int64(), nullable=True),
        pa.field("pedestrian_id", pa.int64(), nullable=True),
        pa.field("origin", pa.string(), nullable=True),
        pa.field("destination", pa.string(), nullable=True),
        pa.field("active", pa.int64(), nullable=False),
        *(
            pa.field(name, pa.int64(), nullable=False)
            for name in (
                "receiving",
                "A",
                "B",
                "C",
                "D",
                "dispatch",
                "break_room",
                "staff_entrance",
            )
        ),
    ]
)

COMMUNICATION_SCHEMA = pa.schema(
    [
        *(
            pa.field(name, pa.string(), nullable=False)
            for name in ("source", "recipient", "stream", "kind", "observation")
        ),
        pa.field("sequence", pa.int64(), nullable=False),
        pa.field("generated", pa.float64(), nullable=False),
        pa.field("available", pa.float64(), nullable=False),
    ]
)

EXECUTION_SCHEMA = pa.schema(
    [
        pa.field("time", pa.float64(), nullable=False),
        pa.field("outcome", pa.string(), nullable=False),
        pa.field("robot", pa.int64(), nullable=True),
        pa.field("commitment", pa.int64(), nullable=True),
        pa.field("edge", pa.string(), nullable=True),
        pa.field("reason", pa.string(), nullable=True),
    ]
)

PRODUCTION_SCHEMA = pa.schema(
    [
        pa.field("time", pa.float64(), nullable=False),
        pa.field("outcome", pa.string(), nullable=False),
        *(
            pa.field(name, pa.int64(), nullable=True)
            for name in ("job", "step", "request", "robot")
        ),
        *(
            pa.field(name, pa.string(), nullable=True)
            for name in ("station", "origin", "destination")
        ),
        *(
            pa.field(name, pa.float64(), nullable=True)
            for name in (
                "deadline",
                "original_deadline",
                "release",
                "holding",
                "lateness",
                "detail",
                "holding_rate",
                "lateness_weight",
                "queue_wait",
                "loaded_distance",
                "unloaded_distance",
            )
        ),
    ]
)

type Scalar = bool | int | float | str | None
type JSONValue = None | bool | int | float | str | list[JSONValue] | dict[str, JSONValue]


def _integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    return int(value)


def _real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if isinstance(value, Integral) and int(result) != int(value):
        raise ValueError(f"{name} cannot be represented exactly as float64")
    return result


def _nonnegative_integer(value: object, name: str) -> int:
    value = _integer(value, name)
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


def _time(value: object, name: str) -> float:
    time = _real(value, name)
    if not isfinite(time) or time < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return time


def _integer_ranges(schema: pa.Schema) -> dict[str, tuple[int, int]]:
    ranges = {}
    for field in schema:
        dtype = field.type
        if pa.types.is_integer(dtype):
            if pa.types.is_unsigned_integer(dtype):
                ranges[field.name] = (0, (1 << dtype.bit_width) - 1)
            else:
                half = 1 << (dtype.bit_width - 1)
                ranges[field.name] = (-half, half - 1)
        elif not (
            pa.types.is_float64(dtype)
            or pa.types.is_boolean(dtype)
            or pa.types.is_string(dtype)
            or pa.types.is_large_string(dtype)
        ):
            raise TypeError(f"{field.name}: unsupported flat scalar Arrow type {dtype}")
    return ranges


class ParquetRecordWriter:
    """Append flat scalar observations and publish once on successful close.

    Supported types are Arrow integers, float64, boolean, string and large_string.
    Rejected observations leave the writer open. Conversion, writing or publication
    failures abort it. Explicit abort discards pending rows and retains the unique
    partial file for diagnostics. Close and abort are idempotent in their terminal
    states; append and flush require an open writer.
    """

    def __init__(
        self,
        destination: str | os.PathLike[str],
        schema: pa.Schema,
        row_buffer_limit: int = 8192,
        compression: str | None = "zstd",
        compression_level: int | None = 1,
    ) -> None:
        limit = _integer(row_buffer_limit, "row_buffer_limit")
        if limit <= 0:
            raise ValueError("row_buffer_limit must be positive")
        if len(schema) == 0 or len(set(schema.names)) != len(schema):
            raise ValueError("schema must contain uniquely named fields")
        self._integer_bounds = _integer_ranges(schema)
        self._fields = {field.name: field for field in schema}
        self._schema = schema
        self._limit = limit
        self.destination = Path(destination)
        if os.path.lexists(self.destination):
            raise FileExistsError(self.destination)
        descriptor, name = mkstemp(
            dir=self.destination.parent, prefix=f".{self.destination.name}.", suffix=".partial"
        )
        os.close(descriptor)
        self.partial_path = Path(name)
        self._pending: list[dict[str, Scalar]] = []
        self._peak_pending = 0
        self._written = 0
        self._state = "open"
        self._writer = pq.ParquetWriter(
            self.partial_path,
            schema,
            compression="none" if compression is None else compression,
            compression_level=None if compression is None else compression_level,
        )

    @property
    def pending_rows(self) -> int:
        return len(self._pending)

    @property
    def peak_pending_rows(self) -> int:
        return self._peak_pending

    @property
    def rows_written(self) -> int:
        """Number of rows handed successfully to the Parquet writer."""
        return self._written

    def _require_open(self) -> None:
        if self._state != "open":
            raise RuntimeError(f"writer is {self._state}")

    def append(self, record: Mapping[str, object]) -> None:
        self._require_open()
        unexpected = record.keys() - self._fields.keys()
        if unexpected:
            raise ValueError(f"unexpected fields: {unexpected}")
        snapshot: dict[str, Scalar] = {}
        for name, field in self._fields.items():
            value = record.get(name)
            if value is None:
                if not field.nullable:
                    raise ValueError(f"{name} must be present and non-null")
                snapshot[name] = None
            elif name in self._integer_bounds:
                integer = _integer(value, name)
                low, high = self._integer_bounds[name]
                if not low <= integer <= high:
                    raise ValueError(f"{name} outside range of {field.type}")
                snapshot[name] = integer
            elif pa.types.is_float64(field.type):
                snapshot[name] = _real(value, name)
            elif pa.types.is_boolean(field.type):
                if not isinstance(value, bool):
                    raise TypeError(f"{name} must be a Boolean")
                snapshot[name] = value
            else:
                if not isinstance(value, str):
                    raise TypeError(f"{name} must be a string")
                text = str(value)
                text.encode("utf-8")  # Reject invalid Unicode before accepting a row.
                snapshot[name] = text

        self._pending.append(snapshot)
        self._peak_pending = max(self._peak_pending, len(self._pending))
        if len(self._pending) == self._limit:
            self.flush()

    def flush(self) -> None:
        self._require_open()
        if not self._pending:
            return
        try:
            table = pa.Table.from_pylist(self._pending, schema=self._schema)
            self._writer.write_table(table, row_group_size=len(self._pending))
        except BaseException:
            with suppress(Exception):
                self.abort()
            raise
        self._written += len(self._pending)
        self._pending.clear()

    def close(self) -> None:
        if self._state == "closed":
            return
        self._require_open()
        try:
            self.flush()
            self._writer.close()
            # Same-directory hard link creates the final name without replacing any file.
            os.link(self.partial_path, self.destination)
        except BaseException:
            with suppress(Exception):
                self.abort()
            raise
        self._state = "closed"
        # Publication has succeeded. A cleanup failure leaves a distinguishable partial.
        with suppress(OSError):
            self.partial_path.unlink()

    def abort(self) -> None:
        if self._state != "open":
            return
        self._state = "aborted"
        self._pending.clear()
        self._writer.close()

    def __enter__(self) -> Self:
        self._require_open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if exc_type is None:
            self.close()
        else:
            with suppress(Exception):
                self.abort()


def trajectory_record(
    entity_id: int, entity_kind: int, segment: TrajectorySegment, realized_end_time: float
) -> dict[str, Scalar]:
    """Capture a realized interval without changing the original segment."""
    identifier = _nonnegative_integer(entity_id, "entity_id")
    kind = _integer(entity_kind, "entity_kind")
    if kind not in (ROBOT, PEDESTRIAN):
        raise ValueError("unknown entity kind")
    end = _time(realized_end_time, "realized_end_time")
    if not segment.t0 <= end <= segment.t_end:
        raise ValueError("realized_end_time is outside the segment")
    x, y = segment.x0
    vx, vy = segment.velocity
    if not all(map(isfinite, (segment.t0, x, y, vx, vy))):
        raise ValueError("trajectory quantities must be finite")
    return {
        "entity_id": identifier,
        "entity_kind": kind,
        "generation": segment.generation,
        "t_start": segment.t0,
        "t_end": end,
        "x0": x,
        "y0": y,
        "vx": vx,
        "vy": vy,
    }


def _write_json(path: Path, text: str) -> None:
    """Publish JSON in the directory owned exclusively by this recorder."""
    partial = path.with_suffix(".json.partial")
    with partial.open("x", encoding="utf-8") as stream:
        stream.write(text)
    partial.rename(path)


def _json_text(value: object) -> str:
    return json.dumps(value, indent=2, allow_nan=False) + "\n"


class RunRecorder:
    """Own a new replication directory and its enabled recording tables.

    Disabled table calls are no-ops while open. Successful finalization publishes
    COMPLETE.json last. Failed finalization aborts the run, leaving any Parquet
    files already closed and published distinguishable by the missing marker.
    """

    def __init__(
        self,
        directory: str | os.PathLike[str],
        *,
        run_id: str,
        root_seed: int,
        facility_id: str,
        configuration: Mapping[str, JSONValue],
        simulation_start: float,
        intended_end: float,
        enabled_tables: Collection[str] = ("trajectories", "buffer_events"),
        buffer_ids: frozenset[str] = frozenset(),
        git_revision: str | None = None,
        facility: Facility | None = None,
        row_buffer_limit: int = 8192,
        compression: str | None = "zstd",
        compression_level: int | None = 1,
    ) -> None:
        for value, name in ((run_id, "run_id"), (facility_id, "facility_id")):
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a nonempty string")
        self._run_id = run_id
        self._start = _time(simulation_start, "simulation_start")
        intended = _time(intended_end, "intended_end")
        if intended < self._start:
            raise ValueError("intended_end precedes simulation_start")
        self._facility = facility
        self._next_buffer_sequence = 0
        self._intended_end = intended
        self._attached = False
        provenance = {}
        export = None
        if facility is not None:
            from autonomy_at_scale.facility_provenance import (
                FACILITY_FINGERPRINT_VERSION,
                facility_export,
                facility_export_fingerprint,
            )

            export = facility_export(facility)
            provenance = {
                "facility_fingerprint": facility_export_fingerprint(export),
                "facility_fingerprint_version": FACILITY_FINGERPRINT_VERSION,
            }
            buffer_ids = frozenset(buffer.identifier for buffer in facility.buffers)
        self._buffer_ids = frozenset(buffer_ids)
        if any(
            not isinstance(identifier, str) or not identifier for identifier in self._buffer_ids
        ):
            raise ValueError("buffer IDs must be nonempty strings")
        schemas = {
            "trajectories": TRAJECTORY_SCHEMA,
            "buffer_events": BUFFER_EVENT_SCHEMA,
            "contact_episodes": CONTACT_EPISODE_SCHEMA,
            "passage_violations": PASSAGE_VIOLATION_SCHEMA,
            "workforce": WORKFORCE_SCHEMA,
            "communication": COMMUNICATION_SCHEMA,
            "production": PRODUCTION_SCHEMA,
            "execution": EXECUTION_SCHEMA,
        }
        requested = set(enabled_tables)
        if requested - schemas.keys():
            raise ValueError(f"unknown tables: {requested - schemas.keys()}")
        enabled = [name for name in schemas if name in requested]
        metadata = _json_text(
            {
                "artifact_contract_version": ARTIFACT_CONTRACT_VERSION,
                "table_schema_versions": {
                    "trajectories": TRAJECTORY_SCHEMA_VERSION,
                    "buffer_events": BUFFER_EVENT_SCHEMA_VERSION,
                    **{
                        name: 1
                        for name in (
                            "contact_episodes",
                            "passage_violations",
                            "workforce",
                            "communication",
                            "production",
                            "execution",
                        )
                        if name in requested
                    },
                },
                "run_id": run_id,
                "root_seed": _nonnegative_integer(root_seed, "root_seed"),
                "facility_id": facility_id,
                **provenance,
                "configuration": dict(configuration),
                "simulation_start": self._start,
                "intended_end": intended,
                "enabled_tables": enabled,
                "python_version": platform.python_version(),
                "pyarrow_version": pa.__version__,
                "numpy_version": np.__version__,
                "operating_system": platform.system(),
                "machine_architecture": platform.machine(),
                **({"git_revision": git_revision} if git_revision is not None else {}),
            }
        )
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self._state = "open"
        self._writers: dict[str, ParquetRecordWriter] = {}
        try:
            _write_json(self.directory / "metadata.json", metadata)
            if export is not None:
                (self.directory / "facility.json").write_bytes(export)
            for name in enabled:
                self._writers[name] = ParquetRecordWriter(
                    self.directory / f"{name}.parquet",
                    schemas[name],
                    row_buffer_limit,
                    compression,
                    compression_level,
                )
        except BaseException:
            with suppress(Exception):
                self.abort()
            raise

    @property
    def pending_rows(self) -> dict[str, int]:
        return {name: writer.pending_rows for name, writer in self._writers.items()}

    @property
    def peak_pending_rows(self) -> dict[str, int]:
        return {name: writer.peak_pending_rows for name, writer in self._writers.items()}

    def _require_open(self) -> None:
        if self._state != "open":
            raise RuntimeError(f"run is {self._state}")

    def attach_execution(self, start: float, horizon: float, facility: Facility | None) -> None:
        """Bind one engine with the same horizon and static facility."""
        self._require_open()
        if self._attached or (start, horizon) != (self._start, self._intended_end):
            raise ValueError("recorder already attached or execution horizon differs")
        if facility is not self._facility:
            raise ValueError("recorder and execution must share the facility instance")
        self._attached = True

    def record_membership(self, time: float, robot_id: int, buffer_id: str, entered: bool) -> None:
        """Use arrival order in this artifact, independently of the event calendar."""
        self._require_open()
        if "buffer_events" in self._writers:
            self.record_buffer_event(
                time,
                self._next_buffer_sequence,
                robot_id,
                buffer_id,
                MEMBERSHIP_ENTRY if entered else MEMBERSHIP_EXIT,
            )
            self._next_buffer_sequence += 1

    def record_trajectory(
        self, entity_id: int, entity_kind: int, segment: TrajectorySegment, realized_end_time: float
    ) -> None:
        self._require_open()
        writer = self._writers.get("trajectories")
        if writer is not None:
            writer.append(trajectory_record(entity_id, entity_kind, segment, realized_end_time))

    def record_buffer_event(
        self, time: float, sequence_id: int, robot_id: int, buffer_id: str, event_kind: int
    ) -> None:
        self._require_open()
        writer = self._writers.get("buffer_events")
        if writer is None:
            return
        kind = _integer(event_kind, "event_kind")
        if kind not in (MEMBERSHIP_ENTRY, MEMBERSHIP_EXIT):
            raise ValueError("unknown buffer event kind")
        if not isinstance(buffer_id, str) or buffer_id not in self._buffer_ids:
            raise ValueError("unknown buffer ID")
        writer.append(
            {
                "time": _time(time, "time"),
                "sequence_id": _nonnegative_integer(sequence_id, "sequence_id"),
                "robot_id": _nonnegative_integer(robot_id, "robot_id"),
                "buffer_id": buffer_id,
                "event_kind": kind,
            }
        )

    def record_contact_episode(self, record: Mapping[str, Scalar]) -> None:
        self._require_open()
        writer = self._writers.get("contact_episodes")
        if writer is not None:
            writer.append(record)

    def record_passage_violation(self, record: Mapping[str, Scalar]) -> None:
        self._require_open()
        writer = self._writers.get("passage_violations")
        if writer is not None:
            writer.append(record)

    def record_workforce(self, record: Mapping[str, Scalar]) -> None:
        self._require_open()
        writer = self._writers.get("workforce")
        if writer is not None:
            writer.append(record)

    def record_communication(self, record: Mapping[str, Scalar]) -> None:
        self._require_open()
        writer = self._writers.get("communication")
        if writer is not None:
            writer.append(record)

    def record_production(self, record: Mapping[str, Scalar]) -> None:
        self._require_open()
        writer = self._writers.get("production")
        if writer is not None:
            writer.append(record)

    def record_execution(self, record: Mapping[str, Scalar]) -> None:
        self._require_open()
        writer = self._writers.get("execution")
        if writer is not None:
            writer.append(record)

    def finalize(self, actual_end_time: float) -> None:
        self._require_open()
        actual_end = _time(actual_end_time, "actual_end_time")
        if actual_end < self._start:
            raise ValueError("actual_end_time precedes simulation_start")
        try:
            for writer in self._writers.values():
                writer.close()
            artifacts = {"metadata": "metadata.json"}
            if self._facility is not None:
                artifacts["facility"] = "facility.json"
            for name, writer in self._writers.items():
                artifacts[name] = writer.destination.name
            for filename in artifacts.values():
                if not (self.directory / filename).is_file():
                    raise FileNotFoundError(self.directory / filename)
            _write_json(
                self.directory / "COMPLETE.json",
                _json_text(
                    {
                        "artifact_contract_version": ARTIFACT_CONTRACT_VERSION,
                        "run_id": self._run_id,
                        "actual_end_time": actual_end,
                        "artifacts": artifacts,
                        "row_counts": {
                            name: writer.rows_written for name, writer in self._writers.items()
                        },
                    }
                ),
            )
        except BaseException:
            with suppress(Exception):
                self.abort()
            raise
        self._state = "finalized"

    def abort(self) -> None:
        if self._state != "open":
            return
        self._state = "aborted"
        with ExitStack() as cleanup:
            for writer in self._writers.values():
                cleanup.callback(writer.abort)
