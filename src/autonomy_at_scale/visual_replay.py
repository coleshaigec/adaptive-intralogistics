"""Read and reconstruct a completed run without executing simulation code."""

import json
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from autonomy_at_scale.facility_provenance import (
    FACILITY_FINGERPRINT_VERSION,
    facility_export_fingerprint,
)
from autonomy_at_scale.persistence import (
    ARTIFACT_CONTRACT_VERSION,
    BUFFER_EVENT_SCHEMA,
    BUFFER_EVENT_SCHEMA_VERSION,
    COMMUNICATION_SCHEMA,
    CONTACT_EPISODE_SCHEMA,
    EXECUTION_SCHEMA,
    MEMBERSHIP_ENTRY,
    MEMBERSHIP_EXIT,
    PASSAGE_VIOLATION_SCHEMA,
    PRODUCTION_SCHEMA,
    TRAJECTORY_SCHEMA,
    TRAJECTORY_SCHEMA_VERSION,
    WORKFORCE_SCHEMA,
)

type Entity = tuple[int, int]
type Rows = Iterable[dict[str, Any]]


@dataclass(frozen=True, slots=True)
class Motion:
    generation: int
    start: float
    end: float
    x: float
    y: float
    vx: float
    vy: float

    def position(self, time: float) -> tuple[float, float]:
        return self.x + self.vx * (time - self.start), self.y + self.vy * (time - self.start)


@dataclass(frozen=True, slots=True)
class Track:
    segments: tuple[Motion, ...]
    starts: tuple[float, ...]
    terminal: Motion | None

    def at(self, time: float, horizon: float) -> Motion | None:
        if time == horizon:
            return self.terminal
        index = bisect_right(self.starts, time) - 1
        if index >= 0 and time < self.segments[index].end:
            return self.segments[index]
        return None


@dataclass(frozen=True, slots=True)
class Episode:
    start: float
    end: float
    subjects: tuple[Entity, ...] = ()
    resource: str | None = None
    closed_end: bool = True

    def active(self, time: float) -> bool:
        return time < self.end or (self.closed_end and time == self.end)


class EpisodeIndex:
    def __init__(self, episodes: Iterable[Episode]) -> None:
        self.episodes = sorted(episodes, key=lambda episode: episode.start)
        self.starts = [episode.start for episode in self.episodes]
        self.max_ends = []
        latest = float("-inf")
        for episode in self.episodes:
            latest = max(latest, episode.end)
            self.max_ends.append(latest)

    def at(self, time: float) -> tuple[int, tuple[Episode, ...]]:
        count = bisect_right(self.starts, time)
        active = []
        for index in range(count - 1, -1, -1):
            if self.max_ends[index] < time:
                break
            episode = self.episodes[index]
            if episode.active(time):
                active.append(episode)
        return count, tuple(active)


@dataclass(frozen=True, slots=True)
class Frame:
    positions: dict[Entity, tuple[float, float]]
    occupancy: dict[str, int]
    contacts: tuple[Episode, ...]
    passages: tuple[Episode, ...]
    contact_count: int | None
    passage_count: int | None


class Replay:
    """In-memory indexes over persisted rows. Frames can be requested in any order."""

    def __init__(
        self,
        start: float,
        horizon: float,
        trajectories: Rows,
        membership: Rows,
        capacities: dict[str, int],
        contacts: Rows | None = None,
        passages: Rows | None = None,
    ) -> None:
        if not isfinite(start) or not isfinite(horizon) or not 0 <= start <= horizon:
            raise ValueError("invalid run time bounds")
        self.start, self.horizon = start, horizon
        self.capacities = dict(capacities)
        by_entity: dict[Entity, list[Motion]] = defaultdict(list)
        for row in trajectories:
            identity = row["entity_kind"], row["entity_id"]
            segment = Motion(
                *(row[k] for k in ("generation", "t_start", "t_end", "x0", "y0", "vx", "vy"))
            )
            if (
                identity[0] not in (0, 1)
                or identity[1] < 0
                or segment.generation < 0
                or not start <= segment.start <= segment.end <= horizon
                or not all(
                    isfinite(value) for value in (segment.x, segment.y, segment.vx, segment.vy)
                )
            ):
                raise ValueError("invalid trajectory record")
            by_entity[identity].append(segment)
        self.tracks = {}
        for identity, records in by_entity.items():
            segments = tuple(sorted((s for s in records if s.start < s.end), key=lambda s: s.start))
            if len({s.generation for s in records}) != len(records) or any(
                left.end > right.start for left, right in zip(segments, segments[1:], strict=False)
            ):
                raise ValueError(f"overlapping or duplicate trajectory for {identity}")
            terminal = max(
                (s for s in records if s.end == horizon),
                key=lambda s: (s.start, s.generation),
                default=None,
            )
            self.tracks[identity] = Track(segments, tuple(s.start for s in segments), terminal)
        self._membership, self._counts = self._index_membership(membership)
        self._contacts = (
            None
            if contacts is None
            else EpisodeIndex(
                Episode(
                    r["t_start"],
                    r["t_end"],
                    (
                        (r["entity_a_kind"], r["entity_a_id"]),
                        (r["entity_b_kind"], r["entity_b_id"]),
                    ),
                )
                for r in contacts
            )
        )
        self._passages = (
            None
            if passages is None
            else EpisodeIndex(
                Episode(
                    r["t_start"],
                    r["t_end"],
                    resource=r["resource_id"],
                    closed_end=r["horizon_censored"],
                )
                for r in passages
            )
        )

    def _index_membership(self, rows: Rows):
        counts: dict[str, tuple[list[float], list[int]]] = {
            name: ([], []) for name in self.capacities
        }
        history: dict[int, tuple[list[float], list[bool]]] = defaultdict(lambda: ([], []))
        members: dict[int, str] = {}
        totals: dict[str, int] = dict.fromkeys(self.capacities, 0)
        sequences = set()
        for row in sorted(rows, key=lambda row: (row["time"], row["sequence_id"])):
            time, sequence, robot, buffer, kind = (
                row[k] for k in ("time", "sequence_id", "robot_id", "buffer_id", "event_kind")
            )
            if not self.start <= time <= self.horizon or sequence < 0 or sequence in sequences:
                raise ValueError("invalid membership timestamp or sequence")
            sequences.add(sequence)
            if robot < 0 or buffer not in self.capacities:
                raise ValueError("invalid membership robot or buffer")
            if kind == MEMBERSHIP_ENTRY:
                if robot in members:
                    raise ValueError(f"robot {robot} already has a buffer membership")
                members[robot] = buffer
                totals[buffer] += 1
                if totals[buffer] > self.capacities[buffer]:
                    raise ValueError(f"buffer {buffer} exceeds logical capacity")
            elif kind == MEMBERSHIP_EXIT and members.get(robot) == buffer:
                del members[robot]
                totals[buffer] -= 1
            else:
                raise ValueError(f"invalid membership exit or event kind for robot {robot}")
            history[robot][0].append(time)
            history[robot][1].append(kind == MEMBERSHIP_ENTRY)
            counts[buffer][0].append(time)
            counts[buffer][1].append(totals[buffer])
        return dict(history), counts

    def frame(self, time: float) -> Frame:
        if not self.start <= time <= self.horizon:
            raise ValueError(f"requested time must be within [{self.start}, {self.horizon}]")
        positions = {}
        for identity, track in self.tracks.items():
            if identity[0] == 0 and identity[1] in self._membership:
                times, values = self._membership[identity[1]]
                index = bisect_right(times, time) - 1
                if index >= 0 and values[index]:
                    continue
            segment = track.at(time, self.horizon)
            if segment is not None:
                positions[identity] = segment.position(time)
        occupancy = {}
        for name, (times, values) in self._counts.items():
            index = bisect_right(times, time) - 1
            occupancy[name] = values[index] if index >= 0 else 0
        contacts, active_contacts = self._contacts.at(time) if self._contacts else (None, ())
        passages, active_passages = self._passages.at(time) if self._passages else (None, ())
        return Frame(positions, occupancy, active_contacts, active_passages, contacts, passages)


def _json_file(path: Path) -> dict[str, Any]:
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"cannot read {path.name}: {error}") from error
    if not isinstance(content, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return content


def load_run(directory: Path) -> tuple[Replay, dict[str, Any]]:
    """Validate the accepted contract and return indexed replay and exact exported geometry."""
    marker = _json_file(directory / "COMPLETE.json")
    metadata = _json_file(directory / "metadata.json")
    if (
        any(
            item.get("artifact_contract_version") != ARTIFACT_CONTRACT_VERSION
            for item in (metadata, marker)
        )
        or not metadata.get("run_id")
        or metadata["run_id"] != marker.get("run_id")
    ):
        raise ValueError("incompatible run contract or run identity")
    try:
        artifacts = marker["artifacts"]
        enabled = set(metadata["enabled_tables"])
        versions = metadata["table_schema_versions"]
        start, horizon = metadata["simulation_start"], marker["actual_end_time"]
        if not start <= horizon <= metadata["intended_end"]:
            raise ValueError("completed run horizon is outside intended bounds")
        if not {"trajectories", "buffer_events"} <= enabled:
            raise ValueError("trajectory and buffer recording must both be enabled")
        schemas = {
            "trajectories": (TRAJECTORY_SCHEMA_VERSION, TRAJECTORY_SCHEMA),
            "buffer_events": (BUFFER_EVENT_SCHEMA_VERSION, BUFFER_EVENT_SCHEMA),
            "contact_episodes": (1, CONTACT_EPISODE_SCHEMA),
            "passage_violations": (1, PASSAGE_VIOLATION_SCHEMA),
            "workforce": (1, WORKFORCE_SCHEMA),
            "communication": (1, COMMUNICATION_SCHEMA),
            "production": (1, PRODUCTION_SCHEMA),
            "execution": (1, EXECUTION_SCHEMA),
        }
        if enabled - schemas.keys():
            raise ValueError("unknown enabled artifact table")
        if (
            set(artifacts) != enabled | {"metadata", "facility"}
            or set(marker["row_counts"]) != enabled
        ):
            raise ValueError("completion manifest does not match enabled tables")
        for key, filename in {
            "metadata": "metadata.json",
            "facility": "facility.json",
            **{name: f"{name}.parquet" for name in enabled},
        }.items():
            if artifacts.get(key) != filename or not (directory / filename).is_file():
                raise ValueError(f"missing required artifact {filename}")
        export = (directory / "facility.json").read_bytes()
        if facility_export_fingerprint(export) != metadata.get("facility_fingerprint"):
            raise ValueError("facility fingerprint does not match recorded export")
        specification = json.loads(export)
        if (
            metadata.get("facility_fingerprint_version") != FACILITY_FINGERPRINT_VERSION
            or specification["version"] != FACILITY_FINGERPRINT_VERSION
        ):
            raise ValueError("incompatible facility fingerprint version")
        geometry = specification["facility"]
        capacities = {item["identifier"]: item["capacity"] for item in geometry["buffers"]}
        if any(type(value) is not int or value < 1 for value in capacities.values()):
            raise ValueError("invalid exported buffer capacity")
        tables = {}
        for name in sorted(enabled):
            version, schema = schemas[name]
            table = pq.read_table(directory / artifacts[name])
            if versions.get(name) != version or not schema.equals(table.schema):
                raise ValueError(f"incompatible schema for {name}")
            if table.num_rows != marker["row_counts"].get(name):
                raise ValueError(f"completion row count mismatch for {name}")
            if name not in ("workforce", "communication", "production", "execution"):
                tables[name] = table.to_pylist()
        off = metadata.get("configuration", {}).get("diagnostic_mode") == "off"
        return Replay(
            start,
            horizon,
            tables["trajectories"],
            tables["buffer_events"],
            capacities,
            None if off else tables.get("contact_episodes"),
            None if off else tables.get("passage_violations"),
        ), geometry
    except (KeyError, TypeError, AttributeError, OSError) as error:
        raise ValueError(f"invalid completed-run artifact manifest: {error}") from error
