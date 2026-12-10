import json
from collections import defaultdict
from hashlib import sha256
from math import dist, hypot

import pytest

from autonomy_at_scale.des import PEDESTRIAN, ROBOT, WAYPOINT_TOLERANCE
from autonomy_at_scale.facility import build_facility
from autonomy_at_scale.physical_diagnostics import DiagnosticMode
from autonomy_at_scale.recorded_scenario import DETAILED_TABLES, HORIZON, run_scenario
from test_des_recording import rows


def point(record, time):
    elapsed = time - record["t_start"]
    return record["x0"] + elapsed * record["vx"], record["y0"] + elapsed * record["vy"]


def marker(path):
    return json.loads((path / "COMPLETE.json").read_text())


def test_p2_1c_t25_reconstruct_actual_facility(tmp_path):
    observed = []
    for name in ("first", "second"):
        path = tmp_path / name
        result = run_scenario(path)
        complete = marker(path)
        configuration = json.loads((path / "metadata.json").read_text())
        export = (path / complete["artifacts"]["facility"]).read_bytes()
        assert sha256(export).hexdigest() == configuration["facility_fingerprint"]
        assert configuration["facility_fingerprint_version"] == json.loads(export)["version"] == 1
        assert result["time"] == complete["actual_end_time"] == HORIZON
        artifacts = {table: rows(path, table) for table in DETAILED_TABLES}
        assert complete["row_counts"] == {
            table: len(records) for table, records in artifacts.items()
        }
        assert not artifacts["contact_episodes"] and not artifacts["passage_violations"]
        assert set(complete["artifacts"]) == {*DETAILED_TABLES, "facility", "metadata"}
        groups = defaultdict(list)
        ids = set()
        for record in artifacts["trajectories"]:
            identity = record["entity_kind"], record["entity_id"]
            key = (*identity, record["generation"])
            assert key not in ids and record["t_start"] <= record["t_end"] <= HORIZON
            ids.add(key)
            groups[identity].append(record)
        for segments in groups.values():
            ordered = sorted(segments, key=lambda item: item["generation"])
            for previous, current in zip(ordered, ordered[1:], strict=False):
                assert previous["t_end"] <= current["t_start"]
                if previous["t_end"] == current["t_start"]:
                    assert (
                        dist(point(previous, previous["t_end"]), point(current, current["t_start"]))
                        <= WAYPOINT_TOLERANCE
                    )
        assert min(r["t_start"] for r in groups[PEDESTRIAN, 1]) == 45
        assert max(r["t_end"] for r in groups[PEDESTRIAN, 1]) == 50
        assert any(r["vx"] or r["vy"] for r in groups[PEDESTRIAN, 1])
        assert any(r["vx"] or r["vy"] for r in groups[PEDESTRIAN, 0])
        assert (PEDESTRIAN, 1) not in result["terminal"]
        membership = defaultdict(set)
        starts = {}
        for sequence, event in enumerate(artifacts["buffer_events"]):
            assert event["sequence_id"] == sequence
            buffer = event["buffer_id"]
            robot = event["robot_id"]
            if event["event_kind"] == 0:
                membership[buffer].add(robot)
                starts[robot] = event["time"]
            else:
                membership[buffer].remove(robot)
                assert all(
                    r["t_end"] <= starts[robot] or r["t_start"] >= event["time"]
                    for r in groups[ROBOT, robot]
                )
        for buffer, state in result["buffers"].items():
            assert membership[buffer] == state.members
        for robot, start in starts.items():
            if robot in membership["B1"]:
                assert all(r["t_end"] <= start for r in groups[ROBOT, robot])
        for identity, (_, location) in result["terminal"].items():
            if location is not None:
                final = max(groups[identity], key=lambda item: item["generation"])
                assert final["t_end"] == HORIZON
                assert dist(point(final, HORIZON), location) <= WAYPOINT_TOLERANCE
        route = result["routes"]["robot_2"]
        assert route[0] in build_facility().exposed_edges
        assert result["execution"]["stale_events_discarded"] >= 2
        assert any(r["t_end"] == HORIZON and (r["vx"] or r["vy"]) for r in groups[ROBOT, 2])
        observed.append((artifacts, result["terminal"], result["buffers"], result["execution"]))
    assert observed[0] == observed[1]
    print("T25", result, complete, artifacts["buffer_events"])


def test_p2_1c_t26_predictable_actual_contact(tmp_path):
    path = tmp_path / "stress"
    stress = run_scenario(path, stress=True)
    off_path = tmp_path / "off"
    off = run_scenario(off_path, stress=True, mode=DiagnosticMode.OFF)
    midpoint = hypot(12.5 - 9.75, 79.25 - 82.5) / 3
    expected = 10 + midpoint - 1 / 1.5, 10 + midpoint + 1 / 1.5
    (episode,) = rows(path, "contact_episodes")
    assert (episode["t_start"], episode["t_end"]) == pytest.approx(expected, abs=1e-12, rel=0)
    assert (episode["entity_a_id"], episode["entity_b_id"], episode["duration"]) == pytest.approx(
        (1, 4, 4 / 3)
    )
    assert stress["time"] == marker(path)["actual_end_time"] == HORIZON
    assert stress["terminal"] == off["terminal"] and stress["execution"] == off["execution"]
    assert rows(path) == rows(off_path)
    start, end = expected
    segment = next(
        r for r in rows(path) if r["entity_id"] == 1 and r["t_start"] <= start <= end <= r["t_end"]
    )
    stationary = next(r for r in rows(path) if r["entity_id"] == 4)
    assert dist(point(segment, start), point(stationary, start)) == pytest.approx(1)
    assert dist(point(segment, end), point(stationary, end)) == pytest.approx(1)
    print("T26", expected, episode, marker(path))
