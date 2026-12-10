import json
from dataclasses import replace
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from autonomy_at_scale.des import PEDESTRIAN, ROBOT, DESEngine
from autonomy_at_scale.facility import Facility, build_facility
from autonomy_at_scale.facility_provenance import facility_fingerprint
from autonomy_at_scale.persistence import RunRecorder
from autonomy_at_scale.trajectory import TrajectorySegment
from test_des_buffers import portal


def setup(path: Path, horizon: float, facility: Facility | None = None) -> DESEngine:
    recorder = RunRecorder(
        path,
        run_id="script",
        root_seed=0,
        facility_id="fixture",
        configuration={},
        simulation_start=0,
        intended_end=horizon,
        facility=facility,
    )
    return DESEngine(0, horizon, facility=facility, recorder=recorder)


def rows(path: Path, table: str = "trajectories"):
    return pq.read_table(path / f"{table}.parquet").to_pylist()


def register(engine: DESEngine, identity: int, position, velocity=(0, 0), end=None) -> None:
    engine.register_entity(
        ROBOT,
        identity,
        TrajectorySegment(0, position, velocity, engine.horizon if end is None else end, 0),
    )


def compact(records):
    return [
        tuple(row[k] for k in ("generation", "t_start", "t_end", "x0", "y0", "vx", "vy"))
        for row in records
    ]


def test_p2_1c_t02_round_trip(tmp_path):
    path = tmp_path / "run"
    engine = setup(path, 12)
    register(engine, 0, (0, 0), (1, 0), 10)
    engine.schedule_motion_change(3, ROBOT, 0, (0, 2), 7)
    engine.run()
    records = compact(rows(path))
    assert records == [(0, 0, 3, 0, 0, 1, 0), (1, 3, 7, 3, 0, 0, 2), (2, 7, 12, 3, 8, 0, 0)]
    assert engine.counters.stale_events_discarded == 1
    assert engine.position_of(ROBOT, 0) == (3, 8)
    assert json.loads((path / "COMPLETE.json").read_text())["row_counts"]["trajectories"] == 3
    print("T02", records)


def test_p2_1c_t03_pedestrian(tmp_path):
    path = tmp_path / "run"
    engine = setup(path, 20)
    engine.schedule_pedestrian_spawn(2, (0, 0), (1, 2), 15)
    engine.step()
    engine.schedule_pedestrian_despawn(6, 0)
    engine.run()
    records = rows(path)
    assert len(records) == 1 and records[0]["entity_kind"] == PEDESTRIAN
    assert compact(records) == [(0, 2, 6, 0, 0, 1, 2)]
    r = records[0]
    assert (r["x0"] + 4 * r["vx"], r["y0"] + 4 * r["vy"]) == (4, 8)
    assert engine.counters.stale_events_discarded == 1
    print("T03", records)


def test_p2_1c_t04_zero_duration(tmp_path):
    path = tmp_path / "run"
    engine = setup(path, 10)
    register(engine, 0, (0, 0), (1, 0))
    engine.schedule_motion_change(4, ROBOT, 0, (2, 0), 4)
    engine.run()
    assert engine.position_of(ROBOT, 0) == engine.position_of(ROBOT, 0) == (4, 0)
    records = compact(rows(path))
    assert records == [(0, 0, 4, 0, 0, 1, 0), (1, 4, 4, 4, 0, 2, 0), (2, 4, 10, 4, 0, 0, 0)]
    assert len(records) == engine.lifecycle_counters.trajectory_retirements
    print("T04", records)


@pytest.fixture(scope="module")
def facility():
    return build_facility()


def membership(path):
    return [
        tuple(row[k] for k in ("time", "sequence_id", "robot_id", "buffer_id", "event_kind"))
        for row in rows(path, "buffer_events")
    ]


def scripted(engine, facility):
    engine.register_parked_robot(10, "B1")
    engine.register_parked_robot(11, "B1")
    assert engine.calendar_size == 0
    register(engine, 12, portal(facility))
    register(engine, 13, portal(facility))
    a = engine.schedule_buffer_entry(1, 12, "B1", 4)
    assert a.sequence_id == 0
    engine.schedule_buffer_exit(2, 10, "B1", 3)
    engine.schedule_buffer_entry(3, 13, "B1", 2)
    trace = []
    while (event := engine.step()) is not None:
        trace.append((event, engine.last_buffer_outcome))
    return (
        trace,
        engine.counters,
        engine.current_time,
        tuple(engine.inspect_entity(ROBOT, i) for i in (10, 11, 12, 13)),
        tuple(engine.inspect_buffer(b.identifier) for b in facility.buffers),
    )


def test_p2_1c_t05_membership_order(tmp_path, facility):
    path = tmp_path / "run"
    engine = setup(path, 10, facility)
    scripted(engine, facility)
    records = membership(path)
    assert records == [
        (0, 0, 10, "B1", 0),
        (0, 1, 11, "B1", 0),
        (5, 2, 12, "B1", 0),
        (5, 3, 10, "B1", 1),
    ]
    ids = set()
    sizes = []
    for _, _, robot, _, kind in records:
        (ids.add if kind == 0 else ids.remove)(robot)
        sizes.append(len(ids))
    assert sizes == [1, 2, 3, 2] and ids == {11, 12}
    print("T05", records)


def test_p2_1c_t06_external_presence(tmp_path, facility):
    path = tmp_path / "run"
    engine = setup(path, 15, facility)
    register(engine, 0, portal(facility))
    engine.schedule_buffer_entry(2, 0, "B1", 3)
    engine.schedule_buffer_exit(8, 0, "B1", 4)
    engine.run()
    assert membership(path) == [(5, 0, 0, "B1", 0), (12, 1, 0, "B1", 1)]
    records = compact(rows(path))
    x, y = portal(facility)
    ex, ey = portal(facility, exit_side=True)
    assert records == [(0, 0, 2, x, y, 0, 0), (1, 2, 5, x, y, 0, 0), (2, 12, 15, ex, ey, 0, 0)]
    assert not engine.inspect_buffer("B1").members
    print("T06", records, membership(path))


def test_p2_1c_t07_blocked_and_incomplete(tmp_path, facility):
    path = tmp_path / "blocked"
    engine = setup(path, 10, facility)
    engine.register_parked_robot(0, "B1")
    register(engine, 1, portal(facility, exit_side=True))
    engine.schedule_buffer_exit(2, 0, "B1", 3)
    engine.schedule_motion_change(6, ROBOT, 1, (1, 0), 10)
    engine.step()
    engine.step()
    engine.schedule_emergence_retry(8, 0, "B1")
    engine.run()
    assert membership(path) == [(0, 0, 0, "B1", 0), (8, 1, 0, "B1", 1)]
    assert [r["t_start"] for r in rows(path) if r["entity_id"] == 0] == [8]
    path2 = tmp_path / "incomplete"
    engine = setup(path2, 8, facility)
    register(engine, 0, portal(facility))
    engine.schedule_buffer_entry(2, 0, "B1", 10)
    engine.run()
    assert membership(path2) == []
    print("T07", membership(path), membership(path2))


def test_p2_1c_t08_observational_equivalence(tmp_path, facility):
    left = scripted(DESEngine(0, 10, facility=facility), facility)
    right = scripted(setup(tmp_path / "run", 10, facility), facility)
    assert left == right
    print("T08", left[1:3])


def test_p2_1c_t09_fingerprint(facility):
    graph = facility.robot
    name, vertex = next(iter(graph.vertices.items()))
    changes = [
        replace(
            facility,
            robot=replace(
                graph, vertices={**graph.vertices, name: replace(vertex, position=(1, 2))}
            ),
        ),
        replace(
            facility, buffers=(replace(facility.buffers[0], capacity=6), *facility.buffers[1:])
        ),
        replace(facility, physical=replace(facility.physical, robot_speed=1.6)),
        replace(
            facility,
            robot=replace(
                graph,
                vertices={**graph.vertices, name: replace(vertex, waiting=not vertex.waiting)},
            ),
        ),
    ]
    digest = facility_fingerprint(facility)
    assert digest == facility_fingerprint(build_facility())
    changed = [facility_fingerprint(item) for item in changes]
    assert len(set([digest, *changed])) == 5
    reordered = replace(
        facility,
        buffers=facility.buffers[::-1],
        robot=replace(
            graph, edges=graph.edges[::-1], vertices=dict(reversed(list(graph.vertices.items())))
        ),
    )
    reordered = replace(
        reordered,
        passage=replace(facility.passage, edges=facility.passage.edges[::-1]),
        crossings=tuple(
            replace(crossing, robot_edges=crossing.robot_edges[::-1])
            for crossing in reversed(facility.crossings)
        ),
    )
    assert digest == facility_fingerprint(reordered)
    print("T09", digest, changed)
