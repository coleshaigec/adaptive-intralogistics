import json
from dataclasses import asdict, replace
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from shapely.geometry import box

from autonomy_at_scale.des import PEDESTRIAN, ROBOT, DESEngine
from autonomy_at_scale.facility import Facility, build_facility
from autonomy_at_scale.persistence import (
    CONTACT_EPISODE_SCHEMA,
    PASSAGE_VIOLATION_SCHEMA,
    RunRecorder,
)
from autonomy_at_scale.physical_diagnostics import (
    DiagnosticMode,
    PhysicalViolationError,
    TerminationReason,
)
from autonomy_at_scale.trajectory import TrajectorySegment
from test_des_recording import register, rows
from test_des_traversal import embedded


def attached(
    path: Path,
    horizon: float = 10,
    *,
    facility: Facility | None = None,
    mode: DiagnosticMode = DiagnosticMode.RECORD,
    limit: int = 32,
):
    recorder = RunRecorder(
        path,
        run_id="diagnostics",
        root_seed=0,
        facility_id="fixture",
        configuration={},
        simulation_start=0,
        intended_end=horizon,
        facility=facility,
        row_buffer_limit=limit,
        enabled_tables=("contact_episodes", "passage_violations"),
    )
    return DESEngine(
        0, horizon, facility=facility, recorder=recorder, diagnostic_mode=mode
    ), recorder


def opposite(engine):
    register(engine, 0, (0, 0), (1, 0))
    register(engine, 1, (10, 0), (-1, 0))


def contacts(path):
    return rows(path, "contact_episodes")


def intervals(path):
    return [
        (r["t_start"], r["t_end"], r["duration"], r["min_separation"], r["termination_reason"])
        for r in contacts(path)
    ]


def test_p2_1c_t10_between_epochs(tmp_path):
    path = tmp_path / "run"
    engine, _ = attached(path)
    opposite(engine)
    engine.run()
    assert intervals(path) == [(4.5, 5.5, 1, 0, TerminationReason.SEPARATED)]
    assert engine.diagnostic_summary.robot_robot_contact_episodes == 1
    assert engine.position_of(ROBOT, 0) == (10, 0)
    assert engine.position_of(ROBOT, 1) == (0, 0)
    assert engine.finalized
    print("T10", contacts(path))


def test_p2_1c_t11_unrealized_prediction(tmp_path):
    path = tmp_path / "run"
    engine, _ = attached(path)
    opposite(engine)
    engine.schedule_motion_change(2, ROBOT, 1, (0, 0), 10)
    engine.schedule_motion_change(3, ROBOT, 0, (0, 0), 10)
    engine.run()
    assert contacts(path) == []
    assert [engine.position_of(ROBOT, i) for i in (0, 1)] == [(3, 0), (8, 0)]
    print("T11", contacts(path))


def test_p2_1c_t12_pair_threshold(tmp_path):
    path = tmp_path / "mixed"
    engine, _ = attached(path)
    register(engine, 0, (0, 0), (1, 0))
    engine.register_entity(PEDESTRIAN, 0, TrajectorySegment(0, (5, 0), (0, 0), 10, 0))
    engine.run()
    assert intervals(path) == [pytest.approx((3.9, 6.1, 2.2, 0, 0))]
    assert contacts(path)[0]["required_separation"] == 1.1
    assert engine.diagnostic_summary.robot_pedestrian_contact_episodes == 1
    path2 = tmp_path / "pedestrians"
    engine, _ = attached(path2)
    for identity, x, vx in ((0, 0, 1), (1, 10, -1)):
        engine.register_entity(PEDESTRIAN, identity, TrajectorySegment(0, (x, 0), (vx, 0), 10, 0))
    engine.run()
    assert contacts(path2) == [] and engine.diagnostic_summary.diagnostic_pair_queries == 0
    print("T12", contacts(path), contacts(path2))


def test_p2_1c_t13_horizon_censored(tmp_path):
    path = tmp_path / "run"
    engine, _ = attached(path)
    register(engine, 0, (0, 0))
    register(engine, 1, (0.5, 0))
    register(engine, 2, (10, 10))
    for time in (2, 4, 6, 8):
        engine.schedule_motion_change(time, ROBOT, 2, (0, 0), 10)
    engine.run()
    assert intervals(path) == [(0, 10, 10, 0.5, TerminationReason.HORIZON)]
    assert engine.diagnostic_summary.total_contact_pair_seconds == 10
    print("T13", contacts(path))


def test_p2_1c_t14_recurrence(tmp_path):
    path = tmp_path / "run"
    engine, _ = attached(path, 5)
    register(engine, 0, (0, 0))
    register(engine, 1, (0, 0), (1, 0))
    engine.schedule_motion_change(3, ROBOT, 1, (-1, 0), 5)
    engine.run()
    assert intervals(path) == [(0, 1, 1, 0, 0), (5, 5, 0, 1, 2)]
    assert engine.diagnostic_summary.total_contact_pair_seconds == 1
    print("T14", contacts(path))


@pytest.mark.parametrize("y", [1, 1.000001])
def test_p2_1c_t15_tangency(tmp_path, y):
    path = tmp_path / "run"
    engine, _ = attached(path)
    register(engine, 0, (0, 0))
    register(engine, 1, (-5, y), (1, 0))
    engine.run()
    assert intervals(path) == ([(5, 5, 0, 1, 0)] if y == 1 else [])
    print("T15", y, contacts(path))


def test_p2_1c_t16_motion_transition(tmp_path):
    path = tmp_path / "run"
    engine, _ = attached(path)
    register(engine, 0, (0, 0))
    register(engine, 1, (0.5, 0))
    engine.schedule_motion_change(4, ROBOT, 1, (1, 0), 10)
    engine.run()
    assert intervals(path) == [(0, 4.5, 4.5, 0.5, 0)]
    print("T16", contacts(path))


@pytest.mark.parametrize("departure", [5, 2])
def test_p2_1c_t17_lifecycle_contact(tmp_path, departure):
    path = tmp_path / "run"
    engine, _ = attached(path)
    register(engine, 0, (0, 0))
    engine.schedule_pedestrian_spawn(2, (0.5, 0), (0, 0), 10)
    engine.step()
    engine.schedule_pedestrian_despawn(departure, 0)
    engine.run()
    assert intervals(path) == [(2, departure, departure - 2, 0.5, 1)]
    assert engine.diagnostic_summary.diagnostic_pair_queries == (2 if departure == 5 else 1)
    print("T17", contacts(path))


def test_p2_1c_t18_canonical_pair(tmp_path):
    observed = []
    for index, order in enumerate(((7, 2), (2, 7), (7, 7))):
        path = tmp_path / str(index)
        engine, _ = attached(path)
        for i, identity in enumerate(order):
            kind = PEDESTRIAN if index == 2 and i == 1 else ROBOT
            engine.register_entity(kind, identity, TrajectorySegment(0, (0, 0), (0, 0), 10, 0))
        engine.run()
        assert engine.diagnostic_summary.diagnostic_pair_queries == 2
        (result,) = contacts(path)
        observed.append(
            tuple(
                result[key]
                for key in ("entity_a_kind", "entity_a_id", "entity_b_kind", "entity_b_id")
            )
        )
    assert observed == [(0, 2, 0, 7), (0, 2, 0, 7), (0, 7, 1, 7)]
    print("T18", observed)


def test_p2_1c_t19_modes(tmp_path):
    observations = {}
    for mode in DiagnosticMode:
        path = tmp_path / mode
        engine, _ = attached(path, mode=mode)
        opposite(engine)
        if mode is DiagnosticMode.STRICT:
            with pytest.raises(PhysicalViolationError) as caught:
                engine.run()
            assert caught.value.contact_time == 4.5
            assert caught.value.detection_boundary == 10
            assert not (path / "COMPLETE.json").exists()
            observations[mode] = (caught.value.contact_time, caught.value.detection_boundary)
        else:
            engine.run()
            assert engine.finalized
            check = [] if mode is DiagnosticMode.OFF else [(4.5, 5.5, 1, 0, 0)]
            assert intervals(path) == check
            if mode is DiagnosticMode.OFF:
                assert engine.diagnostic_summary.diagnostic_pair_queries == 0
            observations[mode] = (
                engine.counters,
                *(engine.inspect_entity(ROBOT, i) for i in (0, 1)),
            )
    assert observations[DiagnosticMode.OFF] == observations[DiagnosticMode.RECORD]
    print("T19", observations)


def passage_fixture() -> Facility:
    facility = build_facility()
    points = {"A": (0, 0), "M": (4.5, 0), "B": (9, 0), "C": (1.5, 2), "D": (9, 2)}
    graph = embedded(points, (("A", "M"), ("M", "B"), ("C", "D")))
    passage = replace(
        facility.passage,
        region=box(0, -1, 9, 3),
        edges=tuple(edge.identifier for edge in graph.edges),  # pyright: ignore[reportArgumentType]
    )
    return replace(facility, robot=graph, passage=passage)


def passage_run(engine, enter, interrupt=False):
    register(engine, 0, (0, 0))
    register(engine, 1, (1.5, 2))
    engine.schedule_route(2, ROBOT, 0, ("A>M", "M>B"))
    engine.schedule_route(enter, ROBOT, 1, ("C>D",))
    if interrupt:
        engine.schedule_motion_change(6, ROBOT, 0, (0, 0), engine.horizon)
        engine.schedule_motion_change(11, ROBOT, 0, (1.5, 0), engine.horizon)
    engine.run()


def passage_rows(path):
    return rows(path, "passage_violations")


@pytest.mark.parametrize("enter", [5, 8])
def test_p2_1c_t20_passage_occupancy(tmp_path, enter):
    path = tmp_path / "run"
    engine, _ = attached(path, 13, facility=passage_fixture())
    passage_run(engine, enter)
    assert engine.finalized
    expected = (
        []
        if enter == 8
        else [
            dict(
                resource_id="narrow",
                t_start=5,
                t_end=8,
                duration=3,
                peak_occupancy=2,
                horizon_censored=False,
            )
        ]
    )
    assert passage_rows(path) == expected
    print("T20", enter, passage_rows(path))


def test_p2_1c_t21_passage_interruption(tmp_path, monkeypatch):
    path = tmp_path / "run"
    engine, _ = attached(path, 14, facility=passage_fixture())
    assert engine._monitor is not None
    occupancy = []
    original = engine._monitor._passage_state

    def trace(time, count, boundary):
        occupancy.append((time, count))
        original(time, count, boundary)

    monkeypatch.setattr(engine._monitor, "_passage_state", trace)
    passage_run(engine, 9, interrupt=True)
    assert occupancy == [(0, 0), (2, 1), (5, 1), (6, 1), (9, 2), (11, 2), (13, 1), (14, 0)]

    assert passage_rows(path) == [
        dict(
            resource_id="narrow",
            t_start=9,
            t_end=13,
            duration=4,
            peak_occupancy=2,
            horizon_censored=False,
        )
    ]
    assert engine.diagnostic_summary.maximum_observed_passage_occupancy == 2
    print("T21", occupancy, passage_rows(path))


def test_p2_1c_t22_stale_boundaries(tmp_path, monkeypatch):
    path = tmp_path / "run"
    engine, _ = attached(path)
    register(engine, 0, (0, 0), (0, 0), end=4)
    register(engine, 1, (7, 0))
    engine.schedule_motion_change(2, ROBOT, 0, (2, 0), 10)
    assert engine._monitor is not None
    actual = []
    observe = engine._monitor.observe_contacts

    def trace(start, end, entities):
        actual.append((start, end))
        observe(start, end, entities)

    monkeypatch.setattr(engine._monitor, "observe_contacts", trace)
    engine.run()
    assert actual == [(0, 0), (0, 2), (2, 2), (2, 10)]
    assert intervals(path) == [(5, 6, 1, 0, 0)]
    assert engine.counters.stale_events_discarded == 1
    print("T22", actual, contacts(path))


@pytest.mark.parametrize("persist", [True, False])
def test_p2_1c_t23_bounded_diagnostic_state(tmp_path, persist):
    horizon = 40002
    path = tmp_path / "run"
    if persist:
        engine, recorder = attached(path, horizon, limit=64)
    else:
        engine, recorder = DESEngine(0, horizon), None
    register(engine, 0, (0, 0))
    register(engine, 1, (-2, 0))
    assert engine._monitor is not None
    for i in range(10000):
        engine.schedule_motion_change(4 * i + 1, ROBOT, 1, ((1 if i % 2 == 0 else -1), 0), horizon)
        engine.step()
        assert len(engine._monitor._active) <= 1
        if recorder is not None:
            assert recorder.pending_rows["contact_episodes"] < 64
    engine.run()
    summary = engine.diagnostic_summary
    assert summary.robot_robot_contact_episodes == 10000
    assert not engine._monitor._active
    assert all(
        name in {"_active", "_interrupted"}
        for name, value in vars(engine._monitor).items()
        if isinstance(value, (list, dict, set))
    )
    if recorder is not None:
        assert recorder.peak_pending_rows["contact_episodes"] == 64
        metadata = pq.ParquetFile(path / "contact_episodes.parquet").metadata
        assert metadata.num_rows == 10000 and metadata.num_row_groups == 157
    print("T23", persist, asdict(summary), recorder.peak_pending_rows if recorder else None)


def test_p2_1c_t24_artifact_completion_and_failure(tmp_path, monkeypatch):
    path = tmp_path / "good"
    engine, _ = attached(path, 13, facility=passage_fixture())
    register(engine, 2, (0, 10), (1, 0))
    register(engine, 3, (10, 10), (-1, 0))
    passage_run(engine, 5)
    assert intervals(path) == [(4.5, 5.5, 1, 0, 0)]
    assert len(passage_rows(path)) == 1
    marker = json.loads((path / "COMPLETE.json").read_text())
    assert marker["row_counts"] == {
        "contact_episodes": len(contacts(path)),
        "passage_violations": 1,
    }
    for name, schema in (
        ("contact_episodes", CONTACT_EPISODE_SCHEMA),
        ("passage_violations", PASSAGE_VIOLATION_SCHEMA),
    ):
        assert marker["artifacts"][name] == f"{name}.parquet"
        assert pq.read_schema(path / f"{name}.parquet") == schema
    path2 = tmp_path / "broken"
    engine, recorder = attached(path2)
    opposite(engine)

    def fail():
        raise OSError("diagnostic disk failure")

    monkeypatch.setattr(recorder._writers["contact_episodes"], "close", fail)
    with pytest.raises(OSError, match="diagnostic disk failure"):
        engine.run()
    assert not (path2 / "COMPLETE.json").exists()
    path3 = tmp_path / "empty"
    engine, _ = attached(path3)
    engine.run()
    assert contacts(path3) == passage_rows(path3) == []
    assert pq.read_schema(path3 / "contact_episodes.parquet") == CONTACT_EPISODE_SCHEMA
    assert pq.read_schema(path3 / "passage_violations.parquet") == PASSAGE_VIOLATION_SCHEMA
    print(
        "T24", marker, sorted(p.name for p in path2.iterdir()), contacts(path), passage_rows(path)
    )
