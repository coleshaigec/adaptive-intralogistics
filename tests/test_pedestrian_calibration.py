from collections import defaultdict
from math import hypot

import pytest
from shapely.geometry import Point

from autonomy_at_scale.des import PEDESTRIAN, ROBOT
from autonomy_at_scale.facility import build_facility
from autonomy_at_scale.pedestrian_calibration import read_rows, run_recorded, summarize
from autonomy_at_scale.pedestrian_execution import PedestrianEngine
from autonomy_at_scale.pedestrian_exposure import merge_intervals, segment_exposure
from autonomy_at_scale.pedestrian_trips import PedestrianTrips
from autonomy_at_scale.physical_diagnostics import DiagnosticMode
from autonomy_at_scale.render_run import RunFigure, overview_geometry, render_frame
from autonomy_at_scale.trajectory import TrajectorySegment
from autonomy_at_scale.visual_replay import load_run


def test_p2_3b_t17_continuous_exposure():
    segment = ((-5, 0), (5, 0))
    crossing = TrajectorySegment(0, (0, -5), (0, 1), 10, 0)
    exposure = segment_exposure(crossing, *segment, 1.1)
    assert exposure[0] == pytest.approx((3.9, 6.1))
    assert exposure[0][1] - exposure[0][0] == pytest.approx(2.2)
    joined = merge_intervals([*exposure, (5, 7)])
    assert joined[0] == pytest.approx((3.9, 7))
    assert joined[0][1] - joined[0][0] == pytest.approx(3.1)
    assert merge_intervals([(1, 2), (2, 3)]) == [(1, 3)]
    inside = TrajectorySegment(2, (1, 1.1), (0, 0), 8, 0)
    assert segment_exposure(inside, *segment, 1.1) == [(2, 8)]
    endpoint = TrajectorySegment(0, (5.6, -5), (0, 1), 10, 0)
    delta = (1.1**2 - 0.6**2) ** 0.5
    assert segment_exposure(endpoint, *segment, 1.1)[0] == pytest.approx((5 - delta, 5 + delta))
    outside = TrajectorySegment(0, (6.2, -5), (0, 1), 10, 0)
    assert segment_exposure(outside, *segment, 1.1) == []
    truncated = TrajectorySegment(0, (0, -5), (0, 1), 5, 0)
    assert segment_exposure(truncated, *segment, 1.1)[0] == pytest.approx((3.9, 5))
    print("T17", exposure, joined, segment_exposure(endpoint, *segment, 1.1))


@pytest.fixture(scope="module")
def mixed(tmp_path_factory):
    path = tmp_path_factory.mktemp("mixed") / "record"
    summary = run_recorded(path, 570, mixed=True, mode=DiagnosticMode.RECORD)
    return path, summary


def _point(row, time):
    elapsed = time - row["t_start"]
    return Point(row["x0"] + row["vx"] * elapsed, row["y0"] + row["vy"] * elapsed)


def test_p2_3b_t18_real_facility_network(mixed):
    path, _ = mixed
    facility = build_facility()
    model = PedestrianTrips(facility)
    workforce = read_rows(path, "workforce")
    trajectories = defaultdict(list)
    for row in read_rows(path, "trajectories"):
        if row["entity_kind"] == PEDESTRIAN:
            trajectories[row["entity_id"]].append(row)
    maximum = 0.0
    distance_limits = []
    for r in workforce:
        if r["observation"] != "initiation":
            continue
        route = model.routes[r["origin"], r["destination"]]
        distance_limits.append(route.distance)
        assert all(
            edge in facility.pedestrian.edges and edge not in facility.robot.edges
            for edge in route.edges
        )
        cursor = 0
        for segment in trajectories[r["pedestrian_id"]]:
            start, end = _point(segment, segment["t_start"]), _point(segment, segment["t_end"])
            assert hypot(segment["vx"], segment["vy"]) <= 2 + 1e-12
            while cursor < len(route.edges):
                line = facility.pedestrian.motion(route.edges[cursor])
                error = max(line.distance(start), line.distance(end))
                if error <= 1e-9:
                    maximum = max(error, maximum)
                    break
                cursor += 1
            assert cursor < len(route.edges)
            if segment["vx"] == segment["vy"] == 0:
                assert start.equals(end)
        finished = next(
            (
                x
                for x in workforce
                if x["trip_id"] == r["trip_id"] and x["observation"] == "completion"
            ),
            None,
        )
        if finished is not None:
            last_row = trajectories[r["pedestrian_id"]][-1]
            target = Point(facility.pedestrian.vertices[route.destination].position)
            assert target.distance(_point(last_row, finished["time"])) <= 1e-9
    assert min(distance_limits) < 50 and max(distance_limits) >= 100
    print("T18", len(distance_limits), min(distance_limits), max(distance_limits), maximum)


def test_p2_3b_t20_full_workday(tmp_path):
    path = tmp_path / "full"
    run = run_recorded(path, 570)
    stats = summarize(path, run)
    assert stats["clock"] == 28800 and stats["conservation_verified"]
    assert stats["trajectory_rows"] == stats["pedestrian_installations"]
    assert sum(stats["final_counts"].values()) + len(stats["terminal_pedestrian_ids"]) == 48
    print(
        "T20",
        stats["candidate_events"],
        stats["accepted"],
        stats["rejected"],
        stats["trajectory_rows"],
        stats["final_counts"],
        stats["terminal_pedestrian_ids"],
    )


def test_p2_3b_t21_offline_mixed_rendering(mixed, tmp_path, monkeypatch):
    path, stats = mixed

    def forbidden(*args, **kwargs):
        pytest.fail("offline renderer invoked the DES")

    monkeypatch.setattr(PedestrianEngine, "__init__", forbidden)
    replay, exported = load_run(path)
    figure = RunFigure(replay, overview_geometry(exported), identifiers=True)
    time = 34.1
    rows = read_rows(path, "trajectories")
    expected = {
        (r["entity_kind"], r["entity_id"]): (_point(r, time).x, _point(r, time).y)
        for r in rows
        if r["t_start"] <= time < r["t_end"]
    }
    assert replay.frame(time).positions == expected
    assert {
        r["entity_kind"] for r in rows if r["t_start"] <= time < r["t_end"] and (r["vx"] or r["vy"])
    } == {ROBOT, PEDESTRIAN}
    assert replay.frame(time).contacts
    pauses = [
        r
        for r in rows
        if r["entity_kind"] == PEDESTRIAN
        and r["vx"] == r["vy"] == 0
        and r["t_end"] - r["t_start"] > 0.01
    ]
    assert pauses
    pause = pauses[0]
    identity = PEDESTRIAN, pause["entity_id"]
    assert (
        replay.frame(pause["t_start"]).positions[identity]
        == replay.frame((pause["t_start"] + pause["t_end"]) / 2).positions[identity]
    )
    departures = [
        r
        for r in read_rows(path, "workforce")
        if r["observation"] == "completion" and r["time"] < 180
    ]
    assert departures
    for r in departures:
        assert (PEDESTRIAN, r["pedestrian_id"]) not in replay.frame(r["time"]).positions
        assert (PEDESTRIAN, r["pedestrian_id"]) not in replay.frame(180).positions
    frame = tmp_path / "mixed.png"
    render_frame(figure, time, frame)
    assert frame.read_bytes().startswith(b"\x89PNG")
    assert "recorded" in figure.status.get_text() and "unavailable" not in figure.status.get_text()
    print(
        "T21",
        len(expected),
        len(replay.frame(time).contacts),
        len(pauses),
        len(departures),
        stats["diagnostics"],
    )
