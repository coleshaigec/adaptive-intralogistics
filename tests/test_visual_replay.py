"""P2.2 contract, independent reconstruction, and headless output verification."""

import json
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq
import pytest
from matplotlib.animation import FFMpegWriter
from PIL import Image
from PIL.GifImagePlugin import GifImageFile
from shapely import from_wkb

from autonomy_at_scale.render_run import (
    RunFigure,
    frame_times,
    overview_geometry,
    render_animation,
    render_frame,
)
from autonomy_at_scale.visual_replay import Replay, load_run


def trajectory(kind, identity, generation, start, end, x, y, vx, vy):
    return dict(
        entity_kind=kind,
        entity_id=identity,
        generation=generation,
        t_start=start,
        t_end=end,
        x0=x,
        y0=y,
        vx=vx,
        vy=vy,
    )


def membership(time, sequence, robot, buffer, kind):
    return dict(time=time, sequence_id=sequence, robot_id=robot, buffer_id=buffer, event_kind=kind)


def test_p2_2_t01_analytical_trajectory():
    replay = Replay(
        0,
        7,
        [
            trajectory(0, 1, 0, 0, 3, 0, 0, 1, 0),
            trajectory(0, 1, 1, 3, 7, 3, 0, 0, 2),
            trajectory(0, 2, 0, 1, 5, 0, 0, 1, 0),
        ],
        (),
        {},
    )
    observed = {time: replay.frame(time).positions[0, 1] for time in (0, 2, 3, 5, 7)}
    assert observed == {0: (0, 0), 2: (2, 0), 3: (3, 0), 5: (3, 4), 7: (3, 8)}
    segment = replay.tracks[0, 1].at(3, 7)
    assert segment is not None and segment.generation == 1
    assert (0, 2) not in replay.frame(0).positions and (0, 2) not in replay.frame(5).positions
    with pytest.raises(ValueError, match="requested time"):
        replay.frame(7.01)
    print("T01", observed)


def test_p2_2_t02_identity_zero_duration():
    replay = Replay(
        0,
        5,
        [
            trajectory(0, 7, 0, 0, 3, 0, 0, 1, 0),
            trajectory(0, 7, 1, 3, 3, 3, 0, 100, 100),
            trajectory(0, 7, 2, 3, 5, 3, 0, 0, 1),
            trajectory(1, 7, 0, 0, 5, 7, 7, 0, 0),
        ],
        (),
        {},
    )
    assert replay.frame(3).positions == {(0, 7): (3, 0), (1, 7): (7, 7)}
    segment = replay.tracks[0, 7].at(3, 5)
    assert segment is not None and segment.generation == 2
    assert replay.frame(4).positions[0, 7] == (3, 1)
    print("T02", replay.frame(3).positions, segment.generation)


def test_p2_2_t03_pedestrian_departure():
    replay = Replay(0, 10, [trajectory(1, 0, 0, 2, 6, 0, 0, 1, 2)], (), {})
    result = [replay.frame(t).positions for t in (1, 2, 4, 6, 9, 10)]
    assert result == [{}, {(1, 0): (0, 0)}, {(1, 0): (2, 4)}, {}, {}, {}]
    print("T03", result)


def test_p2_2_t04_membership_and_absence():
    replay = Replay(
        0,
        15,
        [
            trajectory(0, 1, 0, 0, 5, 17.3, 76.4, 0, 0),
            trajectory(0, 1, 1, 12, 15, 15.7, 76.4, 0, 0),
            trajectory(0, 2, 0, 12, 15, 18, 76, 0, 0),
        ],
        [
            membership(12, 3, 2, "B1", 1),
            membership(0, 0, 2, "B1", 0),
            membership(5, 1, 1, "B1", 0),
            membership(12, 2, 1, "B1", 1),
        ],
        {"B1": 4},
    )
    result = [
        (replay.frame(t).positions, replay.frame(t).occupancy["B1"])
        for t in (0, 4, 5, 8, 11.999, 12)
    ]
    assert result == [
        ({(0, 1): (17.3, 76.4)}, 1),
        ({(0, 1): (17.3, 76.4)}, 1),
        ({}, 2),
        ({}, 2),
        ({}, 2),
        ({(0, 1): (15.7, 76.4), (0, 2): (18, 76)}, 0),
    ]
    print("T04", result)


@pytest.mark.parametrize(
    ("entries", "error"),
    [
        ([(0, "B1", 0), (0, "B1", 0)], "already has"),
        ([(0, "B1", 1)], "invalid membership exit"),
        ([(0, "B1", 0), (0, "B2", 0)], "already has"),
        ([(i, "B1", 0) for i in range(5)], "exceeds logical capacity"),
    ],
)
def test_p2_2_t05_invalid_histories(entries, error):
    with pytest.raises(ValueError, match=error):
        Replay(
            0,
            10,
            (),
            [membership(0, seq, *row) for seq, row in enumerate(entries)],
            {"B1": 4, "B2": 4},
        )
    print("T05", error)


@pytest.fixture
def recordings(tmp_path):
    archive = Path(__file__).parent / "fixtures" / "p2.1c-recordings.zip"
    with ZipFile(archive) as data:
        data.extractall(tmp_path)
    return tmp_path


def checksums(directory):
    return {path.name: sha256(path.read_bytes()).hexdigest() for path in directory.iterdir()}


@pytest.mark.parametrize(
    ("filename", "error"),
    [
        ("COMPLETE.json", "cannot read COMPLETE"),
        ("buffer_events.parquet", "missing required artifact buffer_events"),
        ("facility.json", "facility fingerprint does not match"),
        ("metadata.json", "trajectory and buffer recording"),
        ("schema", "incompatible schema for trajectories"),
    ],
)
def test_p2_2_t06_artifact_validation(recordings, filename, error):
    directory = recordings / "nominal"
    assert load_run(directory)[0].horizon == 140
    if filename == "facility.json":
        path = directory / filename
        path.write_bytes(path.read_bytes() + b" ")
    elif filename in ("metadata.json", "schema"):
        path = directory / "metadata.json"
        metadata = json.loads(path.read_text())
        if filename == "metadata.json":
            metadata["enabled_tables"].remove("trajectories")
        else:
            metadata["table_schema_versions"]["trajectories"] = 99
        path.write_text(json.dumps(metadata))
    else:
        (directory / filename).unlink()
    with pytest.raises(ValueError, match=error):
        load_run(directory)
    print("T06", filename, error)


def test_p2_2_t07_recorded_overlays(recordings, tmp_path):
    _, export = load_run(recordings / "nominal")
    geometry = overview_geometry(export)
    entities = [trajectory(0, 1, 0, 0, 10, 10, 20, 1, 0), trajectory(0, 2, 0, 0, 10, 20, 20, -1, 0)]
    episode = dict(
        t_start=4.5, t_end=5.5, entity_a_kind=0, entity_a_id=1, entity_b_kind=0, entity_b_id=2
    )
    instant = dict(episode, t_start=7, t_end=7)
    passage = dict(
        t_start=5, t_end=6, resource_id=geometry.passage.identifier, horizon_censored=False
    )
    replay = Replay(0, 10, entities, (), {}, [episode, instant], [passage])
    view = RunFigure(replay, geometry)
    observed = []
    for time, active, cumulative, passage_active in [
        (4, 0, 0, False),
        (5, 1, 1, True),
        (6, 0, 1, False),
        (7, 1, 2, False),
        (8, 0, 2, False),
    ]:
        view.draw(time)
        frame = replay.frame(time)
        highlights = {
            p.get_gid() for p in view.axes.patches if (p.get_gid() or "").startswith("contact-")
        }
        assert highlights == ({"contact-robot-1", "contact-robot-2"} if active else set())
        assert len(frame.contacts) == active and frame.contact_count == cumulative
        assert all(p.get_visible() == passage_active for p in view.passage_patches)
        observed.append((time, len(highlights), cumulative, passage_active))
    frame_path = tmp_path / "tangency.svg"
    render_frame(view, 7, frame_path)
    assert "contact-robot-1" in frame_path.read_text()
    print("T07", observed)


def test_p2_2_t08_disabled_vs_empty(recordings):
    directory = recordings / "nominal"
    replay, export = load_run(directory)
    geometry = overview_geometry(export)
    enabled = RunFigure(replay, geometry)
    enabled.draw(0)
    metadata_path = directory / "metadata.json"
    nominal = json.loads(metadata_path.read_text())
    nominal["configuration"]["diagnostic_mode"] = "off"
    metadata_path.write_text(json.dumps(nominal))
    for mode in ("off-with-empty-tables", "without-tables"):
        if mode == "without-tables":
            marker_path = directory / "COMPLETE.json"
            marker = json.loads(marker_path.read_text())
            for table in ("contact_episodes", "passage_violations"):
                nominal["enabled_tables"].remove(table)
                nominal["table_schema_versions"].pop(table)
                (directory / marker["artifacts"].pop(table)).unlink()
                marker["row_counts"].pop(table)
            metadata_path.write_text(json.dumps(nominal))
            marker_path.write_text(json.dumps(marker))
        disabled = RunFigure(load_run(directory)[0], geometry)
        disabled.draw(0)
        assert "none detected" in enabled.status.get_text()
        assert "diagnostics unavailable" in disabled.status.get_text()
        assert "none detected" not in disabled.status.get_text()
        print("T08", mode, enabled.status.get_text(), disabled.status.get_text())


def test_p2_2_t09_timeline():
    times = list(frame_times(0, 10, 20, 4))
    assert len(times) == 51 and times[0] == 0 and times[-1] == 10
    assert all(0 < b - a == pytest.approx(0.2) for a, b in zip(times, times[1:], strict=False))
    offset = list(frame_times(1.1, 1.55, 20, 4))
    assert offset == pytest.approx([1.1, 1.3, 1.5, 1.55])
    assert list(frame_times(2, 2, 20, 4)) == [2]
    for invalid in ((0, 10, 0, 4), (0, 10, 20, 0), (0, 10, 20, float("inf")), (10, 0, 20, 4)):
        with pytest.raises(ValueError):
            list(frame_times(*invalid))
    print("T09", len(times), times[:4], times[-1], offset)


def test_p2_2_t10_headless_static(recordings, tmp_path):
    directory = recordings / "nominal"
    original = checksums(directory)
    replay, export = load_run(directory)
    geometry = overview_geometry(export)
    view = RunFigure(replay, geometry, identifiers=True)
    time = 47
    files = [tmp_path / f"nominal.{suffix}" for suffix in ("png", "svg")]
    for path in files:
        render_frame(view, time, path)
        assert path.stat().st_size > 0
    with Image.open(files[0]) as png:
        assert png.format == "PNG"
        png.verify()
    assert ElementTree.parse(files[1]).getroot().tag.endswith("svg")
    assert view.axes.get_aspect() == 1
    assert geometry.workspace.equals(from_wkb(bytes.fromhex(export["workspace"]["wkb_le_hex"])))
    assert (
        len(
            {
                p.get_gid()
                for p in view.axes.patches
                if (p.get_gid() or "").startswith("destination-")
            }
        )
        == 8
    )
    assert len(view.occupancy_labels) == 8
    records = pq.read_table(directory / "trajectories.parquet").to_pylist()
    expected = {
        (r["entity_kind"], r["entity_id"]): (
            r["x0"] + r["vx"] * (time - r["t_start"]),
            r["y0"] + r["vy"] * (time - r["t_start"]),
        )
        for r in records
        if r["t_start"] <= time < r["t_end"]
    }
    assert replay.frame(time).positions == expected and len(expected) == 4
    assert checksums(directory) == original
    print("T10", expected, [path.stat().st_size for path in files])


def test_p2_2_t11_end_to_end(recordings, tmp_path, monkeypatch):
    from autonomy_at_scale.des import DESEngine

    def forbidden(*args, **kwargs):
        pytest.fail("offline renderer invoked the DES")

    monkeypatch.setattr(DESEngine, "__init__", forbidden)
    directory = recordings / "stress"
    original = checksums(directory)
    replay, export = load_run(directory)
    view = RunFigure(replay, overview_geometry(export))
    output = tmp_path / "stress.gif"
    count = render_animation(view, output, fps=10, speed=2, start=10, end=13)
    with Image.open(output) as file:
        assert isinstance(file, GifImageFile) and file.n_frames == count == 16
        first = np.asarray(file.convert("RGB"))
        file.seek(5)
        during = np.asarray(file.convert("RGB"))
        file.seek(15)
        after = np.asarray(file.convert("RGB"))
        assert not np.array_equal(first, during)
        view.figure.canvas.draw()
        x, y = view.axes.transData.transform(replay.frame(11).positions[0, 4])
        column = round(x * file.width / view.figure.bbox.width)
        row = round(file.height - y * file.height / view.figure.bbox.height)

        def has_highlight(pixels):
            patch = pixels[row - 12 : row + 12, column - 12 : column + 12].astype(int)
            # GIF quantizes the exact Matplotlib color into an indexed palette.
            return np.all(np.abs(patch - (184, 0, 33)) <= 8, axis=2).any()

        assert not has_highlight(first) and has_highlight(during) and not has_highlight(after)

    assert replay.frame(10).positions[0, 1] != replay.frame(11).positions[0, 1]
    view.draw(11)
    highlight = {p.get_gid() for p in view.axes.patches}
    assert {"contact-robot-1", "contact-robot-4"} <= highlight
    if FFMpegWriter.isAvailable():
        assert (
            render_animation(view, tmp_path / "stress.mp4", fps=10, speed=2, start=10, end=13) == 16
        )
        assert (tmp_path / "stress.mp4").read_bytes()[4:8] == b"ftyp"
    else:
        with pytest.raises(ValueError, match="FFmpeg is unavailable"):
            render_animation(view, tmp_path / "stress.mp4", fps=10, speed=2, start=10, end=13)
    assert checksums(directory) == original
    print("T11", count, output.stat().st_size, "FFmpeg", FFMpegWriter.isAvailable())
