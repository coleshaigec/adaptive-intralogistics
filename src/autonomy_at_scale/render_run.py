"""Headless animation and exact-time frames from completed run artifacts."""

import argparse
from collections.abc import Iterator
from math import isfinite
from pathlib import Path
from typing import Any

from matplotlib.animation import FFMpegWriter, PillowWriter
from matplotlib.patches import Circle, Patch
from shapely import from_wkb
from shapely.geometry import Polygon

from autonomy_at_scale.facility import (
    Destination,
    Dock,
    EmbeddedGraph,
    HoldingBuffer,
    PhysicalParameters,
    Vertex,
)
from autonomy_at_scale.facility_render import (
    OverviewGeometry,
    OverviewRegion,
    _base,
    _overview_legend,
    _polygon,
)
from autonomy_at_scale.visual_replay import Replay, load_run

ROBOT_COLOR = "#204680"
PEDESTRIAN_COLOR = "#813d56"
CONTACT_COLOR = "#b80021"


def overview_geometry(export: dict[str, Any]) -> OverviewGeometry:
    """Decode only the actual recorded geometry needed by the overview."""

    def region(row):
        return from_wkb(bytes.fromhex(row["wkb_le_hex"]))

    def polygon(row) -> Polygon:
        shape = region(row)
        if not isinstance(shape, Polygon):
            raise ValueError("expected a polygon in the facility export")
        return shape

    def geometry(key):
        return region(export[key])

    try:
        return OverviewGeometry(
            PhysicalParameters(**export["physical"]),
            geometry("workspace"),
            geometry("robot_space"),
            geometry("bypass_space"),
            geometry("pedestrian_space"),
            tuple(
                OverviewRegion(r["identifier"], region(r["region"])) for r in export["crossings"]
            ),
            OverviewRegion(export["passage"]["identifier"], region(export["passage"]["region"])),
            tuple(
                Destination(
                    r["identifier"],
                    r["name"],
                    polygon(r["footprint"]),
                    tuple(r["reference"]),
                    r["pedestrian_vertex"],
                    tuple(r["docks"]),
                )
                for r in export["destinations"]
            ),
            tuple(
                HoldingBuffer(
                    r["identifier"], polygon(r["region"]), r["entrance"], r["exit"], r["capacity"]
                )
                for r in export["buffers"]
            ),
            tuple(Dock(**r) for r in export["docks"]),
            EmbeddedGraph(
                {
                    name: Vertex(r["identifier"], tuple(r["position"]), r["role"], r["waiting"])
                    for name, r in export["robot"]["vertices"].items()
                },
                (),
            ),
        )
    except (TypeError, ValueError, KeyError) as error:
        raise ValueError(f"invalid exported facility overview: {error}") from error


class RunFigure:
    """Static background reused by the frame exporter and animation encoder."""

    def __init__(
        self, replay: Replay, geometry: OverviewGeometry, *, identifiers: bool = False
    ) -> None:
        self.replay = replay
        self.geometry = geometry
        self.identifiers = identifiers
        self.figure, self.axes = _base(geometry, "")
        self.clock = self.axes.title
        self.clock.set_fontsize(16)
        self.status = self.axes.text(0.5, 1.015, "", transform=self.axes.transAxes, ha="center")
        self.figure.subplots_adjust(top=0.89)
        self.occupancy_labels = {
            gid.removeprefix("capacity-"): label
            for label in self.axes.texts
            if (gid := label.get_gid()) is not None and gid.startswith("capacity-")
        }
        # An actual polygon overlay uses the recorded passage geometry.
        before = len(self.axes.patches)
        _polygon(self.axes, geometry.passage.region, CONTACT_COLOR, "passage-violation", alpha=0.65)
        self.passage_patches = tuple(self.axes.patches[before:])
        for patch in self.passage_patches:
            patch.set_zorder(12)
        self._dynamic = []
        legend = _overview_legend()
        for handle in legend:
            if handle.get_label() == "Holding buffer":
                handle.set_label("Holding buffer (logical members)")
        self.figure.legend(
            handles=[
                *legend,
                Patch(color=ROBOT_COLOR, label="Robot footprint"),
                Patch(
                    facecolor="none", edgecolor=PEDESTRIAN_COLOR, label="Pedestrian exclusion disk"
                ),
                Patch(facecolor="none", edgecolor=CONTACT_COLOR, label="Recorded violation"),
            ],
            loc="lower center",
            ncols=3,
            fontsize=7,
            frameon=False,
            bbox_to_anchor=(0.52, 0.03),
        )

    def draw(self, time: float) -> None:
        frame = self.replay.frame(time)
        for artist in self._dynamic:
            artist.remove()
        self._dynamic.clear()
        self.clock.set_text(f"Simulation time {time:.3f} s\n")
        for identifier, occupied in frame.occupancy.items():
            label = self.occupancy_labels.get(identifier)
            if label is not None:
                label.set_text(f"{identifier}: {occupied}/{self.replay.capacities[identifier]}")
        active_entities = {member for episode in frame.contacts for member in episode.subjects}
        for patch in self.passage_patches:
            patch.set_visible(
                any(e.resource == self.geometry.passage.identifier for e in frame.passages)
            )
        contact = self._diagnostic_status("Contacts", frame.contact_count, len(frame.contacts))
        passage = self._diagnostic_status("Passage", frame.passage_count, len(frame.passages))
        self.status.set_text(f"{contact}  |  {passage}")
        for identity, position in sorted(frame.positions.items()):
            kind, number = identity
            is_robot = kind == 0
            radius = (
                self.geometry.physical.robot_radius
                if is_robot
                else self.geometry.physical.pedestrian_exclusion_radius
            )
            color = ROBOT_COLOR if is_robot else PEDESTRIAN_COLOR
            active = identity in active_entities
            disk = Circle(
                position,
                radius,
                facecolor=color if is_robot else "none",
                edgecolor=CONTACT_COLOR if active else color,
                linewidth=2.4 if active else 1.1,
                zorder=20,
            )
            name = f"{'robot' if is_robot else 'pedestrian'}-{number}"
            disk.set_gid(f"contact-{name}" if active else name)
            self._dynamic.append(self.axes.add_patch(disk))
            if self.identifiers:
                self._dynamic.append(
                    self.axes.annotate(
                        f"{'R' if is_robot else 'P'}{number}",
                        position,
                        xytext=(5, 4),
                        textcoords="offset points",
                        fontsize=8,
                        color=CONTACT_COLOR if active else color,
                        zorder=21,
                    )
                )

    @staticmethod
    def _diagnostic_status(name: str, count: int | None, active: int) -> str:
        if count is None:
            return f"{name}: diagnostics unavailable"
        if count == 0:
            return f"{name}: none detected"
        return f"{name}: {count} recorded, {active} active"


def frame_times(start: float, end: float, fps: int, speed: float) -> Iterator[float]:
    """Sample from start at speed/fps, appending the requested endpoint once."""
    if type(fps) is not int or fps <= 0 or not isfinite(speed) or speed <= 0:
        raise ValueError("fps must be a positive integer and speed must be finite and positive")
    if not isfinite(start) or not isfinite(end) or not 0 <= start <= end:
        raise ValueError("invalid animation time range")
    spacing = speed / fps
    if start < end and (spacing == 0 or start + spacing <= start):
        raise ValueError("frame spacing is too small to represent")
    yield start
    index = 1
    previous = start
    while start < end:
        time = start + index * spacing
        if time >= end:
            yield end
            return
        if time <= previous:
            raise ValueError("frame spacing is too small to represent")
        yield time
        previous = time
        index += 1


def render_frame(view: RunFigure, time: float, output: Path) -> None:
    if output.suffix.lower() not in (".png", ".svg"):
        raise ValueError("frame output must end in .png or .svg")
    view.draw(time)
    view.figure.savefig(output, dpi=110)


def render_animation(
    view: RunFigure,
    output: Path,
    *,
    fps: int = 20,
    speed: float = 4,
    start: float | None = None,
    end: float | None = None,
) -> int:
    start = view.replay.start if start is None else start
    end = view.replay.horizon if end is None else end
    if not view.replay.start <= start <= end <= view.replay.horizon:
        raise ValueError("animation times must lie within the completed run")
    times = frame_times(start, end, fps, speed)
    first = next(times)
    suffix = output.suffix.lower()
    if suffix == ".mp4":
        if not FFMpegWriter.isAvailable():
            raise ValueError("FFmpeg is unavailable for MP4. Use .gif or export a PNG/SVG frame.")
        writer = FFMpegWriter(fps=fps, codec="h264")
    elif suffix == ".gif":
        writer = PillowWriter(fps=fps)
    else:
        raise ValueError("animation output must end in .mp4 or .gif")
    count = 1
    with writer.saving(view.figure, str(output), dpi=72):
        view.draw(first)
        writer.grab_frame()
        for time in times:
            view.draw(time)
            writer.grab_frame()
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--time", type=float, help="Export a PNG or SVG at this simulation time.")
    parser.add_argument("--start-time", type=float)
    parser.add_argument("--end-time", type=float)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--speed", type=float, default=4)
    parser.add_argument("--identifiers", action="store_true")
    args = parser.parse_args()
    try:
        directory = args.run_dir.resolve()
        output = args.output.resolve()
        if output.is_relative_to(directory):
            raise ValueError("output must be outside the recorded run directory")
        if args.time is not None and (args.start_time is not None or args.end_time is not None):
            raise ValueError("--time cannot be combined with animation time bounds")
        replay, export = load_run(directory)
        view = RunFigure(replay, overview_geometry(export), identifiers=args.identifiers)
        if args.time is not None:
            render_frame(view, args.time, output)
        else:
            count = render_animation(
                view,
                output,
                fps=args.fps,
                speed=args.speed,
                start=args.start_time,
                end=args.end_time,
            )
            print(f"Rendered {count} frames to {output}")
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
