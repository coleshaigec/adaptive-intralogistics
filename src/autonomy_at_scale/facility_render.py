"""Headless facility rendering and static review exports."""

import argparse
import csv
import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as PlotPath
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, mapping
from shapely.geometry.base import BaseGeometry
from shapely.geometry.polygon import orient

from autonomy_at_scale.facility import (
    WEST_TERMINALS,
    Destination,
    Dock,
    Edge,
    EmbeddedGraph,
    Facility,
    HoldingBuffer,
    PhysicalParameters,
    build_facility,
)
from autonomy_at_scale.facility_diagnostics import (
    ODDiagnostics,
    diagnose_od,
    validate_geometry,
    verify_dock_access,
)

PRIMARY = "#95c9a1"
BYPASS = "#77a8d8"
WALKWAY = "#edaaa0"
CROSSING = "#a07550"
ROBOT_EDGE = "#195a37"
PEDESTRIAN_EDGE = "#9a332b"


def _polygon(
    ax: Axes,
    geometry: BaseGeometry,
    color: str,
    identifier: str,
    *,
    alpha: float = 1,
    hatch: str = "",
    border: str = "none",
) -> None:
    if isinstance(geometry, Polygon):
        coordinates = []
        codes = []
        polygon = orient(geometry)
        for ring in (polygon.exterior, *polygon.interiors):
            coordinates.extend(ring.coords)
            codes.extend(
                [PlotPath.MOVETO, *([PlotPath.LINETO] * (len(ring.coords) - 2)), PlotPath.CLOSEPOLY]
            )
        patch = PathPatch(
            PlotPath(coordinates, codes),
            facecolor=color,
            edgecolor=border,
            linewidth=0.55,
            alpha=alpha,
            hatch=hatch,
        )
        patch.set_gid(identifier)
        ax.add_patch(patch)
    elif isinstance(geometry, (MultiPolygon, GeometryCollection)):
        for index, part in enumerate(geometry.geoms):
            _polygon(
                ax, part, color, f"{identifier}-{index}", alpha=alpha, hatch=hatch, border=border
            )


@dataclass(frozen=True, slots=True)
class OverviewRegion:
    identifier: str
    region: BaseGeometry


@dataclass(frozen=True, slots=True)
class OverviewGeometry:
    """Subset of the static specification used by the shared overview."""

    physical: PhysicalParameters
    workspace: BaseGeometry
    robot_space: BaseGeometry
    bypass_space: BaseGeometry
    pedestrian_space: BaseGeometry
    crossings: tuple[OverviewRegion, ...]
    passage: OverviewRegion
    destinations: tuple[Destination, ...]
    buffers: tuple[HoldingBuffer, ...]
    docks: tuple[Dock, ...]
    robot: EmbeddedGraph


def _base(facility: Facility | OverviewGeometry, title: str) -> tuple[Figure, Axes]:
    figure = Figure(figsize=(8.1, 11.8))
    figure.subplots_adjust(left=0.12, right=0.96, top=0.94, bottom=0.15)
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    ax.set(
        xlim=(-2, facility.physical.width + 2),
        ylim=(-4, facility.physical.length + 2),
        xlabel="East (m)",
        ylabel="North (m)",
        title=title,
    )
    ax.set_aspect("equal", adjustable="box")
    _polygon(ax, facility.workspace, "#f2f3f1", "workspace", border="#292e29")
    _polygon(ax, facility.robot_space, PRIMARY, "robot-space")
    _polygon(ax, facility.bypass_space, BYPASS, "perimeter-bypass")
    _polygon(ax, facility.pedestrian_space, WALKWAY, "pedestrian-space")
    for crossing in facility.crossings:
        _polygon(
            ax,
            crossing.region,
            "#f3cb88",
            f"crossing-{crossing.identifier}",
            hatch="xx",
            border=CROSSING,
            alpha=0.8,
        )
    _polygon(ax, facility.passage.region, "#efb244", "narrow", border="#936622", alpha=0.75)
    for destination in facility.destinations:
        _polygon(
            ax,
            destination.footprint,
            "#fbfaf5",
            f"destination-{destination.identifier}",
            border="#343b36",
        )
        ax.text(
            *destination.reference,
            destination.name,
            ha="center",
            va="center",
            fontsize=7.4,
            clip_on=True,
            zorder=9,
            gid=f"label-{destination.identifier}",
        )
    for buffer in facility.buffers:
        _polygon(
            ax,
            buffer.region,
            "#ccdfb2",
            f"buffer-{buffer.identifier}",
            hatch="//",
            border="#6e8160",
            alpha=0.62,
        )
        centre = buffer.region.centroid
        _, _, _, top = buffer.region.bounds
        ax.text(
            centre.x,
            top + 0.2,
            f"{buffer.identifier} — capacity {buffer.capacity}",
            ha="center",
            va="bottom",
            fontsize=6.6,
            clip_on=True,
            zorder=9,
            gid=f"capacity-{buffer.identifier}",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 0.35},
        )
    for dock in facility.docks:
        x, y = facility.robot.vertices[dock.vertex].position
        ax.plot(
            x, y, "s", color="#634071", markersize=3.3, linestyle="none", gid=dock.vertex, zorder=8
        )
    for buffer in facility.buffers:
        for name, marker, color in (
            (buffer.entrance, "^", "#126b5d"),
            (buffer.exit, "v", "#3e51a2"),
        ):
            x, y = facility.robot.vertices[name].position
            ax.plot(x, y, marker, color=color, markersize=4.3, linestyle="none", gid=name, zorder=8)
    ax.plot([3, 13], [-1.5, -1.5], color="#292e29", lw=1.4)
    ax.text(8, -1.0, "10 m", ha="center", va="bottom", fontsize=7)
    return figure, ax


def _segments(graph: EmbeddedGraph, edges: Iterable[Edge]) -> list[list[tuple[float, float]]]:
    return [
        [graph.vertices[edge.source].position, graph.vertices[edge.destination].position]
        for edge in edges
    ]


def _draw_edges(
    ax: Axes,
    graph: EmbeddedGraph,
    edges: Iterable[Edge],
    color: str,
    identifier: str,
    *,
    width: float = 0.6,
    style: str = "solid",
    alpha: float = 1,
) -> None:
    lines = LineCollection(
        _segments(graph, edges),
        colors=color,
        linewidths=width,
        linestyles=style,
        alpha=alpha,
        zorder=6,
    )
    lines.set_gid(identifier)
    ax.add_collection(lines)


def _graph_overlay(ax: Axes, facility: Facility) -> None:
    robot = facility.robot
    pedestrian = facility.pedestrian
    _draw_edges(
        ax,
        pedestrian,
        pedestrian.edges,
        PEDESTRIAN_EDGE,
        "pedestrian-edges",
        style="dashed",
        width=0.85,
    )
    _draw_edges(ax, robot, robot.edges, ROBOT_EDGE, "robot-edges", alpha=0.72)
    _draw_edges(
        ax,
        robot,
        (edge for edge in robot.edges if edge.identifier in facility.exposed_edges),
        "#bd5c17",
        "exposed-edges",
        width=0.95,
    )
    for graph, color, identifier in (
        (robot, ROBOT_EDGE, "robot-vertices"),
        (pedestrian, PEDESTRIAN_EDGE, "pedestrian-vertices"),
    ):
        coordinates = [vertex.position for vertex in graph.vertices.values() if not vertex.waiting]
        x, y = zip(*coordinates, strict=True)
        ax.scatter(x, y, s=4.0, color=color, linewidths=0, zorder=7, gid=identifier)
    for role, marker in (("crossing_entry", "|"), ("crossing_exit", "+")):
        coordinates = [vertex.position for vertex in robot.vertices.values() if vertex.role == role]
        x, y = zip(*coordinates, strict=True)
        ax.scatter(x, y, marker=marker, s=16, color="#51251b", linewidths=0.8, zorder=8, gid=role)
    arrows = []
    for edge in robot.edges:
        if edge.length < 1.5:
            continue
        if edge.infrastructure in {
            "junction",
            "dock_access",
            "buffer_entry_access",
            "buffer_exit_access",
            "narrow",
            "bypass_turn",
        }:
            continue
        (x, y), (tx, ty) = _segments(robot, (edge,))[0]
        arrows.append(((x + tx) / 2, (y + ty) / 2, (tx - x) / edge.length, (ty - y) / edge.length))
    ax.quiver(
        *zip(*arrows, strict=True),
        angles="xy",
        scale_units="xy",
        scale=1,
        width=0.0025,
        pivot="middle",
        color=ROBOT_EDGE,
        zorder=7,
        gid="robot-directions",
    )


def _overview_legend() -> list[Patch | Line2D]:
    return [
        Patch(color=PRIMARY, label="Primary robot infrastructure"),
        Patch(color=BYPASS, label="Robot-exclusive perimeter"),
        Patch(color=WALKWAY, label="Pedestrian walkway"),
        Patch(facecolor="#f3cb88", edgecolor=CROSSING, hatch="xx", label="Pedestrian precedence"),
        Patch(color="#efb244", label="Capacity-one passage"),
        Patch(facecolor="#ccdfb2", edgecolor="#6e8160", hatch="//", label="Holding buffer"),
        Line2D([], [], color="#634071", marker="s", linestyle="none", label="Dock (waiting)"),
        Line2D([], [], color="#126b5d", marker="^", linestyle="none", label="Buffer entrance"),
        Line2D([], [], color="#3e51a2", marker="v", linestyle="none", label="Buffer exit"),
    ]


def representative_pair(diagnostics: ODDiagnostics) -> tuple[str, str]:
    """Select maximum cross-side detour ratio, breaking ties lexicographically."""
    index = {name: i for i, name in enumerate(diagnostics.terminals)}
    return min(
        (
            pair
            for pair in diagnostics.routes
            if (pair[0] in WEST_TERMINALS) != (pair[1] in WEST_TERMINALS)
        ),
        key=lambda pair: (-diagnostics.detour_ratio[index[pair[0]], index[pair[1]]], pair),
    )


def facility_figures(facility: Facility, diagnostics: ODDiagnostics) -> dict[str, Figure]:
    """Construct review figures directly from the supplied geometry and OD routes."""
    overview, ax = _base(facility, "Facility · abstract holding buffers")
    ax.legend(
        handles=_overview_legend(),
        loc="upper center",
        bbox_to_anchor=(0.5, -0.055),
        ncol=2,
        fontsize=7.4,
        frameon=False,
    )

    embedded, ax = _base(facility, "Embedded transportation graphs")
    _graph_overlay(ax, facility)
    legend = [
        Line2D([], [], color=ROBOT_EDGE, label="Directed robot motion"),
        Line2D([], [], color=PEDESTRIAN_EDGE, ls="--", label="Bidirectional pedestrian motion"),
        Line2D([], [], color="#bd5c17", label="Pedestrian-exposed robot motion"),
        Line2D([], [], color="#51251b", marker="|", linestyle="none", label="Crossing entry"),
        Line2D([], [], color="#51251b", marker="+", linestyle="none", label="Crossing exit"),
        *_overview_legend()[-3:],
    ]
    ax.legend(
        handles=legend,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.055),
        ncol=2,
        fontsize=7.4,
        frameon=False,
    )

    detail, ax = _base(facility, "Central passage and lane transitions")
    ax.set(xlim=(16, 46), ylim=(45, 62))
    detail.set_size_inches(10, 6)
    detail.subplots_adjust(left=0.09, right=0.97, top=0.90, bottom=0.25)
    _graph_overlay(ax, facility)
    crossing_centre = facility.passage.region.centroid
    ax.text(
        crossing_centre.x,
        crossing_centre.y + 0.9,
        "Bidirectional · capacity one",
        ha="center",
        va="bottom",
        fontsize=8,
        zorder=9,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.83},
    )
    ax.legend(
        handles=legend,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=2,
        fontsize=7.4,
        frameon=False,
    )

    pair = representative_pair(diagnostics)
    nominal, safe = diagnostics.routes[pair]
    route, ax = _base(
        facility, f"{pair[0]} → {pair[1]} · detour {safe.distance / nominal.distance:.2f}×"
    )
    _draw_edges(ax, facility.robot, nominal.edges, "#24224e", "route-nominal", width=2.5)
    _draw_edges(ax, facility.robot, safe.edges, "#ad2e65", "route-safe", style="dashed", width=2.0)
    ax.legend(
        handles=[
            Line2D([], [], color="#24224e", label=f"Nominal · {nominal.distance:.2f} m"),
            Line2D(
                [],
                [],
                color="#ad2e65",
                ls="--",
                label=f"Pedestrian-independent · {safe.distance:.2f} m",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.055),
        ncol=2,
        fontsize=8,
        frameon=False,
    )
    return {
        "overview": overview,
        "embedded_graph": embedded,
        "graph_detail": detail,
        "route_comparison": route,
    }


def render_facility(
    facility: Facility, diagnostics: ODDiagnostics, directory: Path
) -> tuple[Path, ...]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, figure in facility_figures(facility, diagnostics).items():
        for extension in ("png", "svg"):
            path = directory / f"{name}.{extension}"
            figure.savefig(path, dpi=180, metadata={"Creator": "Autonomy at Scale"})
            paths.append(path)
    return tuple(paths)


def _matrix_csv(path: Path, labels: Sequence[str], matrix: np.ndarray) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("from/to", *labels))
        for label, row in zip(labels, matrix, strict=True):
            writer.writerow(
                (label, *("" if np.isnan(value) else repr(float(value)) for value in row))
            )


def export_diagnostics(facility: Facility, diagnostics: ODDiagnostics, directory: Path) -> None:
    """Write the static candidate, matrices and actual representative route edge IDs."""
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("nominal_distance", "safe_distance", "detour_ratio", "nominal_time", "safe_time"):
        _matrix_csv(directory / f"{name}.csv", diagnostics.terminals, getattr(diagnostics, name))

    def graph_data(graph: EmbeddedGraph) -> dict[str, object]:
        return {
            "vertices": [asdict(vertex) for vertex in graph.vertices.values()],
            "edges": [asdict(edge) for edge in graph.edges],
        }

    geometry = {
        name: mapping(getattr(facility, name))
        for name in (
            "workspace",
            "obstacles",
            "robot_space",
            "through_space",
            "pedestrian_space",
            "bypass_space",
            "exposure_zone",
        )
    }
    paths = []
    for (source, destination), (nominal, safe) in diagnostics.routes.items():
        for mode, route in (("nominal", nominal), ("pedestrian_independent", safe)):
            paths.append(
                {
                    "from": source,
                    "to": destination,
                    "mode": mode,
                    "source_dock": route.source,
                    "destination_dock": route.destination,
                    "distance_m": route.distance,
                    "time_s": route.distance / facility.physical.robot_speed,
                    "classifications": route.infrastructure,
                    "edge_ids": [edge.identifier for edge in route.edges],
                    "uses_perimeter": any(edge.infrastructure == "bypass" for edge in route.edges),
                    "uses_narrow": any(
                        edge.identifier in facility.passage.edges for edge in route.edges
                    ),
                    "exposed": any(
                        edge.identifier in facility.exposed_edges for edge in route.edges
                    ),
                }
            )
    with (directory / "routes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(paths[0]))
        writer.writeheader()
        writer.writerows(
            {
                **row,
                "classifications": "|".join(row["classifications"]),
                "edge_ids": "|".join(row["edge_ids"]),
            }
            for row in paths
        )
    snapshot = {
        "schema_version": 2,
        "units": "metres, seconds",
        "physical": asdict(facility.physical),
        "geometry": geometry,
        "robot": graph_data(facility.robot),
        "pedestrian": graph_data(facility.pedestrian),
        "destinations": [
            {**asdict(item), "footprint": mapping(item.footprint)} for item in facility.destinations
        ],
        "docks": [asdict(item) for item in facility.docks],
        "docking_regions": [mapping(item) for item in facility.docking_regions],
        "buffer_access_regions": {
            name: mapping(region) for name, region in facility.buffer_access_regions.items()
        },
        "dock_access": [asdict(item) for item in verify_dock_access(facility)],
        "buffers": [{**asdict(item), "region": mapping(item.region)} for item in facility.buffers],
        "paired_lanes": [
            {**asdict(item), "corridor": mapping(item.corridor)} for item in facility.paired_lanes
        ],
        "passage": {**asdict(facility.passage), "region": mapping(facility.passage.region)},
        "crossings": [
            {**asdict(item), "region": mapping(item.region)} for item in facility.crossings
        ],
        "exposed_edges": sorted(facility.exposed_edges),
        "minimum_clearance": asdict(validate_geometry(facility)),
        "representative_pair": representative_pair(diagnostics),
        "paths": paths,
    }
    (directory / "facility.json").write_text(
        json.dumps(snapshot, ensure_ascii=False, separators=(",", ":")) + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/p1.4b"))
    args = parser.parse_args()
    facility = build_facility()
    validation = validate_geometry(facility)
    if validation.issues:
        raise SystemExit("\n".join(validation.issues))
    diagnostics = diagnose_od(facility)
    export_diagnostics(facility, diagnostics, args.output)
    render_facility(facility, diagnostics, args.output)
    print(f"Minimum clearance {validation.minimum_clearance:.6f} m on {validation.minimum_edge}")
    print(f"Exported {len(diagnostics.routes)} ordered OD pairs and four figures to {args.output}")


if __name__ == "__main__":
    main()
