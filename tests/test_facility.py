import json
from dataclasses import FrozenInstanceError, asdict, fields
from itertools import permutations
from math import dist, fsum, isfinite, pi
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest
from matplotlib.collections import LineCollection
from matplotlib.image import imread
from shapely.geometry import LineString, Point, Polygon, box, shape
from shapely.ops import unary_union

from autonomy_at_scale.facility import (
    TERMINALS,
    Edge,
    Facility,
    build_facility,
    centre_clearance,
    crossing_checkpoints,
    pedestrian_conflict,
)
from autonomy_at_scale.facility_diagnostics import (
    DISTANCE_TOLERANCE,
    DirectedDistances,
    ODDiagnostics,
    diagnose_od,
    footprints_separated,
    shortest_distances,
    strictly_separated,
    terminal_route,
    validate_geometry,
    verify_dock_access,
)
from autonomy_at_scale.facility_render import facility_figures, render_facility, representative_pair


@pytest.fixture(scope="module")
def facility() -> Facility:
    return build_facility()


@pytest.fixture(scope="module")
def diagnostics(facility: Facility) -> ODDiagnostics:
    return diagnose_od(facility)


def test_p1_4a_t01_approved_physical_parameters(facility: Facility) -> None:
    p = facility.physical
    assert (p.width, p.length) == (60, 100)
    assert (p.robot_radius, p.robot_speed, p.pedestrian_speed, p.pedestrian_max_speed) == (
        0.40,
        1.50,
        1.30,
        2.00,
    )
    assert (p.pedestrian_exclusion_radius, p.static_margin) == (0.50, 0.10)
    assert (p.corridor_width, p.lane_separation, p.passage_width, p.walkway_width) == (
        3.00,
        1.50,
        1.10,
        2.50,
    )
    assert (p.robot_separation_margin, p.pedestrian_separation_margin) == (0.20, 0.20)
    assert (p.static_clearance, p.robot_separation, p.pedestrian_separation) == pytest.approx(
        (0.50, 1.00, 1.10), abs=2e-16, rel=0
    )


def test_p1_4a_t02_destination_access(facility: Facility) -> None:
    destinations = {item.identifier: item for item in facility.destinations}
    assert len(facility.destinations) == len(destinations) == 8
    personnel = {"break_room", "staff_entrance"}
    assert set(destinations) == {*TERMINALS, *personnel}
    assert {item.identifier for item in facility.destinations if item.docks} == set(TERMINALS)
    assert all(
        item.pedestrian_vertex in facility.pedestrian.vertices for item in destinations.values()
    )
    for name in personnel:
        assert not destinations[name].docks
        assert all(name not in vertex for vertex in facility.robot.vertices)
        assert not facility.robot_space.intersects(destinations[name].footprint)
    for name in ("receiving", "dispatch"):
        for dock in destinations[name].docks:
            assert any(edge.destination == dock for edge in facility.robot.edges)
            assert any(edge.source == dock for edge in facility.robot.edges)


def test_p1_4a_t03_destination_spatial_topology(facility: Facility) -> None:
    positions = {item.identifier: item.reference for item in facility.destinations}
    for names, west in [
        (("receiving", "A", "C", "dispatch"), True),
        (("break_room", "B", "D", "staff_entrance"), False),
    ]:
        xs, ys = zip(*(positions[name] for name in names), strict=True)
        assert all((x < 30) is west for x in xs)
        assert all(a > b for a, b in zip(ys[:-1], ys[1:], strict=True))
    assert isinstance(facility.bypass_space, Polygon)
    enclosure = Polygon(facility.bypass_space.exterior)
    assert enclosure.covers(facility.robot_space)
    assert all(enclosure.covers(Point(position)) for position in positions.values())
    west, east = facility.passage.entrances
    assert (
        facility.robot.vertices[west].position[0] < 30 < facility.robot.vertices[east].position[0]
    )
    for entrance in (west, east):
        assert any(
            edge.source == entrance and edge.infrastructure == "junction"
            for edge in facility.robot.edges
        )
        assert any(
            edge.destination == entrance and edge.infrastructure == "junction"
            for edge in facility.robot.edges
        )


def test_p1_4a_t04_directed_graph_integrity(facility: Facility) -> None:
    for graph, robot in ((facility.robot, True), (facility.pedestrian, False)):
        assert len({v.identifier for v in graph.vertices.values()}) == len(graph.vertices)
        assert len({e.identifier for e in graph.edges}) == len(graph.edges)
        for vertex in graph.vertices.values():
            assert all(map(isfinite, vertex.position))
        for edge in graph.edges:
            assert edge.source in graph.vertices and edge.destination in graph.vertices
            a, b = graph.vertices[edge.source].position, graph.vertices[edge.destination].position
            assert isfinite(edge.length) and edge.length > 0
            assert edge.length == dist(a, b)
            assert edge.duration == (edge.length / 1.50 if robot else None)
    assert set(facility.robot.vertices).isdisjoint(facility.pedestrian.vertices)


def test_p1_4a_t05_paired_lanes(facility: Facility) -> None:
    p = facility.physical
    corridor = box(0, 0, 10, 3)
    # Lane sections start after the junction shoulder, so only sidewall clearance governs.
    east = LineString([(1, 0.75), (9, 0.75)])
    west = LineString([(9, 2.25), (1, 2.25)])
    assert east.distance(west) == p.lane_separation == 1.50
    assert east.distance(west) > p.robot_separation
    assert centre_clearance(east, corridor) == centre_clearance(west, corridor) == 0.75
    index = {edge.identifier: edge for edge in facility.robot.edges}
    for pair in facility.paired_lanes:
        one, two = (
            LineString(
                [
                    facility.robot.vertices[index[direction[0]].source].position,
                    *(
                        facility.robot.vertices[index[name].destination].position
                        for name in direction
                    ),
                ]
            )
            for direction in pair.directions
        )
        assert one.distance(two) == p.lane_separation
        assert not one.equals(two)
        assert all(
            centre_clearance(line, pair.corridor) >= p.static_clearance for line in (one, two)
        )
        (ax, ay), (bx, by) = one.coords[0], one.coords[-1]
        (cx, cy), (dx, dy) = two.coords[0], two.coords[-1]
        assert (bx - ax, by - ay) == (cx - dx, cy - dy)
    assert {
        edge_id
        for pair in facility.paired_lanes
        for direction in pair.directions
        for edge_id in direction
    } == {
        edge.identifier
        for edge in facility.robot.edges
        if edge.infrastructure in {"primary", "primary_access", "bypass", "bypass_access"}
    }


def test_p1_4a_t06_narrow_passage(facility: Facility) -> None:
    p = facility.physical
    body = box(0, -0.55, 10, 0.55)
    permitted = unary_union([box(-1, -0.55, 0, 0.55), body, box(10, -0.55, 11, 0.55)])
    centreline = LineString([(0, 0), (10, 0)])
    shifted = LineString([(0, 0.10), (10, 0.10)])
    assert centre_clearance(centreline, permitted) == 0.55 >= p.static_clearance
    assert centre_clearance(shifted, permitted) == pytest.approx(0.45, abs=1e-15)
    assert centre_clearance(shifted, permitted) < p.static_clearance
    passage = facility.passage
    assert passage.width == 1.10
    assert passage.region.bounds[3] - passage.region.bounds[1] == pytest.approx(1.10, abs=1e-13)
    edges = [edge for edge in facility.robot.edges if edge.identifier in passage.edges]
    assert [(e.source, e.destination) for e in edges] == [
        passage.entrances,
        tuple(reversed(passage.entrances)),
    ]
    assert passage.capacity == 1 and all(
        edge.infrastructure == passage.identifier for edge in edges
    )
    for edge in edges:
        assert (
            centre_clearance(
                facility.robot.motion(edge), facility.robot_space, (facility.obstacles,)
            )
            >= p.static_clearance
        )
    assert all(
        not v.waiting
        for v in facility.robot.vertices.values()
        if passage.region.covers(Point(v.position))
    )


def test_p1_4a_t07_swept_motion_against_obstacle(facility: Facility) -> None:
    obstacle = box(4, 4, 6, 6)
    workspace = box(-2, -2, 12, 12)
    observed = []
    for y in (5, 3.6, 3.4):
        motion = LineString([(0, y), (10, y)])
        assert not obstacle.covers(Point(motion.coords[0]))
        assert not obstacle.covers(Point(motion.coords[-1]))
        observed.append(centre_clearance(motion, workspace, (obstacle,)))
    assert observed == pytest.approx([0, 0.40, 0.60], abs=1e-14, rel=0)
    assert [value >= facility.physical.static_clearance for value in observed] == [
        False,
        False,
        True,
    ]


def test_p1_4a_t08_entire_candidate_is_geometrically_admissible(facility: Facility) -> None:
    validation = validate_geometry(facility)
    assert validation.issues == ()
    assert validation.minimum_clearance + DISTANCE_TOLERANCE >= facility.physical.static_clearance
    edge = next(edge for edge in facility.robot.edges if edge.identifier == validation.minimum_edge)
    assert (
        centre_clearance(facility.robot.motion(edge), facility.robot_space, (facility.obstacles,))
        == validation.minimum_clearance
    )
    assert facility.workspace.covers(facility.robot_space)
    assert facility.robot_space.intersection(facility.obstacles).area <= DISTANCE_TOLERANCE


def _holding_checks(facility: Facility, name: str) -> None:
    vertex = facility.robot.vertices[name]
    point = Point(vertex.position)
    assert vertex.waiting
    assert any(edge.source == name for edge in facility.robot.edges)
    assert any(edge.destination == name for edge in facility.robot.edges)
    assert all(not crossing.region.covers(point) for crossing in facility.crossings)
    assert not facility.passage.region.covers(point)
    assert (
        centre_clearance(point, facility.robot_space, (facility.obstacles,)) + DISTANCE_TOLERANCE
        >= facility.physical.static_clearance
    )
    for edge in facility.robot.edges:
        if edge.infrastructure not in {"dock_access", "buffer_entry_access", "buffer_exit_access"}:
            assert (
                facility.robot.motion(edge).distance(point) + DISTANCE_TOLERANCE
                >= facility.physical.robot_separation
            ), (name, edge.identifier)


def test_p1_4a_t09_docks(facility: Facility) -> None:
    assert len(facility.docks) == 12
    positions = {
        name: facility.robot.vertices[name].position
        for name in (dock.vertex for dock in facility.docks)
    }
    assert len(set(positions.values())) == 12
    for terminal in TERMINALS:
        one, two = [dock for dock in facility.docks if dock.terminal == terminal]
        assert one.capacity == two.capacity == 1
        assert (
            dist(positions[one.vertex], positions[two.vertex]) >= facility.physical.robot_separation
        )
        for dock in (one, two):
            assert facility.robot.vertices[dock.vertex].role == "dock"
            _holding_checks(facility, dock.vertex)


def _all_docks_reachable(facility: Facility, excluded: frozenset[str] = frozenset()) -> None:
    distances = shortest_distances(facility.robot, excluded)
    for first, second in permutations(facility.docks, 2):
        if first.terminal != second.terminal:
            distance = distances.distance(first.vertex, second.vertex)
            assert isfinite(distance) and distance > 0, (first, second)


def test_p1_4a_t11_nominal_reachability(facility: Facility, diagnostics: ODDiagnostics) -> None:
    assert len(diagnostics.routes) == 30
    assert all(
        isfinite(nominal.distance) and nominal.distance > 0
        for nominal, _ in diagnostics.routes.values()
    )
    _all_docks_reachable(facility)


def test_p1_4a_t12_pedestrian_independent_reachability(
    facility: Facility, diagnostics: ODDiagnostics
) -> None:
    _all_docks_reachable(facility, facility.exposed_edges)
    assert len(diagnostics.routes) == 30
    for _, safe in diagnostics.routes.values():
        assert safe.distance > 0 and isfinite(safe.distance)
        assert all(edge.identifier not in facility.exposed_edges for edge in safe.edges)
    bypass_kinds = {"bypass", "bypass_turn", "bypass_access"}
    perimeter_ports = {
        vertex
        for edge in facility.robot.edges
        if edge.infrastructure in bypass_kinds
        for vertex in (edge.source, edge.destination)
    }
    perimeter_and_docks = perimeter_ports | {dock.vertex for dock in facility.docks}
    perimeter_edges = {
        edge.identifier
        for edge in facility.robot.edges
        if edge.source in perimeter_and_docks and edge.destination in perimeter_and_docks
    }
    assert perimeter_edges.isdisjoint(facility.exposed_edges)
    # The ring, exterior feeders and their local turns suffice without primary sections.
    _all_docks_reachable(
        facility,
        frozenset(
            edge.identifier
            for edge in facility.robot.edges
            if edge.identifier not in perimeter_edges
        ),
    )
    for edge in facility.robot.edges:
        if edge.infrastructure in bypass_kinds:
            line = facility.robot.motion(edge)
            assert edge.identifier not in facility.exposed_edges
            assert not line.intersects(facility.exposure_zone)
            assert not pedestrian_conflict(
                line, facility.pedestrian_space, facility.physical.pedestrian_separation
            )


def test_p1_4a_t13_pedestrian_reachability(facility: Facility) -> None:
    vertices = [item.pedestrian_vertex for item in facility.destinations]
    distances = shortest_distances(facility.pedestrian)
    assert sum(isfinite(distances.distance(a, b)) for a, b in permutations(vertices, 2)) == 56
    assert {"p/break_room", "p/staff_entrance"} <= set(vertices)
    assert set(vertices).isdisjoint(facility.robot.vertices)
    shared = unary_union([crossing.region for crossing in facility.crossings])
    for edge in facility.pedestrian.edges:
        assert not facility.pedestrian.motion(edge).intersects(
            facility.robot_space.difference(shared)
        )


def test_p1_4a_t14_crossing_and_parallel_conflicts(facility: Facility) -> None:
    centreline = LineString([(-5, 0), (5, 0)])
    pedestrian = [
        LineString(points)
        for points in [[(0, -5), (0, 5)], [(-5, 0.9), (5, 0.9)], [(-5, 2), (5, 2)]]
    ]
    assert centreline.intersects(pedestrian[0]) and not centreline.intersects(pedestrian[1])
    threshold = facility.physical.pedestrian_separation
    assert [pedestrian_conflict(centreline, p, threshold) for p in pedestrian] == [
        True,
        True,
        False,
    ]
    assert facility.exposed_edges == {
        edge_id for crossing in facility.crossings for edge_id in crossing.robot_edges
    }
    for edge in facility.robot.edges:
        line = facility.robot.motion(edge)
        assert (edge.identifier in facility.exposed_edges) is line.intersects(
            facility.exposure_zone
        )
        if pedestrian_conflict(line, facility.pedestrian_space, threshold):
            assert edge.identifier in facility.exposed_edges
    for crossing in facility.crossings:
        assert crossing.pedestrian_precedence and crossing.pedestrian_edges and crossing.robot_edges
        assert set(crossing.pedestrian_edges).isdisjoint(crossing.robot_edges)
        for name in (*crossing.approaches, *crossing.exits):
            assert not crossing.region.covers(Point(facility.robot.vertices[name].position))


def test_p1_4a_t15_waiting_permissions(facility: Facility) -> None:
    assert {name for name, vertex in facility.robot.vertices.items() if vertex.waiting} == {
        *(dock.vertex for dock in facility.docks),
        *(name for buffer in facility.buffers for name in (buffer.entrance, buffer.exit)),
    }
    for vertex in facility.robot.vertices.values():
        point = Point(vertex.position)
        if vertex.role in {"lane_port", "passage_port"} or facility.passage.region.covers(point):
            assert not vertex.waiting
        if any(crossing.region.covers(point) for crossing in facility.crossings):
            assert not vertex.waiting


def _weighted(source: str, destination: str, length: float) -> Edge:
    return Edge(f"{source}>{destination}", source, destination, length, None, "fixture")


def test_p1_4a_t16_independent_directed_shortest_path() -> None:
    coordinates = {"U": (0, 0), "W": (3, 0), "V": (6, 0), "X": (0, 4), "Y": (6, 4)}
    edges = [
        _weighted(a, b, dist(coordinates[a], coordinates[b]))
        for a, b in [("U", "W"), ("W", "V"), ("U", "X"), ("X", "Y"), ("Y", "V")]
    ]
    nominal = DirectedDistances(coordinates.keys(), edges)
    safe = DirectedDistances(coordinates.keys(), edges, {"W>V"})
    nr, sr = nominal.route("U", "V"), safe.route("U", "V")
    assert nr is not None and sr is not None
    assert nr.distance == 6 and tuple(edge.identifier for edge in nr.edges) == ("U>W", "W>V")
    assert sr.distance == 14 and tuple(edge.identifier for edge in sr.edges) == (
        "U>X",
        "X>Y",
        "Y>V",
    )
    assert sr.distance / nr.distance == 14 / 6
    assert nominal.route("V", "U") is None and safe.route("V", "U") is None


def test_p1_4a_t17_multiple_dock_fixture() -> None:
    sources, targets = ("U1", "U2"), ("V1", "V2")
    edges = [
        _weighted(a, b, n)
        for a, b, n in [("U1", "V1", 8), ("U1", "V2", 5), ("U2", "V1", 4), ("U2", "V2", 9)]
    ]
    for excluded, expected in [((), (4, "U2", "V1")), (("U2>V1",), (5, "U1", "V2"))]:
        graph = DirectedDistances(sources + targets, edges, excluded)
        route = terminal_route(graph, sources, targets)
        assert route is not None
        assert (route.distance, route.source, route.destination) == expected
        assert terminal_route(graph, targets, sources) is None


def test_p1_4a_t18_facility_matrix_invariants(
    facility: Facility, diagnostics: ODDiagnostics
) -> None:
    assert diagnostics.terminals == ("receiving", "A", "B", "C", "D", "dispatch")
    nominal, safe, detour = (
        diagnostics.nominal_distance,
        diagnostics.safe_distance,
        diagnostics.detour_ratio,
    )
    assert nominal.shape == safe.shape == detour.shape == (6, 6)
    assert not np.any(nominal.diagonal()) and not np.any(safe.diagonal())
    assert np.isnan(detour.diagonal()).all()
    off = ~np.eye(6, dtype=bool)
    assert np.isfinite(nominal[off]).all() and (nominal[off] > 0).all()
    assert np.isfinite(safe[off]).all() and (safe[off] > 0).all()
    assert (safe[off] + DISTANCE_TOLERANCE >= nominal[off]).all()
    np.testing.assert_array_equal(detour[off], safe[off] / nominal[off])
    assert (detour[off] >= 1 - DISTANCE_TOLERANCE).all()
    np.testing.assert_array_equal(diagnostics.nominal_time, nominal / 1.5)
    np.testing.assert_array_equal(diagnostics.safe_time, safe / 1.5)
    known = {edge.identifier: edge for edge in facility.robot.edges}
    for pair in diagnostics.routes.values():
        for route in pair:
            current = route.source
            for edge in route.edges:
                assert edge.source == current and known[edge.identifier] == edge
                current = edge.destination
            assert current == route.destination
            assert fsum(edge.length for edge in route.edges) == pytest.approx(
                route.distance, rel=0, abs=DISTANCE_TOLERANCE
            )


def test_p1_4a_t19_determinism(facility: Facility, diagnostics: ODDiagnostics) -> None:
    rebuilt = build_facility()
    assert rebuilt == facility
    same = diagnose_od(rebuilt)
    assert same.routes == diagnostics.routes
    for name in ("nominal_distance", "safe_distance", "detour_ratio", "nominal_time", "safe_time"):
        np.testing.assert_array_equal(getattr(same, name), getattr(diagnostics, name))
    assert representative_pair(same) == representative_pair(diagnostics)


def test_p1_4a_t20_headless_authoritative_figures(
    facility: Facility, diagnostics: ODDiagnostics, tmp_path: Path
) -> None:
    figures = facility_figures(facility, diagnostics)
    assert all(fig.axes[0].get_aspect() == 1 for fig in figures.values())
    overview = figures["overview"].axes[0]
    patches = {patch.get_gid() for patch in overview.patches}
    assert {f"destination-{item.identifier}" for item in facility.destinations} <= patches
    assert {f"buffer-{item.identifier}" for item in facility.buffers} <= patches
    dock_artists = {artist.get_gid(): artist for artist in overview.lines}
    for dock in facility.docks:
        artist = dock_artists[dock.vertex]
        assert (
            np.asarray(artist.get_xdata())[0],
            np.asarray(artist.get_ydata())[0],
        ) == facility.robot.vertices[dock.vertex].position
    embedded = figures["embedded_graph"].axes[0]
    graph_artists = {artist.get_gid(): artist for artist in embedded.collections}
    for kind, graph in (("robot", facility.robot), ("pedestrian", facility.pedestrian)):
        artist = graph_artists[f"{kind}-edges"]
        assert isinstance(artist, LineCollection)
        np.testing.assert_array_equal(
            artist.get_segments(), [list(graph.motion(e).coords) for e in graph.edges]
        )
    selected = representative_pair(diagnostics)
    route_ax = figures["route_comparison"].axes[0]
    for identifier, route in zip(("nominal", "safe"), diagnostics.routes[selected], strict=True):
        artist = next(
            artist for artist in route_ax.collections if artist.get_gid() == f"route-{identifier}"
        )
        assert isinstance(artist, LineCollection)
        np.testing.assert_array_equal(
            artist.get_segments(), [list(facility.robot.motion(e).coords) for e in route.edges]
        )
        legend = route_ax.get_legend()
        assert legend is not None and any(
            f"{route.distance:.2f} m" in label.get_text() for label in legend.get_texts()
        )
    outputs = render_facility(facility, diagnostics, tmp_path)
    assert len(outputs) == 8
    for path in outputs:
        assert path.stat().st_size > 1_000
        if path.suffix == ".png":
            assert min(imread(path).shape[:2]) > 100
        else:
            assert ElementTree.parse(path).getroot().tag.endswith("svg")
    assert facility == build_facility()


@pytest.fixture(scope="module")
def p14a_baseline() -> dict:
    return json.loads((Path(__file__).parent / "fixtures" / "p1.4a_baseline.json").read_text())


def test_p1_4b_t01_abstract_buffer_inventory(facility: Facility) -> None:
    assert [buffer.identifier for buffer in facility.buffers] == [f"B{i}" for i in range(1, 9)]
    assert all(buffer.capacity == 4 for buffer in facility.buffers)
    assert sum(buffer.capacity for buffer in facility.buffers) == 32
    entrances, exits = (
        {vertex.identifier for vertex in facility.robot.vertices.values() if vertex.role == role}
        for role in ("buffer_entrance", "buffer_exit")
    )
    assert len(entrances) == len(exits) == 8 and entrances.isdisjoint(exits)
    assert entrances == {buffer.entrance for buffer in facility.buffers}
    assert exits == {buffer.exit for buffer in facility.buffers}
    for buffer in facility.buffers:
        assert {field.name for field in fields(buffer)} == {
            "identifier",
            "region",
            "entrance",
            "exit",
            "capacity",
        }
        with pytest.raises(FrozenInstanceError):
            buffer.capacity = 5  # pyright: ignore[reportAttributeAccessIssue]
    assert not any(
        "bay" in name or vertex.role == "parking"
        for name, vertex in facility.robot.vertices.items()
    )
    assert not any("parking" in edge.infrastructure for edge in facility.robot.edges)


def test_p1_4b_t02_footprint_noninterference(facility: Facility) -> None:
    buffer = box(0, 0, 4, 4)
    corridors = [box(5, 0, 8, 4), box(3, 0, 6, 4), box(4, 0, 7, 4)]
    assert [buffer.intersection(corridor).area for corridor in corridors] == [0, 4, 0]
    assert [footprints_separated(buffer, corridor) for corridor in corridors] == [True, False, True]
    for resource in facility.buffers:
        prohibited = [
            facility.through_space,
            facility.bypass_space,
            facility.pedestrian_space,
            facility.passage.region,
            *facility.docking_regions,
            *(crossing.region for crossing in facility.crossings),
            *(station.footprint for station in facility.destinations),
            *(
                other.region
                for other in facility.buffers
                if other.identifier != resource.identifier
            ),
        ]
        assert all(resource.region.intersection(region).area == 0 for region in prohibited)
        assert facility.workspace.covers(resource.region)
        assert (
            resource.region.area
            >= resource.capacity * pi * facility.physical.static_clearance**2
            > 0
        )
        assert (
            resource.region.intersection(facility.buffer_access_regions[resource.identifier]).area
            > 0
        )


def test_p1_4b_t03_portal_clearance_and_noncontact(facility: Facility) -> None:
    synthetic = LineString([(0, 0), (10, 0)])
    threshold = facility.physical.robot_separation
    points = [Point(5, y) for y in (0.8, 1.0, 1.2)]
    assert [point.distance(synthetic) for point in points] == [0.8, 1.0, 1.2]
    assert [strictly_separated(point, synthetic, threshold) for point in points] == [
        False,
        False,
        True,
    ]
    through = [
        facility.robot.motion(edge)
        for edge in facility.robot.edges
        if edge.infrastructure not in {"dock_access", "buffer_entry_access", "buffer_exit_access"}
    ]
    for buffer in facility.buffers:
        entrance, exit = (
            Point(facility.robot.vertices[name].position) for name in (buffer.entrance, buffer.exit)
        )
        assert entrance.distance(exit) > threshold + DISTANCE_TOLERANCE
        for point in (entrance, exit):
            assert (
                centre_clearance(point, facility.robot_space, (facility.obstacles,))
                >= facility.physical.static_clearance
            )
            assert all(
                point.distance(motion) > threshold + DISTANCE_TOLERANCE for motion in through
            )
            assert not facility.exposure_zone.covers(point)
            assert not facility.passage.region.covers(point)


def test_p1_4b_t04_buffer_reachability(facility: Facility) -> None:
    distances = shortest_distances(facility.robot)
    by_terminal = [destination.docks for destination in facility.destinations if destination.docks]
    ingress = [
        min(distances.distance(dock, buffer.entrance) for dock in docks)
        for docks in by_terminal
        for buffer in facility.buffers
    ]
    egress = [
        min(distances.distance(buffer.exit, dock) for dock in docks)
        for docks in by_terminal
        for buffer in facility.buffers
    ]
    assert len(ingress) == len(egress) == 48
    assert all(isfinite(distance) and distance > 0 for distance in (*ingress, *egress))
    connectors = [
        edge for edge in facility.robot.edges if edge.infrastructure.startswith("buffer_")
    ]
    assert len(connectors) == 16
    for edge in connectors:
        assert (
            centre_clearance(
                facility.robot.motion(edge), facility.robot_space, (facility.obstacles,)
            )
            >= facility.physical.static_clearance
        )


def test_p1_4b_t05_no_internal_traversal(facility: Facility) -> None:
    graph = DirectedDistances(
        ("U", "V", "enter", "exit"),
        (
            _weighted("U", "V", 10),
            _weighted("U", "enter", 2),
            _weighted("exit", "V", 2),
        ),
    )
    assert graph.distance("U", "V") == 10
    assert graph.route("enter", "exit") is None
    for buffer in facility.buffers:
        internal = [
            edge
            for edge in facility.robot.edges
            if facility.robot.motion(edge).intersection(buffer.region).length > DISTANCE_TOLERANCE
        ]
        assert len(internal) == 2
        assert {edge.infrastructure for edge in internal} == {
            "buffer_entry_access",
            "buffer_exit_access",
        }
        assert sum(edge.destination == buffer.entrance for edge in internal) == 1
        assert sum(edge.source == buffer.exit for edge in internal) == 1
        assert all(
            edge.source != buffer.entrance and edge.destination != buffer.exit
            for edge in facility.robot.edges
        )


def test_p1_4b_t06_occupied_neighbor_docks(facility: Facility) -> None:
    results = verify_dock_access(facility)
    assert len(results) == 12
    for item in results:
        occupied = Point(facility.robot.vertices[item.occupied].position)
        excluded = {
            edge.identifier
            for edge in facility.robot.edges
            if facility.robot.motion(edge).distance(occupied) <= 1.0
        }
        assert item.excluded_edges == len(excluded)
        assert len(item.ingress) == len(item.egress) == 10
        assert item.occupied not in (*item.ingress, *item.egress)
        assert item.minimum_route_clearance is not None and item.minimum_route_clearance > 1.0
        graph = shortest_distances(facility.robot, excluded)
        for other in item.ingress:
            route = graph.route(other, item.dock)
            assert route is not None and all(
                facility.robot.motion(edge).distance(occupied) > 1.0 for edge in route.edges
            )
        for other in item.egress:
            route = graph.route(item.dock, other)
            assert route is not None and all(
                facility.robot.motion(edge).distance(occupied) > 1.0 for edge in route.edges
            )


def test_p1_4b_t07_exposure_subdivision(facility: Facility) -> None:
    route = LineString([(0, 0), (20, 0)])
    envelope = box(8, -1, 12, 1)
    entry, exit = crossing_checkpoints(route, envelope)
    assert entry == (7.9, 0) and exit == (12.1, 0)
    pieces = [LineString(pair) for pair in [((0, 0), entry), (entry, exit), (exit, (20, 0))]]
    assert [piece.length for piece in pieces] == pytest.approx([7.9, 4.2, 7.9], rel=0, abs=1e-13)
    assert fsum(piece.length for piece in pieces) == 20
    assert [piece.intersects(envelope) for piece in pieces] == [False, True, False]
    assert not envelope.covers(Point(entry)) and not envelope.covers(Point(exit))
    assert pieces[1].length / 1.5 == pytest.approx(2.8, rel=0, abs=1e-13)

    edges = {edge.identifier: edge for edge in facility.robot.edges}
    for crossing in facility.crossings:
        for traversal in crossing.traversals:
            if traversal.original_edge in facility.passage.edges:
                continue
            chain = [edges[name] for name in traversal.edges]
            assert len(chain) == 3
            assert [edge.identifier in facility.exposed_edges for edge in chain] == [
                False,
                True,
                False,
            ]
            endpoints = [
                facility.robot.vertices[name].position
                for name in (traversal.approach, traversal.departure)
            ]
            assert fsum(edge.length for edge in chain) == pytest.approx(
                dist(*endpoints), abs=DISTANCE_TOLERANCE, rel=0
            )
            middle = facility.robot.motion(chain[1])
            assert middle.length == pytest.approx(
                middle.intersection(crossing.region).length + 0.20, rel=0, abs=DISTANCE_TOLERANCE
            )


def test_p1_4b_t08_crossing_waiting(facility: Facility) -> None:
    for crossing in facility.crossings:
        assert crossing.pedestrian_precedence and len(crossing.traversals) == 2
        for traversal in crossing.traversals:
            for name in (traversal.approach, traversal.entry, traversal.exit, traversal.departure):
                vertex = facility.robot.vertices[name]
                assert not vertex.waiting
                assert (
                    centre_clearance(
                        Point(vertex.position), facility.robot_space, (facility.obstacles,)
                    )
                    >= facility.physical.static_clearance
                )
            if traversal.original_edge not in facility.passage.edges:
                for name, role in (
                    (traversal.entry, "crossing_entry"),
                    (traversal.exit, "crossing_exit"),
                ):
                    vertex = facility.robot.vertices[name]
                    assert vertex.role == role
                    assert Point(vertex.position).distance(facility.exposure_zone) == pytest.approx(
                        0.10, abs=DISTANCE_TOLERANCE, rel=0
                    )
    assert all(
        not vertex.waiting
        for vertex in facility.robot.vertices.values()
        if facility.exposure_zone.covers(Point(vertex.position))
    )


def test_p1_4b_t09_narrow_passage_preserved(facility: Facility, p14a_baseline: dict) -> None:
    passage = facility.passage
    before = p14a_baseline["passage"]
    assert passage.identifier == before["identifier"] == "narrow"
    assert passage.width == before["width"] == 1.10 and passage.capacity == before["capacity"] == 1
    assert passage.region.equals(shape(before["region"]))
    assert list(passage.edges) == before["edges"]
    assert list(passage.entrances) == before["entrances"]
    assert {
        edge.identifier
        for edge in facility.robot.edges
        if edge.infrastructure == passage.identifier
    } == set(passage.edges)
    assert all(
        not vertex.waiting
        for vertex in facility.robot.vertices.values()
        if passage.region.covers(Point(vertex.position))
    )


def test_p1_4b_t10_accepted_topology(facility: Facility, p14a_baseline: dict) -> None:
    before = p14a_baseline
    assert asdict(facility.physical) == before["physical"]
    assert facility.workspace.equals(shape(before["workspace"]))
    assert facility.bypass_space.equals(shape(before["bypass_space"]))
    for current, original in zip(facility.destinations, before["destinations"], strict=True):
        assert (current.identifier, current.name) == (original["identifier"], original["name"])
        assert current.footprint.equals(shape(original["footprint"]))
        assert list(current.reference) == original["reference"]
        assert current.pedestrian_vertex == original["pedestrian_vertex"]
        assert list(current.docks) == original["docks"]
    assert (
        json.loads(
            json.dumps(
                {
                    "vertices": [
                        asdict(vertex) for vertex in facility.pedestrian.vertices.values()
                    ],
                    "edges": [asdict(edge) for edge in facility.pedestrian.edges],
                }
            )
        )
        == before["pedestrian"]
    )
    for identifier, point in before["robot_vertices"].items():
        assert list(facility.robot.vertices[identifier].position) == point
    edges = {edge.identifier: edge for edge in facility.robot.edges}
    split = {
        part.original_edge: part.edges
        for crossing in facility.crossings
        for part in crossing.traversals
    }
    seen = set()
    for identifier, (start, end, length, kind) in before["robot_edges"].items():
        chain = [edges[name] for name in split.get(identifier, (identifier,))]
        assert chain[0].source == start and chain[-1].destination == end
        assert all(a.destination == b.source for a, b in zip(chain[:-1], chain[1:], strict=True))
        assert all(edge.infrastructure == kind for edge in chain)
        assert fsum(edge.length for edge in chain) == pytest.approx(
            length, rel=0, abs=DISTANCE_TOLERANCE
        )
        original = LineString([before["robot_vertices"][start], before["robot_vertices"][end]])
        assert all(original.covers(facility.robot.motion(edge)) for edge in chain)
        seen.update(edge.identifier for edge in chain)
    assert set(edges) - seen == {
        edge.identifier for edge in edges.values() if edge.infrastructure.startswith("buffer_")
    }


def test_p1_4b_t11_od_regression(
    facility: Facility, diagnostics: ODDiagnostics, p14a_baseline: dict
) -> None:
    assert len(diagnostics.routes) == 30
    assert all(
        np.isfinite([nominal.distance, safe.distance]).all()
        for nominal, safe in diagnostics.routes.values()
    )
    _all_docks_reachable(facility, facility.exposed_edges)
    pedestrian = shortest_distances(facility.pedestrian)
    doors = [destination.pedestrian_vertex for destination in facility.destinations]
    assert sum(isfinite(pedestrian.distance(a, b)) for a, b in permutations(doors, 2)) == 56
    assert np.nanmin(diagnostics.detour_ratio) >= 1 - DISTANCE_TOLERANCE
    assert list(diagnostics.terminals) == p14a_baseline["terminals"]
    for name, old in p14a_baseline["matrices"].items():
        np.testing.assert_allclose(
            getattr(diagnostics, name),
            np.asarray(old, dtype=float),
            atol=DISTANCE_TOLERANCE,
            rtol=0,
            equal_nan=True,
        )


def test_p1_4b_t12_render_abstract_buffers(
    facility: Facility, diagnostics: ODDiagnostics, tmp_path: Path
) -> None:
    figures = facility_figures(facility, diagnostics)
    for name in ("overview", "embedded_graph"):
        ax = figures[name].axes[0]
        assert ax.get_aspect() == 1
        labels = {text.get_gid(): text.get_text() for text in ax.texts}
        patches = {patch.get_gid(): patch for patch in ax.patches}
        markers = {line.get_gid(): line for line in ax.lines}
        assert not any("bay" in identifier for identifier in markers if identifier)
        for buffer in facility.buffers:
            assert labels[f"capacity-{buffer.identifier}"] == f"{buffer.identifier} — capacity 4"
            outline = patches[f"buffer-{buffer.identifier}"].get_path().vertices
            assert Polygon(np.asarray(outline)).equals(buffer.region)
            for portal in (buffer.entrance, buffer.exit):
                artist = markers[portal]
                assert (
                    np.asarray(artist.get_xdata())[0],
                    np.asarray(artist.get_ydata())[0],
                ) == facility.robot.vertices[portal].position
        assert {dock.vertex for dock in facility.docks} <= set(markers)
    embedded = figures["embedded_graph"].axes[0]
    groups = {collection.get_gid(): collection for collection in embedded.collections}
    assert {"crossing_entry", "crossing_exit"} <= set(groups)
    robot = groups["robot-edges"]
    assert isinstance(robot, LineCollection)
    np.testing.assert_array_equal(
        robot.get_segments(),
        [list(facility.robot.motion(edge).coords) for edge in facility.robot.edges],
    )
    outputs = render_facility(facility, diagnostics, tmp_path)
    for path in outputs:
        assert path.stat().st_size > 1000
        if path.suffix == ".png":
            assert min(imread(path).shape[:2]) > 100
        else:
            assert ElementTree.parse(path).getroot().tag.endswith("svg")
    assert facility == build_facility()
