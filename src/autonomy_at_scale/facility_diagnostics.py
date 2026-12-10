"""Static geometry checks and directed free-flow facility diagnostics."""

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from math import fsum, isclose, isfinite, pi

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from autonomy_at_scale.facility import TERMINALS, Edge, EmbeddedGraph, Facility, centre_clearance

# The metric model has a 100 m length scale. This allowance covers arithmetic
# roundoff in distance measurement and summation, not a physical clearance adjustment.
DISTANCE_TOLERANCE = 1e-10


AREA_TOLERANCE = 1e-10  # m², only for roundoff on touching polygon boundaries


def footprints_separated(first: BaseGeometry, second: BaseGeometry) -> bool:
    return first.intersection(second).area <= AREA_TOLERANCE


def strictly_separated(first: BaseGeometry, second: BaseGeometry, threshold: float) -> bool:
    """Conservative noncontact check for a stationary centre."""
    return first.distance(second) > threshold + DISTANCE_TOLERANCE


def validate_buffers(facility: Facility) -> tuple[str, ...]:
    """Identify physical interferences with accepted infrastructure or portal poses."""
    p = facility.physical
    unrelated_regions = {
        "robot through infrastructure": facility.through_space,
        "perimeter bypass": facility.bypass_space,
        "pedestrian walkway": facility.pedestrian_space,
        "narrow passage": facility.passage.region,
        **{f"crossing {item.identifier}": item.region for item in facility.crossings},
        **{f"station {item.identifier}": item.footprint for item in facility.destinations},
        **{f"dock apron {index}": item for index, item in enumerate(facility.docking_regions)},
    }
    through = [
        facility.robot.motion(edge)
        for edge in facility.robot.edges
        if edge.infrastructure not in {"buffer_entry_access", "buffer_exit_access", "dock_access"}
    ]
    issues = []
    for buffer in facility.buffers:
        if not facility.workspace.covers(buffer.region):
            issues.append(f"{buffer.identifier}: footprint outside workspace")
        if buffer.region.area < buffer.capacity * pi * p.static_clearance**2:
            issues.append(f"{buffer.identifier}: insufficient footprint area for cleared disks")
        others = {
            key: item
            for other in facility.buffers
            if other.identifier != buffer.identifier
            for key, item in (
                (other.identifier, other.region),
                (f"{other.identifier} access", facility.buffer_access_regions[other.identifier]),
            )
        }
        for name, region in (unrelated_regions | others).items():
            if not footprints_separated(buffer.region, region):
                issues.append(f"{buffer.identifier}: footprint overlaps {name}")
        points = [
            Point(facility.robot.vertices[name].position) for name in (buffer.entrance, buffer.exit)
        ]
        if not strictly_separated(points[0], points[1], p.robot_separation):
            issues.append(f"{buffer.identifier}: portal pair has insufficient separation")
        for name, point in zip((buffer.entrance, buffer.exit), points, strict=True):
            if not buffer.region.covers(point):
                issues.append(f"{name}: portal outside its buffer footprint")
            if (
                centre_clearance(point, facility.robot_space, (facility.obstacles,))
                + DISTANCE_TOLERANCE
                < p.static_clearance
            ):
                issues.append(f"{name}: portal has insufficient static clearance")
            if facility.exposure_zone.covers(point) or facility.passage.region.covers(point):
                issues.append(f"{name}: portal lies in a conflict region")
            if not all(strictly_separated(point, line, p.robot_separation) for line in through):
                issues.append(f"{name}: portal too close to through motion")
    return tuple(issues)


@dataclass(frozen=True, slots=True)
class GeometryValidation:
    minimum_edge: str
    minimum_clearance: float
    issues: tuple[str, ...]


def validate_geometry(facility: Facility) -> GeometryValidation:
    """Check complete robot motions and pedestrian segregation by stable identifier."""
    p = facility.physical
    issues = []
    clearances = []
    shared = unary_union([crossing.region for crossing in facility.crossings])
    pedestrian_exclusive = facility.pedestrian_space.difference(shared)
    for edge in facility.robot.edges:
        motion = facility.robot.motion(edge)
        clearance = centre_clearance(motion, facility.robot_space, (facility.obstacles,))
        clearances.append((clearance, edge.identifier))
        if (
            not facility.workspace.covers(motion)
            or clearance + DISTANCE_TOLERANCE < p.static_clearance
        ):
            issues.append(f"{edge.identifier}: invalid motion clearance {clearance:.12g} m")
        if motion.intersects(pedestrian_exclusive):
            issues.append(f"{edge.identifier}: motion intersects pedestrian-exclusive space")
    for vertex in facility.robot.vertices.values():
        point = Point(vertex.position)
        clearance = centre_clearance(point, facility.robot_space, (facility.obstacles,))
        if (
            not facility.workspace.covers(point)
            or clearance + DISTANCE_TOLERANCE < p.static_clearance
        ):
            issues.append(f"{vertex.identifier}: invalid vertex clearance {clearance:.12g} m")
    robot_exclusive = facility.robot_space.difference(shared)
    for edge in facility.pedestrian.edges:
        motion = facility.pedestrian.motion(edge)
        if not facility.pedestrian_space.covers(motion):
            issues.append(f"{edge.identifier}: pedestrian motion outside walkway")
        if motion.intersects(robot_exclusive):
            issues.append(f"{edge.identifier}: pedestrian motion intersects robot-exclusive space")
    minimum, identifier = min(clearances)
    return GeometryValidation(identifier, minimum, (*issues, *validate_buffers(facility)))


@dataclass(frozen=True, slots=True)
class Route:
    source: str
    destination: str
    distance: float
    edges: tuple[Edge, ...]

    @property
    def infrastructure(self) -> tuple[str, ...]:
        return tuple(sorted({edge.infrastructure for edge in self.edges}))


class DirectedDistances:
    """SciPy distances and deterministic reconstruction for static diagnostic weights."""

    def __init__(
        self, vertices: Collection[str], edges: Collection[Edge], excluded: Collection[str] = ()
    ) -> None:
        self.indices = {name: index for index, name in enumerate(sorted(vertices))}
        self.outgoing: dict[str, list[Edge]] = {name: [] for name in self.indices}
        weights = []
        rows = []
        columns = []
        pairs = set()
        for edge in sorted(edges, key=lambda edge: edge.identifier):
            if edge.identifier in excluded:
                continue
            if not isfinite(edge.length) or edge.length <= 0:
                raise ValueError(f"{edge.identifier}: expected a finite positive weight")
            pair = (edge.source, edge.destination)
            if pair in pairs:
                raise ValueError(f"{edge.identifier}: duplicate directed endpoint pair")
            pairs.add(pair)
            self.outgoing[edge.source].append(edge)
            rows.append(self.indices[edge.source])
            columns.append(self.indices[edge.destination])
            weights.append(edge.length)
        n = len(self.indices)
        graph = csr_matrix((weights, (rows, columns)), shape=(n, n), dtype=float)
        self.distances = np.asarray(dijkstra(graph, directed=True), dtype=np.float64)

    def distance(self, source: str, destination: str) -> float:
        return float(self.distances[self.indices[source], self.indices[destination]])

    def route(self, source: str, destination: str) -> Route | None:
        distance = self.distance(source, destination)
        if not isfinite(distance):
            return None
        edges = []
        current = source
        while current != destination:
            remaining = self.distance(current, destination)
            for edge in self.outgoing[current]:
                tail = self.distance(edge.destination, destination)
                if tail < remaining and isclose(
                    edge.length + tail, remaining, rel_tol=0, abs_tol=DISTANCE_TOLERANCE
                ):
                    edges.append(edge)
                    current = edge.destination
                    break
            else:
                raise ValueError(
                    f"cannot reconstruct shortest route {source} -> {destination} at {current}"
                )
        if not isclose(
            fsum(edge.length for edge in edges), distance, rel_tol=0, abs_tol=DISTANCE_TOLERANCE
        ):
            raise ValueError(f"shortest route length mismatch for {source} -> {destination}")
        return Route(source, destination, distance, tuple(edges))


def terminal_route(
    distances: DirectedDistances, sources: Collection[str], destinations: Collection[str]
) -> Route | None:
    """Select the directed minimum over dock pairs, breaking exact ties by dock IDs."""
    _, source, destination = min(
        (distances.distance(source, destination), source, destination)
        for source in sources
        for destination in destinations
    )
    return distances.route(source, destination)


@dataclass(frozen=True, slots=True)
class ODDiagnostics:
    terminals: tuple[str, ...]
    nominal_distance: NDArray[np.float64]
    safe_distance: NDArray[np.float64]
    detour_ratio: NDArray[np.float64]
    nominal_time: NDArray[np.float64]
    safe_time: NDArray[np.float64]
    routes: Mapping[tuple[str, str], tuple[Route, Route]]


def shortest_distances(graph: EmbeddedGraph, excluded: Collection[str] = ()) -> DirectedDistances:
    return DirectedDistances(graph.vertices, graph.edges, excluded)


@dataclass(frozen=True, slots=True)
class DockAccess:
    dock: str
    occupied: str
    excluded_edges: int
    ingress: tuple[str, ...]
    egress: tuple[str, ...]
    minimum_route_clearance: float | None


def verify_dock_access(facility: Facility) -> tuple[DockAccess, ...]:
    """Check each dock against all other terminals with its mate occupied."""
    motions = {edge.identifier: facility.robot.motion(edge) for edge in facility.robot.edges}
    result = []
    for dock in facility.docks:
        occupied = next(
            item.vertex
            for item in facility.docks
            if item.terminal == dock.terminal and item.vertex != dock.vertex
        )
        centre = Point(facility.robot.vertices[occupied].position)
        clearances = {identifier: motion.distance(centre) for identifier, motion in motions.items()}
        blocked = {
            identifier
            for identifier, clearance in clearances.items()
            if clearance <= facility.physical.robot_separation
        }
        distances = shortest_distances(facility.robot, blocked)
        ingress, egress, used = [], [], []
        for other in facility.docks:
            if other.terminal == dock.terminal:
                continue
            entering = distances.route(other.vertex, dock.vertex)
            departing = distances.route(dock.vertex, other.vertex)
            if entering:
                ingress.append(other.vertex)
                used.extend(clearances[edge.identifier] for edge in entering.edges)
            if departing:
                egress.append(other.vertex)
                used.extend(clearances[edge.identifier] for edge in departing.edges)
        result.append(
            DockAccess(
                dock.vertex,
                occupied,
                len(blocked),
                tuple(ingress),
                tuple(egress),
                min(used, default=None),
            )
        )
    return tuple(result)


def diagnose_od(facility: Facility) -> ODDiagnostics:
    """Calculate terminal OD matrices and representative nominal and safe paths."""
    nominal = shortest_distances(facility.robot)
    safe = shortest_distances(facility.robot, facility.exposed_edges)
    docks = {destination.identifier: destination.docks for destination in facility.destinations}
    size = len(TERMINALS)
    distances = np.zeros((size, size))
    independent = np.zeros_like(distances)
    ratios = np.full_like(distances, np.nan)
    routes = {}
    for i, source in enumerate(TERMINALS):
        for j, destination in enumerate(TERMINALS):
            if i == j:
                continue
            full_route = terminal_route(nominal, docks[source], docks[destination])
            safe_route = terminal_route(safe, docks[source], docks[destination])
            if full_route is None or safe_route is None:
                raise ValueError(
                    f"missing nominal or pedestrian-independent route {source} -> {destination}"
                )
            distances[i, j] = full_route.distance
            independent[i, j] = safe_route.distance
            ratios[i, j] = safe_route.distance / full_route.distance
            routes[source, destination] = (full_route, safe_route)
    speed = facility.physical.robot_speed
    return ODDiagnostics(
        TERMINALS, distances, independent, ratios, distances / speed, independent / speed, routes
    )
