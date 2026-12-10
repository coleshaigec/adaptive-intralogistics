"""Static facility and abstract holding buffers."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import dist
from types import MappingProxyType

from shapely import get_coordinates
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from autonomy_at_scale.trajectory import Position2D


@dataclass(frozen=True, slots=True)
class PhysicalParameters:
    width: float = 60.0
    length: float = 100.0
    robot_radius: float = 0.40
    robot_speed: float = 1.50
    pedestrian_speed: float = 1.30
    pedestrian_max_speed: float = 2.00
    pedestrian_exclusion_radius: float = 0.50
    robot_separation_margin: float = 0.20
    pedestrian_separation_margin: float = 0.20
    static_margin: float = 0.10
    corridor_width: float = 3.00
    lane_separation: float = 1.50
    passage_width: float = 1.10
    walkway_width: float = 2.50

    @property
    def static_clearance(self) -> float:
        return self.robot_radius + self.static_margin

    @property
    def robot_separation(self) -> float:
        return 2 * self.robot_radius + self.robot_separation_margin

    @property
    def pedestrian_separation(self) -> float:
        return (
            self.robot_radius + self.pedestrian_exclusion_radius + self.pedestrian_separation_margin
        )


@dataclass(frozen=True, slots=True)
class Vertex:
    identifier: str
    position: Position2D
    role: str
    waiting: bool = False


@dataclass(frozen=True, slots=True)
class Edge:
    identifier: str
    source: str
    destination: str
    length: float
    duration: float | None
    infrastructure: str


@dataclass(frozen=True, slots=True)
class EmbeddedGraph:
    vertices: Mapping[str, Vertex]
    edges: tuple[Edge, ...]

    def motion(self, edge: Edge) -> LineString:
        return LineString(
            [self.vertices[edge.source].position, self.vertices[edge.destination].position]
        )


@dataclass(frozen=True, slots=True)
class Destination:
    identifier: str
    name: str
    footprint: Polygon
    reference: Position2D
    pedestrian_vertex: str
    docks: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Dock:
    vertex: str
    terminal: str
    capacity: int = 1


@dataclass(frozen=True, slots=True)
class HoldingBuffer:
    identifier: str
    region: Polygon
    entrance: str
    exit: str
    capacity: int = 4


@dataclass(frozen=True, slots=True)
class LanePair:
    infrastructure: str
    corridor: Polygon
    directions: tuple[tuple[str, ...], tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class NarrowPassage:
    identifier: str
    region: Polygon
    width: float
    entrances: tuple[str, str]
    edges: tuple[str, str]
    capacity: int = 1


@dataclass(frozen=True, slots=True)
class CrossingTraversal:
    original_edge: str
    approach: str
    entry: str
    exit: str
    departure: str
    edges: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Crossing:
    identifier: str
    region: BaseGeometry
    robot_edges: tuple[str, ...]
    pedestrian_edges: tuple[str, ...]
    approaches: tuple[str, ...]
    exits: tuple[str, ...]
    traversals: tuple[CrossingTraversal, ...]
    pedestrian_precedence: bool = True


@dataclass(frozen=True, slots=True)
class Facility:
    physical: PhysicalParameters
    workspace: Polygon
    obstacles: BaseGeometry
    robot_space: BaseGeometry
    through_space: BaseGeometry
    docking_regions: tuple[Polygon, ...]
    buffer_access_regions: Mapping[str, BaseGeometry]
    pedestrian_space: BaseGeometry
    bypass_space: BaseGeometry
    exposure_zone: BaseGeometry
    destinations: tuple[Destination, ...]
    robot: EmbeddedGraph
    pedestrian: EmbeddedGraph
    paired_lanes: tuple[LanePair, ...]
    passage: NarrowPassage
    docks: tuple[Dock, ...]
    buffers: tuple[HoldingBuffer, ...]
    crossings: tuple[Crossing, ...]
    exposed_edges: frozenset[str]


TERMINALS = ("receiving", "A", "B", "C", "D", "dispatch")
WEST_TERMINALS = frozenset(("receiving", "A", "C", "dispatch"))


def _edge(
    vertices: Mapping[str, Vertex], source: str, target: str, kind: str, speed: float | None = None
) -> Edge:
    length = dist(vertices[source].position, vertices[target].position)
    if length == 0:
        raise ValueError(f"zero-length edge {source} -> {target}")
    return Edge(
        f"{source}>{target}", source, target, length, length / speed if speed else None, kind
    )


def _strip(a: Position2D, b: Position2D, width: float) -> Polygon:
    half = width / 2
    if a[1] == b[1] and a[0] != b[0]:
        return box(min(a[0], b[0]), a[1] - half, max(a[0], b[0]), a[1] + half)
    if a[0] == b[0] and a[1] != b[1]:
        return box(a[0] - half, min(a[1], b[1]), a[0] + half, max(a[1], b[1]))
    raise ValueError(f"expected a nondegenerate axis-aligned corridor from {a} to {b}")


def _junction_id(position: Position2D) -> str:
    return f"{position[0]:g},{position[1]:g}"


@dataclass(frozen=True, slots=True)
class _Station:
    identifier: str
    name: str
    bounds: tuple[float, float, float, float]
    pedestrian_door: Position2D
    apron: Position2D | None = None


# The coordinates in this block and the link lists below are the provisional transcription.
_STATIONS = (
    _Station("receiving", "Receiving", (7, 83, 16, 93), (16, 88), (11, 80)),
    _Station("A", "Fabrication", (7, 64.5, 16, 71), (16, 68), (11, 74)),
    _Station("B", "Processing", (46, 64.5, 53, 71), (46, 68), (50, 74)),
    _Station("C", "Assembly", (7, 36, 16, 43), (16, 40), (11, 46)),
    _Station("D", "Finishing", (46, 36, 53, 43), (46, 40), (50, 46)),
    _Station("dispatch", "Dispatch", (7, 11, 16, 17), (16, 13), (11, 8)),
    _Station("break_room", "Break room", (46, 84, 53, 93), (46, 88)),
    _Station("staff_entrance", "Staff entrance", (45, 21, 53, 25), (47, 21)),
)


def _pedestrians(parameters: PhysicalParameters) -> tuple[EmbeddedGraph, list[Polygon]]:
    doors = {station.pedestrian_door: station.identifier for station in _STATIONS}
    paths = (
        ((16, 88), (30, 88), (46, 88)),
        ((16, 68), (30, 68), (46, 68)),
        ((16, 40), (30, 40), (46, 40)),
        ((16, 13), (30, 13), (47, 13), (47, 21)),
        ((30, 13), (30, 40), (30, 68), (30, 88)),
    )
    vertices: dict[str, Vertex] = {}
    edges = []
    space = []
    for path in paths:
        for point in path:
            identifier = f"p/{doors.get(point, _junction_id(point))}"
            vertices[identifier] = Vertex(
                identifier, point, "door" if point in doors else "walkway"
            )
            if point not in doors:
                x, y = point
                half = parameters.walkway_width / 2
                space.append(box(x - half, y - half, x + half, y + half))
        for a, b in zip(path[:-1], path[1:], strict=True):
            source, target = (f"p/{doors.get(point, _junction_id(point))}" for point in (a, b))
            edges.extend(
                (
                    _edge(vertices, source, target, "walkway"),
                    _edge(vertices, target, source, "walkway"),
                )
            )
            space.append(_strip(a, b, parameters.walkway_width))
    return EmbeddedGraph(MappingProxyType(vertices), tuple(edges)), space


def _roads() -> list[tuple[Position2D, Position2D, str]]:
    roads: list[tuple[Position2D, Position2D, str]] = []

    def add(path: tuple[Position2D, ...], kind: str) -> None:
        roads.extend((a, b, kind) for a, b in zip(path[:-1], path[1:], strict=True))

    add(tuple((3, y) for y in (3, 8, 46, 74, 80, 97)), "bypass")
    add(tuple((57, y) for y in (3, 46, 74, 97)), "bypass")
    for y in (3, 97):
        add(((3, y), (21, y), (57, y)), "bypass")

    add(tuple((21, y) for y in (3, 8, 21, 27, 46, 54, 60, 74, 80, 97)), "primary")
    add(tuple((40, y) for y in (27, 46, 54, 74, 80)), "primary")
    for y in (27, 80):
        add(((21, y), (25.5, y), (34.5, y), (40, y)), "primary")

    for station in _STATIONS:
        if station.apron is None:
            continue
        x, y = station.apron
        west = station.identifier in WEST_TERMINALS
        add(((3 if west else 57, y), (x, y)), "bypass_access")
        branch = (
            ((x, y), (16.5, y), (21, y))
            if station.identifier == "A"
            else ((x, y), (21 if west else 40, y))
        )
        add(branch, "primary_access")
    return roads


# Each footprint meets its existing corridor along a boundary. Portals sit
# 0.9 m into the footprint with separate positions along the lane direction.
_BUFFER_LAYOUT: tuple[
    tuple[str, Position2D, tuple[float, float, float, float], Position2D, Position2D], ...
] = (
    ("B1", (16.5, 74), (14.5, 75.5, 18.5, 78.5), (17.3, 76.4), (15.7, 76.4)),
    ("B2", (25.5, 80), (23.5, 81.5, 27.5, 84.5), (26.3, 82.4), (24.7, 82.4)),
    ("B3", (34.5, 80), (32.5, 81.5, 36.5, 84.5), (35.3, 82.4), (33.7, 82.4)),
    ("B4", (21, 60), (15.5, 58, 19.5, 62), (18.6, 60.8), (18.6, 59.2)),
    ("B5", (40, 54), (41.5, 52, 45.5, 56), (42.4, 53.2), (42.4, 54.8)),
    ("B6", (21, 21), (15.5, 19, 19.5, 23), (18.6, 21.8), (18.6, 20.2)),
    ("B7", (25.5, 27), (23.5, 28.5, 27.5, 31.5), (26.3, 29.4), (24.7, 29.4)),
    ("B8", (34.5, 27), (32.5, 28.5, 36.5, 31.5), (35.3, 29.4), (33.7, 29.4)),
)


def build_facility() -> Facility:
    """Construct the facility and both independent transportation graphs."""
    p = PhysicalParameters()
    half = p.corridor_width / 2
    offset = p.lane_separation / 2
    vertices: dict[str, Vertex] = {}
    edges: list[Edge] = []
    space: list[BaseGeometry] = []
    bypass: list[Polygon] = []
    paired: list[LanePair] = []
    approaches: dict[Position2D, list[tuple[str, str]]] = {}
    departures: dict[Position2D, list[tuple[str, str]]] = {}

    def connect(source: str, target: str, kind: str) -> Edge:
        edge = _edge(vertices, source, target, kind, p.robot_speed)
        edges.append(edge)
        return edge

    for a, b, kind in _roads():
        strip = _strip(a, b, p.corridor_width)
        space.append(strip)
        if kind == "bypass":
            bypass.append(strip)
        lane_ids = []
        for source, target in ((a, b), (b, a)):
            length = dist(source, target)
            dx, dy = (target[0] - source[0]) / length, (target[1] - source[1]) / length
            names = (
                f"r/{_junction_id(source)}/out/{_junction_id(target)}",
                f"r/{_junction_id(target)}/in/{_junction_id(source)}",
            )
            start = (source[0] + half * dx + offset * dy, source[1] + half * dy - offset * dx)
            end = (target[0] - half * dx + offset * dy, target[1] - half * dy - offset * dx)
            if length <= 2 * half:
                raise ValueError(f"lane section too short for junctions: {a}, {b}")
            for name, point in zip(names, (start, end), strict=True):
                vertices[name] = Vertex(name, point, "lane_port")
            departures.setdefault(source, []).append((names[0], kind))
            approaches.setdefault(target, []).append((names[1], kind))
            lane_ids.append(connect(*names, kind).identifier)
        paired.append(LanePair(kind, strip, ((lane_ids[0],), (lane_ids[1],))))

    # Finish turning on the junction shoulder before entering the physical throat.
    passage_points = ((21 + offset, 54.0), (40 - offset, 54.0))
    passage_ids = ("r/narrow/west", "r/narrow/east")
    passage_region = _strip(*passage_points, p.passage_width)
    space.append(passage_region)
    for joint, name, position in zip(
        ((21, 54), (40, 54)), passage_ids, passage_points, strict=True
    ):
        vertices[name] = Vertex(name, position, "passage_port")
        approaches[joint].append((name, "narrow"))
        departures[joint].append((name, "narrow"))
    narrow_edges = (
        connect(*passage_ids, "narrow").identifier,
        connect(passage_ids[1], passage_ids[0], "narrow").identifier,
    )
    passage = NarrowPassage("narrow", passage_region, p.passage_width, passage_ids, narrow_edges)

    for joint, incoming in approaches.items():
        x, y = joint
        pad = box(x - half, y - half, x + half, y + half)
        space.append(pad)
        if any(kind == "bypass" for _, kind in incoming):
            bypass.append(pad)
        for source, source_kind in incoming:
            for target, target_kind in departures[joint]:
                if source == target:
                    continue
                kind = "bypass_turn" if source_kind == target_kind == "bypass" else "junction"
                connect(source, target, kind)

    def local_access(joint: Position2D, name: str, position: Position2D, role: str) -> None:
        vertices[name] = Vertex(name, position, role, waiting=True)
        for port, _ in approaches[joint]:
            connect(port, name, f"{role}_access")
        for port, _ in departures[joint]:
            connect(name, port, f"{role}_access")

    through_space = unary_union(space)
    docking_regions = []
    docks = []
    destinations = []
    for station in _STATIONS:
        footprint = box(*station.bounds)
        station_docks = []
        if station.apron is not None:
            x, y = station.apron
            side = 1 if footprint.centroid.y > y else -1
            wall = y + side * 3.0
            apron = box(x - 2.0, min(y - half, wall), x + 2.0, max(y + half, wall))
            space.append(apron)
            docking_regions.append(apron)
            for index, dock_x in enumerate((x - 1.25, x + 1.25), 1):
                name = f"r/{station.identifier}/dock{index}"
                local_access(
                    station.apron, name, (dock_x, wall - side * p.static_clearance), "dock"
                )
                docks.append(Dock(name, station.identifier))
                station_docks.append(name)
        centre = footprint.centroid
        destinations.append(
            Destination(
                station.identifier,
                station.name,
                footprint,
                (centre.x, centre.y),
                f"p/{station.identifier}",
                tuple(station_docks),
            )
        )

    buffers = []
    access_regions = {}
    for identifier, joint, bounds, entry, exit in _BUFFER_LAYOUT:
        region = box(*bounds)
        entrance_id, exit_id = f"r/{identifier}/entrance", f"r/{identifier}/exit"
        vertices[entrance_id] = Vertex(entrance_id, entry, "buffer_entrance", waiting=True)
        vertices[exit_id] = Vertex(exit_id, exit, "buffer_exit", waiting=True)
        incoming = min(
            (port for port, kind in approaches[joint] if kind != "narrow"),
            key=lambda port: (dist(vertices[port].position, entry), port),
        )
        outgoing = min(
            (port for port, kind in departures[joint] if kind != "narrow"),
            key=lambda port: (dist(vertices[port].position, exit), port),
        )
        access_edges = (
            connect(incoming, entrance_id, "buffer_entry_access"),
            connect(exit_id, outgoing, "buffer_exit_access"),
        )
        # Sweep an axis-aligned square around each dedicated connector. This
        # encloses the required clearance disk without approximating its arcs.
        clearance = p.static_clearance + 0.05
        access_regions[identifier] = unary_union(
            [
                unary_union(
                    [
                        box(x - clearance, y - clearance, x + clearance, y + clearance)
                        for x, y in (
                            vertices[edge.source].position,
                            vertices[edge.destination].position,
                        )
                    ]
                ).convex_hull
                for edge in access_edges
            ]
        )
        space.extend((region, access_regions[identifier]))
        buffers.append(HoldingBuffer(identifier, region, entrance_id, exit_id))

    pedestrian, walk_regions = _pedestrians(p)
    robot_space = unary_union(space)
    pedestrian_space = unary_union(walk_regions)
    workspace = box(0, 0, p.width, p.length)
    obstacles = unary_union(
        [
            workspace.difference(robot_space.union(pedestrian_space)),
            *(destination.footprint for destination in destinations),
        ]
    )
    # Each walkway component is an axis-aligned rectangle. Its expanded AABB
    # contains its complete Euclidean R_RP neighbourhood without arc approximation.
    separation = p.pedestrian_separation
    influence = unary_union(
        [
            box(x0 - separation, y0 - separation, x1 + separation, y1 + separation)
            for x0, y0, x1, y1 in (region.bounds for region in walk_regions)
        ]
    )
    exposure = robot_space.intersection(influence)
    robot, crossings = _crossings(vertices, edges, pedestrian, exposure, p.robot_speed)
    split = {item.original_edge: item.edges for cross in crossings for item in cross.traversals}
    paired = [
        LanePair(
            pair.infrastructure,
            pair.corridor,
            (
                split.get(pair.directions[0][0], pair.directions[0]),
                split.get(pair.directions[1][0], pair.directions[1]),
            ),
        )
        for pair in paired
    ]
    exposed = frozenset(
        edge.identifier for edge in robot.edges if robot.motion(edge).intersects(influence)
    )
    return Facility(
        p,
        workspace,
        obstacles,
        robot_space,
        through_space,
        tuple(docking_regions),
        MappingProxyType(access_regions),
        pedestrian_space,
        unary_union(bypass),
        influence,
        tuple(destinations),
        robot,
        pedestrian,
        tuple(paired),
        passage,
        tuple(docks),
        tuple(buffers),
        crossings,
        exposed,
    )


_CROSSING_LOCATIONS: tuple[tuple[str, Position2D], ...] = (
    ("receiving_walk", (21, 88)),
    ("upper_spine", (30, 80)),
    ("fabrication_walk", (21, 68)),
    ("processing_walk", (40, 68)),
    ("narrow_spine", (30, 54)),
    ("assembly_walk", (21, 40)),
    ("finishing_walk", (40, 40)),
    ("lower_spine", (30, 27)),
    ("dispatch_walk", (21, 13)),
)


# The lead-in keeps split points away from the closed contact envelope.
CROSSING_OFFSET = 0.10


def crossing_checkpoints(motion: LineString, region: BaseGeometry) -> tuple[Position2D, Position2D]:
    """Locate unexposed checkpoints on a straight segment around a crossing."""
    distances = [
        motion.project(Point(point)) for point in get_coordinates(motion.intersection(region))
    ]
    begin, end = min(distances) - CROSSING_OFFSET, max(distances) + CROSSING_OFFSET
    if not 0 < begin < end < motion.length:
        raise ValueError("crossing does not leave room for both exterior checkpoints")
    entry, exit = motion.interpolate(begin), motion.interpolate(end)
    return (entry.x, entry.y), (exit.x, exit.y)


def _crossings(
    vertices: dict[str, Vertex],
    edges: list[Edge],
    pedestrian: EmbeddedGraph,
    exposure: BaseGeometry,
    speed: float,
) -> tuple[EmbeddedGraph, tuple[Crossing, ...]]:
    remaining: list[BaseGeometry] = (
        list(exposure.geoms) if isinstance(exposure, MultiPolygon) else [exposure]
    )
    original = EmbeddedGraph(MappingProxyType(vertices), tuple(edges))
    replacements: dict[str, tuple[Edge, ...]] = {}
    result = []
    for name, point in _CROSSING_LOCATIONS:
        region = next((part for part in remaining if part.covers(Point(point))), None)
        if region is None:
            raise ValueError(f"no crossing region at {name}")
        remaining.remove(region)
        traversals = []
        exposed = []
        for edge in original.edges:
            motion = original.motion(edge)
            if not motion.intersects(region):
                continue
            entry, exit = edge.source, edge.destination
            chain = (edge,)
            if edge.infrastructure != "narrow":
                entry, exit = (f"{edge.source}/{name}/{role}" for role in ("entry", "exit"))
                positions = crossing_checkpoints(motion, region)
                vertices[entry] = Vertex(entry, positions[0], "crossing_entry")
                vertices[exit] = Vertex(exit, positions[1], "crossing_exit")
                chain = (
                    _edge(vertices, edge.source, entry, edge.infrastructure, speed),
                    _edge(vertices, entry, exit, edge.infrastructure, speed),
                    _edge(vertices, exit, edge.destination, edge.infrastructure, speed),
                )
                replacements[edge.identifier] = chain
            exposed.append(chain[len(chain) // 2].identifier)
            traversals.append(
                CrossingTraversal(
                    edge.identifier,
                    edge.source,
                    entry,
                    exit,
                    edge.destination,
                    tuple(part.identifier for part in chain),
                )
            )
        result.append(
            Crossing(
                name,
                region,
                tuple(exposed),
                tuple(
                    edge.identifier
                    for edge in pedestrian.edges
                    if pedestrian.motion(edge).intersects(region)
                ),
                tuple(sorted({item.approach for item in traversals})),
                tuple(sorted({item.exit for item in traversals})),
                tuple(traversals),
            )
        )
    if remaining:
        raise ValueError(
            f"unclassified pedestrian exposure regions at {[part.bounds for part in remaining]}"
        )
    final = tuple(part for edge in edges for part in replacements.get(edge.identifier, (edge,)))
    return EmbeddedGraph(MappingProxyType(vertices), final), tuple(result)


def centre_clearance(
    motion: BaseGeometry, permitted: BaseGeometry, obstacles: Iterable[BaseGeometry] = ()
) -> float:
    """Measure whole-motion clearance from the permitted boundary and obstacles."""
    if not permitted.covers(motion):
        return 0.0
    return min(
        motion.distance(permitted.boundary),
        min((motion.distance(obstacle) for obstacle in obstacles), default=float("inf")),
    )


def pedestrian_conflict(
    robot: BaseGeometry, permitted_centres: BaseGeometry, separation: float
) -> bool:
    """Classify Euclidean exposure to a supplied set of allowed pedestrian centres."""
    return robot.distance(permitted_centres) <= separation
