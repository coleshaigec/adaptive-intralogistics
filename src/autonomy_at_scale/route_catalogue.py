"""Offline directed Floyd–Warshall and compact immutable online route access."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from math import inf, isfinite
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np

from autonomy_at_scale.facility import build_facility
from autonomy_at_scale.facility_provenance import facility_fingerprint

if TYPE_CHECKING:
    from collections.abc import Mapping

    from autonomy_at_scale.facility import EmbeddedGraph, Facility

VARIANTS = ("full", "without_narrow", "without_crossings")
VERSION = 1


@dataclass(frozen=True, slots=True)
class Encounter:
    resource: str
    entry: str
    clearance: str
    start_distance: float
    end_distance: float


@dataclass(frozen=True, slots=True)
class Route:
    identifier: int
    nodes: tuple[str, ...]
    edges: tuple[str, ...]
    distance: float
    cumulative: tuple[float, ...]
    encounters: tuple[Encounter, ...]
    variants: tuple[str, ...]


def floyd_warshall(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    distance = weights.copy()
    next_hop = np.where(np.isfinite(distance), np.arange(len(distance))[None, :], -1)
    for k in range(len(distance)):
        via = distance[:, k, None] + distance[None, k, :]
        better = via < distance
        np.copyto(distance, via, where=better)
        np.copyto(next_hop, next_hop[:, k, None].copy(), where=better)
    return distance, next_hop


class RouteCatalogue:
    """Indices select interned packed routes; graph geometry is shared per process."""

    def __init__(
        self,
        graph: EmbeddedGraph,
        fingerprint: str,
        narrow: frozenset[str],
        crossings: frozenset[str],
        indices: np.ndarray,
        offsets: np.ndarray,
        paths: np.ndarray,
        cumulative: np.ndarray,
        provenance: np.ndarray,
        crossing_names: Mapping[str, str] | None = None,
    ) -> None:
        self.fingerprint = fingerprint
        self.vertices = tuple(sorted(graph.vertices))
        self._vertex = MappingProxyType({name: i for i, name in enumerate(self.vertices)})
        self.edges = tuple(sorted(graph.edges, key=lambda edge: edge.identifier))
        self.edge_by_name = MappingProxyType({edge.identifier: edge for edge in self.edges})
        self.narrow, self.crossings = narrow, crossings
        names = crossing_names or {}
        resources = {}
        for edge in self.edges:
            name = edge.identifier
            labels = []
            if name in narrow:
                labels.append("narrow")
            if name in crossings:
                labels.append(f"pedestrian:{names.get(name, name)}")
            if not labels and edge.infrastructure not in ("primary", "bypass", "ordinary"):
                labels.append(f"sweep:{name}")
            resources[name] = tuple(labels)
        self._resources = MappingProxyType(resources)
        n = len(self.vertices)
        if (
            indices.shape != (len(VARIANTS), n, n)
            or offsets.shape != (len(provenance) + 1,)
            or offsets[0] != 0
            or offsets[-1] != len(paths)
            or cumulative.shape != paths.shape
            or np.any(indices >= len(provenance))
            or np.any(indices < -1)
            or np.any(paths < 0)
            or np.any(paths >= len(self.edges))
            or np.any(offsets[1:] < offsets[:-1])
        ):
            raise ValueError("malformed route catalogue arrays")
        self._indices, self._offsets, self._paths = indices, offsets, paths
        self._cumulative, self._provenance = cumulative, provenance
        for data in (indices, offsets, paths, cumulative, provenance):
            data.flags.writeable = False

    @property
    def statistics(self) -> dict[str, int | tuple[int, ...]]:
        return {
            "nodes": len(self.vertices),
            "edges": len(self.edges),
            "reachable": tuple(int(np.count_nonzero(layer >= 0)) for layer in self._indices),
            "routes": len(self._provenance),
            "array_bytes": sum(
                array.nbytes
                for array in (
                    self._indices,
                    self._offsets,
                    self._paths,
                    self._cumulative,
                    self._provenance,
                )
            ),
        }

    def _index(self, source: str, target: str, variant: str) -> int:
        return int(
            self._indices[VARIANTS.index(variant), self._vertex[source], self._vertex[target]]
        )

    def distance(self, source: str, target: str, variant: str = "full") -> float:
        identifier = self._index(source, target, variant)
        if identifier < 0:
            return inf
        first, last = self._offsets[identifier : identifier + 2]
        return 0.0 if first == last else float(self._cumulative[last - 1])

    def route(self, source: str, target: str, variant: str = "full") -> Route | None:
        identifier = self._index(source, target, variant)
        if identifier < 0:
            return None
        start, stop = self._offsets[identifier : identifier + 2]
        edges = tuple(self.edges[k] for k in self._paths[start:stop])
        along = (0.0, *(float(x) for x in self._cumulative[start:stop]))
        encounters = []
        for i, edge in enumerate(edges):
            for resource in self._resources[edge.identifier]:
                encounters.append(
                    Encounter(resource, edge.source, edge.destination, along[i], along[i + 1])
                )
        mask = int(self._provenance[identifier])
        return Route(
            identifier,
            (source, *(e.destination for e in edges)),
            tuple(e.identifier for e in edges),
            along[-1],
            along,
            tuple(encounters),
            tuple(name for i, name in enumerate(VARIANTS) if mask & (1 << i)),
        )

    def candidates(self, source: str, target: str) -> tuple[Route, ...]:
        found: dict[int, Route] = {}
        for i, variant in enumerate(VARIANTS):
            identifier = int(self._indices[i, self._vertex[source], self._vertex[target]])
            if identifier >= 0 and identifier not in found:
                route = self.route(source, target, variant)
                assert route is not None
                found[identifier] = route
        return tuple(found.values())

    def save(self, path: Path) -> None:
        # Exclusive creation prevents quietly replacing a catalogue in use.
        with path.open("xb") as stream:
            np.savez_compressed(
                stream,
                version=VERSION,
                fingerprint=self.fingerprint,
                variants=VARIANTS,
                indices=self._indices,
                offsets=self._offsets,
                paths=self._paths,
                cumulative=self._cumulative,
                provenance=self._provenance,
            )

    @classmethod
    def load(cls, path: Path, facility: Facility) -> RouteCatalogue:
        fingerprint = facility_fingerprint(facility)
        with np.load(path, allow_pickle=False) as archive:
            if (
                archive["version"].item() != VERSION
                or archive["fingerprint"].item() != fingerprint
                or tuple(archive["variants"]) != VARIANTS
            ):
                raise ValueError("stale or incompatible route catalogue")
            return cls(
                facility.robot,
                fingerprint,
                frozenset(facility.passage.edges),
                facility.exposed_edges,
                *(
                    archive[name]
                    for name in ("indices", "offsets", "paths", "cumulative", "provenance")
                ),
                crossing_names=crossing_names(facility),
            )


def build(
    graph: EmbeddedGraph,
    fingerprint: str,
    *,
    narrow: frozenset[str] = frozenset(),
    crossings: frozenset[str] = frozenset(),
    crossing_labels: Mapping[str, str] | None = None,
) -> RouteCatalogue:
    vertices = sorted(graph.vertices)
    index = {name: i for i, name in enumerate(vertices)}
    edges = sorted(graph.edges, key=lambda edge: edge.identifier)
    n = len(vertices)
    table = np.full((3, n, n), -1, dtype=np.int32)
    edge_index: dict[tuple[int, int], int] = {}
    for k, edge in enumerate(edges):
        pair = index[edge.source], index[edge.destination]
        if (
            pair in edge_index
            or pair[0] == pair[1]
            or not isfinite(edge.length)
            or edge.length <= 0
        ):
            raise ValueError("catalogue requires distinct directed edges of positive finite length")
        edge_index[pair] = k
    hops = []
    for excluded in (frozenset(), narrow, crossings):
        weights = np.full((n, n), inf)
        np.fill_diagonal(weights, 0)
        for pair, k in edge_index.items():
            if edges[k].identifier not in excluded:
                weights[pair] = edges[k].length
        _, next_hop = floyd_warshall(weights)
        hops.append(next_hop.tolist())
    offsets = [0]
    paths: list[int] = []
    cumulative: list[float] = []
    provenance: list[int] = []
    for source in range(n):
        for destination in range(n):
            seen: dict[tuple[int, ...], int] = {}
            for variant, next_hop in enumerate(hops):
                if next_hop[source][destination] < 0:
                    continue
                path = []
                current = source
                while current != destination:
                    following = next_hop[current][destination]
                    path.append(edge_index[current, following])
                    current = following
                    if len(path) >= n:
                        raise ArithmeticError("cyclic Floyd–Warshall reconstruction")
                key = tuple(path)
                if key not in seen:
                    seen[key] = len(provenance)
                    provenance.append(0)
                    paths.extend(path)
                    distance = 0.0
                    for edge in path:
                        distance += edges[edge].length
                        cumulative.append(distance)
                    offsets.append(len(paths))
                identifier = seen[key]
                provenance[identifier] |= 1 << variant
                table[variant, source, destination] = identifier
    return RouteCatalogue(
        graph,
        fingerprint,
        narrow,
        crossings,
        table,
        np.asarray(offsets, dtype=np.int64),
        np.asarray(paths, dtype=np.int32),
        np.asarray(cumulative),
        np.asarray(provenance, dtype=np.uint8),
        crossing_labels,
    )


def crossing_names(facility: Facility) -> dict[str, str]:
    return {
        edge: crossing.identifier
        for crossing in facility.crossings
        for edge in crossing.robot_edges
    }


def build_facility_catalogue(facility: Facility) -> RouteCatalogue:
    return build(
        facility.robot,
        facility_fingerprint(facility),
        narrow=frozenset(facility.passage.edges),
        crossings=facility.exposed_edges,
        crossing_labels=crossing_names(facility),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    catalogue = build_facility_catalogue(build_facility())
    catalogue.save(args.output)
    print(catalogue.statistics)


if __name__ == "__main__":
    main()
