"""Incumbent-scoped geometric conflict preparation for single-route substitutions."""

from __future__ import annotations

from collections.abc import Mapping
from itertools import combinations
from types import MappingProxyType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from autonomy_at_scale.planning import JointPlan, Motion, ResourceRules
    from autonomy_at_scale.route_catalogue import RouteCatalogue

type EdgePair = tuple[str, str]


class ConflictIndex:
    def __init__(self, rules: ResourceRules) -> None:
        edges: dict[str, set[str]] = {}
        for a, b in rules.incompatible:
            edges.setdefault(a, set()).add(b)
            edges.setdefault(b, set()).add(a)
        self.adjacency: Mapping[str, frozenset[str]] = MappingProxyType(
            {key: frozenset(neighbors) for key, neighbors in edges.items()}
        )

    def compare(self, left: tuple[str, ...], right: tuple[str, ...]) -> tuple[EdgePair, ...]:
        locations: dict[str, list[int]] = {}
        for i, edge in enumerate(right):
            locations.setdefault(edge, []).append(i)
        result = []
        for a in left:
            neighbors = self.adjacency.get(a, frozenset())
            matched = sorted(i for b in neighbors & locations.keys() for i in locations[b])
            result.extend((a, right[i]) for i in matched)
        return tuple(result)


def substitutions(
    incumbent: JointPlan, catalogue: RouteCatalogue, *, robot: int | None = None
) -> tuple[JointPlan, ...]:
    results = [incumbent]
    for motion in incumbent.motions:
        if robot is not None and motion.robot != robot:
            continue
        for route in catalogue.candidates(motion.origin.vertex, motion.route.nodes[-1]):
            if route.identifier != motion.route.identifier:
                results.append(incumbent.substitute(motion.robot, route))
    return tuple(results)


class ConflictPreparation:
    """Only incumbent pair relationships persist. No timing information is cached."""

    def __init__(self, index: ConflictIndex, incumbent: JointPlan) -> None:
        self.index = index
        self.routes = MappingProxyType({m.robot: m.route.edges for m in incumbent.motions})
        self._incumbent = MappingProxyType(
            {(a.robot, b.robot): self._compare(a, b) for a, b in combinations(incumbent.motions, 2)}
        )

    def _compare(self, a: Motion, b: Motion) -> tuple[EdgePair, ...]:
        return self.index.compare(a.route.edges, b.route.edges)

    def order(
        self, candidate: JointPlan, precedence: tuple[tuple[int, int], ...]
    ) -> tuple[tuple[EdgePair, ...], int]:
        """Apply explicit proposed orders, returning directed task pairs and rebuild count."""
        proposed = frozenset(precedence)
        result = []
        rebuilt = 0
        for a, b in combinations(candidate.motions, 2):
            direct = (a.robot, b.robot) in proposed
            reverse = (b.robot, a.robot) in proposed
            if direct and reverse:
                raise ValueError("contradictory access order")
            if not direct and not reverse:
                continue
            key = a.robot, b.robot
            if (
                key in self._incumbent
                and a.route.edges == self.routes[a.robot]
                and b.route.edges == self.routes[b.robot]
            ):
                pairs = self._incumbent[key]
            else:
                pairs = self._compare(a, b)
                rebuilt += 1
            for x, y in pairs:
                edge = (f"{a.robot}:{x}", f"{b.robot}:{y}")
                result.append(edge if direct else edge[::-1])
        return tuple(result), rebuilt
