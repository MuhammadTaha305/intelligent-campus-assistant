"""Admissible and consistent heuristics for A* campus navigation.

The original campus drawing is schematic: some declared edge lengths are shorter
than the Euclidean distance between their plotted coordinates.  A raw
straight-line heuristic would therefore over-estimate on those edges.  The
integrated project fixes that modelling mismatch by calibrating coordinate
lengths with the smallest declared-edge/coordinate-distance ratio in the graph.
The calibrated geometric heuristic is a lower bound for every edge and is thus
safe for A* without changing the campus topology or the scheduler's cached
walking times.
"""

from __future__ import annotations

import heapq
import math
from typing import Callable, Dict, Iterable, Mapping

from .models import CampusGraph, UserProfile

Heuristic = Callable[[str, str, UserProfile], float]


def coordinate_scale(graph: CampusGraph) -> float:
    """Return a conservative conversion from schematic coordinate units to metres.

    For every directed edge ``u -> v`` we need ``scale * euclid(u,v) <= distance``.
    Choosing the minimum ratio across the graph guarantees this.  ``1.0`` is an
    upper cap so a metrically faithful map keeps the usual Euclidean heuristic.
    """

    ratios = []
    for edge in graph.connections.values():
        a = graph.locations[edge.source]
        b = graph.locations[edge.target]
        schematic = math.hypot(a.x - b.x, a.y - b.y)
        if schematic > 0:
            ratios.append(edge.distance_m / schematic)
    return min(1.0, min(ratios, default=1.0))


def euclidean_time(graph: CampusGraph) -> Heuristic:
    """Calibrated straight-line travel time in minutes.

    The global coordinate scale makes the geometric distance no larger than the
    declared distance of any graph edge.  Edge time factors and congestion are
    never below 1, so this is admissible.  It is consistent because scaled
    Euclidean distance obeys the triangle inequality and each real transition
    costs at least its scaled geometric length.
    """

    scale = coordinate_scale(graph)

    def h(node: str, goal: str, profile: UserProfile) -> float:
        a = graph.locations[node]
        b = graph.locations[goal]
        distance_m = scale * math.hypot(a.x - b.x, a.y - b.y)
        return distance_m / profile.speed_mps / 60.0

    return h


LANDMARKS = ("Main Gate", "North Gate", "Central Library", "Stadium")


def _build_relaxed_undirected_adjacency(graph: CampusGraph):
    """Create a restriction-free undirected distance graph.

    Ignoring direction, restrictions, congestion, and time factors can only make
    paths cheaper, so distances in this graph are valid optimistic lower bounds.
    """

    adjacency: Dict[str, Dict[str, float]] = {name: {} for name in graph.locations}
    for edge in graph.connections.values():
        current = adjacency[edge.source].get(edge.target)
        if current is None or edge.distance_m < current:
            adjacency[edge.source][edge.target] = edge.distance_m
        reverse = adjacency[edge.target].get(edge.source)
        if reverse is None or edge.distance_m < reverse:
            adjacency[edge.target][edge.source] = edge.distance_m
    return adjacency


def _dijkstra_distances(adjacency: Mapping[str, Mapping[str, float]], source: str) -> Dict[str, float]:
    distances = {name: math.inf for name in adjacency}
    distances[source] = 0.0
    queue = [(0.0, source)]
    while queue:
        distance, node = heapq.heappop(queue)
        if distance != distances[node]:
            continue
        for neighbor, weight in adjacency[node].items():
            new_distance = distance + weight
            if new_distance < distances[neighbor]:
                distances[neighbor] = new_distance
                heapq.heappush(queue, (new_distance, neighbor))
    return distances


def campus_landmark_time(graph: CampusGraph, landmarks: Iterable[str] = LANDMARKS) -> Heuristic:
    """Domain-specific ALT-style landmark heuristic.

    Four recognizable campus hubs are landmarks.  In the relaxed undirected
    declared-distance graph, ``|d(L,g)-d(L,n)|`` is a lower bound on the real
    constrained distance.  The maximum across landmarks and the calibrated
    geometric lower bound remains admissible and consistent.
    """

    relaxed = _build_relaxed_undirected_adjacency(graph)
    tables = {landmark: _dijkstra_distances(relaxed, landmark) for landmark in landmarks}
    euclidean = euclidean_time(graph)

    def h(node: str, goal: str, profile: UserProfile) -> float:
        lower_bound_m = max(abs(table[goal] - table[node]) for table in tables.values())
        landmark_minutes = lower_bound_m / profile.speed_mps / 60.0
        return max(euclidean(node, goal, profile), landmark_minutes)

    return h
