"""BFS, DFS, UCS, and A* implementations for campus navigation."""

from __future__ import annotations

import heapq
import itertools
from collections import deque
from typing import Callable, Dict, List, Optional, Tuple

from .models import CampusGraph, Scenario, SearchResult

Heuristic = Callable[[str, str, object], float]


def _reconstruct(parent: Dict[str, Optional[str]], goal: str) -> List[str]:
    path: List[str] = []
    current: Optional[str] = goal
    while current is not None:
        path.append(current)
        current = parent[current]
    path.reverse()
    return path


def _validate_problem(graph: CampusGraph, scenario: Scenario) -> None:
    graph.validate_location(scenario.start)
    graph.validate_location(scenario.goal)
    if not graph.is_node_allowed(scenario.start, scenario.profile, scenario):
        raise ValueError(f"Start location is not available: {scenario.start}")
    if not graph.is_node_allowed(scenario.goal, scenario.profile, scenario):
        raise ValueError(f"Goal location is not available: {scenario.goal}")


def breadth_first_search(graph: CampusGraph, scenario: Scenario) -> SearchResult:
    """Unweighted shortest-path search measured by number of actions."""

    _validate_problem(graph, scenario)
    queue = deque([scenario.start])
    parent: Dict[str, Optional[str]] = {scenario.start: None}
    expanded = 0
    max_frontier = 1

    while queue:
        node = queue.popleft()
        expanded += 1
        if node == scenario.goal:
            path = _reconstruct(parent, node)
            return SearchResult(
                "BFS", True, path,
                graph.path_cost_minutes(path, scenario.profile, scenario),
                expanded, max_frontier, len(parent),
            )
        for edge in graph.neighbors(node, scenario.profile, scenario):
            if edge.target not in parent:
                parent[edge.target] = node
                queue.append(edge.target)
        max_frontier = max(max_frontier, len(queue))

    return SearchResult("BFS", False, [], float("inf"), expanded, max_frontier, len(parent))


def depth_first_search(graph: CampusGraph, scenario: Scenario) -> SearchResult:
    """Iterative graph-search DFS with deterministic neighbor ordering."""

    _validate_problem(graph, scenario)
    stack = [scenario.start]
    parent: Dict[str, Optional[str]] = {scenario.start: None}
    expanded = 0
    max_frontier = 1

    while stack:
        node = stack.pop()
        expanded += 1
        if node == scenario.goal:
            path = _reconstruct(parent, node)
            return SearchResult(
                "DFS", True, path,
                graph.path_cost_minutes(path, scenario.profile, scenario),
                expanded, max_frontier, len(parent),
            )
        # Reverse alphabetical push means alphabetically earliest neighbor is explored first.
        neighbors = list(graph.neighbors(node, scenario.profile, scenario))
        for edge in reversed(neighbors):
            if edge.target not in parent:
                parent[edge.target] = node
                stack.append(edge.target)
        max_frontier = max(max_frontier, len(stack))

    return SearchResult("DFS", False, [], float("inf"), expanded, max_frontier, len(parent))


def uniform_cost_search(graph: CampusGraph, scenario: Scenario) -> SearchResult:
    """Optimal search for non-negative profile-dependent edge costs."""

    _validate_problem(graph, scenario)
    counter = itertools.count()
    queue: List[Tuple[float, int, str]] = [(0.0, next(counter), scenario.start)]
    best_cost = {scenario.start: 0.0}
    parent: Dict[str, Optional[str]] = {scenario.start: None}
    expanded = 0
    max_frontier = 1

    while queue:
        cost, _, node = heapq.heappop(queue)
        if cost != best_cost.get(node):
            continue
        expanded += 1
        if node == scenario.goal:
            path = _reconstruct(parent, node)
            return SearchResult(
                "UCS", True, path, cost, expanded, max_frontier, len(best_cost)
            )
        for edge in graph.neighbors(node, scenario.profile, scenario):
            new_cost = cost + graph.edge_cost_minutes(edge, scenario.profile, scenario)
            if new_cost < best_cost.get(edge.target, float("inf")):
                best_cost[edge.target] = new_cost
                parent[edge.target] = node
                heapq.heappush(queue, (new_cost, next(counter), edge.target))
        max_frontier = max(max_frontier, len(queue))

    return SearchResult("UCS", False, [], float("inf"), expanded, max_frontier, len(best_cost))


def a_star_search(
    graph: CampusGraph,
    scenario: Scenario,
    heuristic: Callable[[str, str, object], float],
    heuristic_name: str,
) -> SearchResult:
    """A* graph search using a supplied admissible heuristic."""

    _validate_problem(graph, scenario)
    counter = itertools.count()
    start_h = heuristic(scenario.start, scenario.goal, scenario.profile)
    queue: List[Tuple[float, float, int, str]] = [
        (start_h, 0.0, next(counter), scenario.start)
    ]
    best_cost = {scenario.start: 0.0}
    parent: Dict[str, Optional[str]] = {scenario.start: None}
    expanded = 0
    max_frontier = 1

    while queue:
        _, cost, _, node = heapq.heappop(queue)
        if cost != best_cost.get(node):
            continue
        expanded += 1
        if node == scenario.goal:
            path = _reconstruct(parent, node)
            return SearchResult(
                "A*", True, path, cost, expanded, max_frontier, len(best_cost),
                heuristic=heuristic_name,
            )
        for edge in graph.neighbors(node, scenario.profile, scenario):
            new_cost = cost + graph.edge_cost_minutes(edge, scenario.profile, scenario)
            if new_cost < best_cost.get(edge.target, float("inf")):
                best_cost[edge.target] = new_cost
                parent[edge.target] = node
                estimate = heuristic(edge.target, scenario.goal, scenario.profile)
                heapq.heappush(
                    queue,
                    (new_cost + estimate, new_cost, next(counter), edge.target),
                )
        max_frontier = max(max_frontier, len(queue))

    return SearchResult(
        "A*", False, [], float("inf"), expanded, max_frontier, len(best_cost),
        heuristic=heuristic_name,
    )
