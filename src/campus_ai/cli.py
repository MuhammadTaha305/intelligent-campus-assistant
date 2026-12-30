"""Command-line demonstration interface for the Campus Navigator AI."""

from __future__ import annotations

import argparse
from typing import Callable

from .campus_data import build_campus_graph
from .heuristics import campus_landmark_time, euclidean_time
from .scenarios import SCENARIOS
from .search import a_star_search, breadth_first_search, depth_first_search, uniform_cost_search


def _print_result(result) -> None:
    label = result.algorithm if not result.heuristic else f"{result.algorithm} ({result.heuristic})"
    print(f"\nAlgorithm: {label}")
    print(f"Found: {result.found}")
    if result.found:
        print("Route:")
        print("  " + " -> ".join(result.path))
        print(f"Steps: {result.steps}")
        print(f"Travel-time cost: {result.path_cost_min:.3f} minutes")
    print(f"Nodes expanded: {result.nodes_expanded}")
    print(f"Maximum frontier: {result.max_frontier}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Smart University Campus Navigator AI")
    parser.add_argument("--scenario", type=int, choices=range(1, len(SCENARIOS) + 1), default=1)
    parser.add_argument(
        "--algorithm",
        choices=["bfs", "dfs", "ucs", "astar-euclidean", "astar-landmark", "all"],
        default="all",
    )
    args = parser.parse_args()

    graph = build_campus_graph()
    scenario = SCENARIOS[args.scenario - 1]
    euclidean = euclidean_time(graph)
    landmark = campus_landmark_time(graph)
    algorithms: dict[str, Callable[[], object]] = {
        "bfs": lambda: breadth_first_search(graph, scenario),
        "dfs": lambda: depth_first_search(graph, scenario),
        "ucs": lambda: uniform_cost_search(graph, scenario),
        "astar-euclidean": lambda: a_star_search(graph, scenario, euclidean, "Euclidean-time"),
        "astar-landmark": lambda: a_star_search(graph, scenario, landmark, "Campus-landmark"),
    }

    print(f"Scenario: {scenario.name}")
    print(scenario.description)
    print(f"Start: {scenario.start} | Goal: {scenario.goal} | Profile: {scenario.profile.name}")

    selected = algorithms.keys() if args.algorithm == "all" else [args.algorithm]
    for name in selected:
        _print_result(algorithms[name]())


if __name__ == "__main__":
    main()
