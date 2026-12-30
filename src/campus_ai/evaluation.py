"""Reproducible experimental evaluation for all search algorithms."""

from __future__ import annotations

import csv
import json
import statistics
import time
import tracemalloc
from pathlib import Path
from typing import Callable, List, Tuple

from .campus_data import build_campus_graph
from .heuristics import campus_landmark_time, euclidean_time
from .models import CampusGraph, Scenario, SearchResult
from .scenarios import SCENARIOS
from .search import a_star_search, breadth_first_search, depth_first_search, uniform_cost_search


def _timed_run(run: Callable[[], SearchResult], repetitions: int = 40) -> SearchResult:
    """Use a median runtime and one tracemalloc measurement for stable metrics."""

    timings = []
    baseline: SearchResult | None = None
    for _ in range(repetitions):
        start = time.perf_counter_ns()
        result = run()
        elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000.0
        timings.append(elapsed_ms)
        baseline = result

    assert baseline is not None
    tracemalloc.start()
    measured = run()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Guard against accidental nondeterminism.
    if measured.path != baseline.path or abs(measured.path_cost_min - baseline.path_cost_min) > 1e-9:
        raise RuntimeError("Search result changed between repeated runs")

    measured.runtime_ms = statistics.median(timings)
    measured.peak_memory_kb = peak / 1024.0
    return measured


def evaluate_scenario(graph: CampusGraph, scenario: Scenario, repetitions: int = 40) -> List[SearchResult]:
    euclidean = euclidean_time(graph)
    landmark = campus_landmark_time(graph)
    runners: List[Tuple[str, Callable[[], SearchResult]]] = [
        ("BFS", lambda: breadth_first_search(graph, scenario)),
        ("DFS", lambda: depth_first_search(graph, scenario)),
        ("UCS", lambda: uniform_cost_search(graph, scenario)),
        ("A* Euclidean", lambda: a_star_search(graph, scenario, euclidean, "Euclidean-time")),
        ("A* Landmark", lambda: a_star_search(graph, scenario, landmark, "Campus-landmark")),
    ]
    return [_timed_run(runner, repetitions) for _, runner in runners]


def evaluate_all(repetitions: int = 40):
    graph = build_campus_graph()
    rows = []
    full_results = {}
    for scenario in SCENARIOS:
        scenario_results = evaluate_scenario(graph, scenario, repetitions)
        full_results[scenario.name] = scenario_results
        for result in scenario_results:
            label = result.algorithm if not result.heuristic else f"A* ({result.heuristic})"
            rows.append({
                "scenario": scenario.name,
                "algorithm": label,
                "found": result.found,
                "path": " -> ".join(result.path),
                "steps": result.steps,
                "path_cost_min": round(result.path_cost_min, 4),
                "nodes_expanded": result.nodes_expanded,
                "visited_count": result.visited_count,
                "max_frontier": result.max_frontier,
                "runtime_ms_median": round(result.runtime_ms, 6),
                "peak_memory_kb": round(result.peak_memory_kb, 3),
            })
    return graph, full_results, rows


def save_results(output_dir: Path, repetitions: int = 40) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    _, _, rows = evaluate_all(repetitions)
    csv_path = output_dir / "benchmark_results.csv"
    json_path = output_dir / "benchmark_results.json"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    save_results(project_root / "results")
    print(f"Saved results to {project_root / 'results'}")
