"""Reproducible evaluation for the final integrated project."""

from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path
from typing import Dict, List, Mapping, Sequence

from campus_ai.campus_data import build_campus_graph
from campus_ai.heuristics import campus_landmark_time, euclidean_time
from campus_ai.scenarios import SCENARIOS
from campus_ai.search import a_star_search, breadth_first_search, depth_first_search, uniform_cost_search
from campus_scheduler.csp import TimetableCSP
from campus_scheduler.instances import build_instances
from campus_scheduler.solver import CONFIGURATIONS, solve
from trust_aware_campus.evaluation import evaluate_bayesian_network, evaluate_hmm, evaluate_mdp

from .core import IntegratedCampusAssistant


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def benchmark_navigation(repeats: int = 40) -> List[Dict[str, object]]:
    graph = build_campus_graph()
    euclid = euclidean_time(graph)
    landmark = campus_landmark_time(graph)
    variants = (
        ("BFS", lambda s: breadth_first_search(graph, s)),
        ("DFS", lambda s: depth_first_search(graph, s)),
        ("UCS", lambda s: uniform_cost_search(graph, s)),
        (
            "A* Calibrated Euclidean",
            lambda s: a_star_search(graph, s, euclid, "Calibrated-Euclidean"),
        ),
        (
            "A* Campus Landmark",
            lambda s: a_star_search(graph, s, landmark, "Campus-landmark"),
        ),
    )
    rows: List[Dict[str, object]] = []
    for scenario in SCENARIOS:
        for name, fn in variants:
            timings = []
            last = None
            for _ in range(repeats):
                started = time.perf_counter()
                last = fn(scenario)
                timings.append((time.perf_counter() - started) * 1000.0)
            assert last is not None
            rows.append(
                {
                    "scenario": scenario.name,
                    "algorithm": name,
                    "found": last.found,
                    "path_cost_min": round(last.path_cost_min, 6),
                    "steps": last.steps,
                    "nodes_expanded": last.nodes_expanded,
                    "max_frontier": last.max_frontier,
                    "median_runtime_ms": round(statistics.median(timings), 6),
                    "path": " -> ".join(last.path),
                }
            )
    return rows


def benchmark_scheduler() -> List[Dict[str, object]]:
    """Compact fresh benchmark covering realistic and tight operating points."""

    instances = build_instances()
    selected_instances = [instances[2], instances[4]]  # I3 full, I5 tight
    selected_configs = [CONFIGURATIONS[0], CONFIGURATIONS[1], CONFIGURATIONS[5]]
    rows: List[Dict[str, object]] = []
    for problem in selected_instances:
        for config in selected_configs:
            stats = solve(
                TimetableCSP(problem),
                config,
                node_limit=8_000,
                time_limit_s=8.0,
                measure_memory=False,
                instance_name=problem.name,
            )
            rows.append(
                {
                    "instance": problem.name,
                    "configuration": config.name,
                    "solved": stats.solved,
                    "budget_hit": stats.budget_hit,
                    "nodes_explored": stats.nodes_explored,
                    "value_retractions": stats.value_retractions,
                    "constraint_checks": stats.constraint_checks,
                    "runtime_ms": round(stats.runtime_ms, 3),
                    "hard_violations": stats.hard_violations,
                    "quality_score": None if not stats.solved else round(stats.quality_score, 3),
                }
            )
    return rows


def benchmark_probabilistic(ica: IntegratedCampusAssistant) -> Dict[str, object]:
    bn = evaluate_bayesian_network(ica.context)
    hmm_summary, hmm_steps = evaluate_hmm(sequences=250, length=10, seed=370)
    mdp_policy, mdp_summary = evaluate_mdp()
    return {
        "bayesian_sensitivity": bn,
        "hmm_quality_summary": hmm_summary,
        "hmm_accuracy_by_step": hmm_steps,
        "mdp_policy": mdp_policy,
        "mdp_reward_summary": mdp_summary,
    }


def evaluate_end_to_end(ica: IntegratedCampusAssistant) -> List[Dict[str, object]]:
    route = ica.run_dynamic_route_scenario()
    conflict_path = ica.project_root / "results" / "resource_conflict_repaired_timetable.csv"
    conflict = ica.repair_room_conflict(export_path=conflict_path)
    decision = ica.run_uncertainty_scenario()
    extra = ica.reason_and_recommend(
        "Wed",
        "P4",
        rain=False,
        high_sensor_reading=True,
        sensor_fault=None,
        network_degraded=True,
        observations=("Busy", "Busy", "Overloaded"),
    )
    return [
        {
            "scenario": "1 Dynamic Route Planning",
            "trigger": "Rain + flooded Administration-Plaza link + high peak load",
            "primary_engine": "BN/HMM + Navigation",
            "result": "Alternative route generated",
            "metric_1": f"P(congestion)={route.p_congestion:.3f}",
            "metric_2": f"route {route.baseline.cost_minutes:.2f}->{route.replanned.cost_minutes:.2f} min",
            "action": "REPLAN_ROUTE",
            "explanation": route.explanation,
        },
        {
            "scenario": "2 Resource Conflict Resolution",
            "trigger": conflict.conflict,
            "primary_engine": "CSP + Navigation-derived walking constraints",
            "result": "Feasible repaired timetable" if conflict.solved else "No solution within budget",
            "metric_1": f"violations={conflict.hard_violations}",
            "metric_2": f"changed_sessions={len(conflict.changed_sessions)}",
            "action": "REPAIR_TIMETABLE",
            "explanation": conflict.explanation,
        },
        {
            "scenario": "3 Decision Support Under Uncertainty",
            "trigger": "High sensor reading contradicts quiet evidence; sensor diagnosed faulty",
            "primary_engine": "Bayesian Network + HMM + MDP",
            "result": f"MDP state {decision.mdp_state}",
            "metric_1": f"risk={decision.risk_score:.3f}",
            "metric_2": f"P(sensor fault)={decision.p_sensor_fault:.3f}",
            "action": decision.action,
            "explanation": decision.explanation,
        },
        {
            "scenario": "4 Optional Stress Case",
            "trigger": "High-load Wednesday P4 + degraded alerts + rising occupancy",
            "primary_engine": "BN + HMM + MDP",
            "result": f"MDP state {extra.mdp_state}",
            "metric_1": f"risk={extra.risk_score:.3f}",
            "metric_2": f"P(congestion)={extra.p_congestion:.3f}",
            "action": extra.action,
            "explanation": extra.explanation,
        },
    ]


def run_all(project_root: str | Path | None = None) -> Dict[str, object]:
    ica = IntegratedCampusAssistant(project_root)
    out = ica.project_root / "results"
    out.mkdir(parents=True, exist_ok=True)

    navigation = benchmark_navigation()
    _write_csv(out / "final_navigation_benchmark.csv", navigation)

    scheduler = benchmark_scheduler()
    _write_csv(out / "final_scheduler_benchmark.csv", scheduler)

    probabilistic = benchmark_probabilistic(ica)
    _write_csv(out / "final_bayesian_sensitivity.csv", probabilistic["bayesian_sensitivity"])
    _write_csv(out / "final_hmm_quality_summary.csv", probabilistic["hmm_quality_summary"])
    _write_csv(out / "final_hmm_accuracy_by_step.csv", probabilistic["hmm_accuracy_by_step"])
    _write_csv(out / "final_mdp_policy.csv", probabilistic["mdp_policy"])
    _write_csv(out / "final_mdp_reward_summary.csv", probabilistic["mdp_reward_summary"])

    integrated = evaluate_end_to_end(ica)
    _write_csv(out / "final_integrated_scenarios.csv", integrated)

    payload = {
        "context": ica.context.describe_integration(),
        "navigation": navigation,
        "scheduler": scheduler,
        **probabilistic,
        "integrated_scenarios": integrated,
    }
    (out / "final_evaluation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
