"""Reproducible benchmark harness for the timetabling CSP.

Runs every solver configuration against every instance and exports the metrics
required by the assignment brief: solution quality, runtime, search space
explored, constraint violations and the impact of each optimisation strategy.
"""

from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .csp import TimetableCSP
from .instances import build_instances
from .models import Assignment, SolveStats, TimetableProblem
from .quality import evaluate_quality
from .solver import CONFIGURATIONS, SolverConfig, solve

#: Budgets applied to every single run.  A configuration that exhausts either
#: budget is recorded as unsolved-within-budget rather than as infeasible.
#:
#: The node budget is deliberately set low enough to bind before the wall-clock
#: budget for configurations that thrash, so that their reported effort is an
#: exactly reproducible number rather than "however far it got in N seconds".
#: Configurations whose cost is concentrated in value ordering rather than node
#: expansion can still be stopped by the clock; the ``budget_hit`` column
#: records which budget bound in every case.
NODE_LIMIT = 8_000
TIME_LIMIT_S = 12.0
#: Repeat fast runs to stabilise the timing; expensive runs are measured once.
MAX_REPETITIONS = 5
REPEAT_BUDGET_S = 1.5


def run_one(
    problem: TimetableProblem,
    config: SolverConfig,
    *,
    node_limit: int = NODE_LIMIT,
    time_limit_s: float = TIME_LIMIT_S,
    repetitions: int = MAX_REPETITIONS,
) -> SolveStats:
    """Solve once, then repeat cheap runs to obtain a median runtime."""

    csp = TimetableCSP(problem)
    stats = solve(csp, config, node_limit=node_limit, time_limit_s=time_limit_s,
                  instance_name=problem.name)

    timings = [stats.runtime_ms]
    if stats.runtime_ms / 1000.0 < REPEAT_BUDGET_S / repetitions:
        for _ in range(repetitions - 1):
            repeat = solve(TimetableCSP(problem), config, node_limit=node_limit,
                           time_limit_s=time_limit_s, measure_memory=False,
                           instance_name=problem.name)
            # Determinism guard: identical search must give identical counters.
            if repeat.nodes_explored != stats.nodes_explored:
                raise RuntimeError(
                    f"Non-deterministic search for {config.name} on {problem.name}"
                )
            timings.append(repeat.runtime_ms)
    stats.runtime_ms = statistics.median(timings)
    return stats


def row_for(problem: TimetableProblem, csp: TimetableCSP, stats: SolveStats) -> Dict[str, object]:
    row: Dict[str, object] = {
        "instance": problem.name,
        "variables": len(problem.sessions),
        "slots": len(problem.slots),
        "rooms": len(problem.rooms),
        "constraints_enabled": len(problem.enabled),
        "initial_domain_total": csp.total_domain_size(),
        "search_space_log10": round(csp.search_space_log10(), 2),
        "config": stats.config,
        "solved": stats.solved,
        "timed_out": stats.timed_out,
        "budget_hit": stats.budget_hit,
        "nodes_explored": stats.nodes_explored,
        "assignments_tried": stats.assignments_tried,
        "value_retractions": stats.value_retractions,
        "backtracks": stats.backtracks,
        "constraint_checks": stats.constraint_checks,
        "values_pruned": stats.values_pruned,
        "ac3_revisions": stats.ac3_revisions,
        "ac3_prunes": stats.ac3_prunes,
        "runtime_ms": round(stats.runtime_ms, 4),
        "peak_memory_kb": round(stats.peak_memory_kb, 3),
        "hard_violations": stats.hard_violations,
    }
    if stats.solution is not None:
        quality = evaluate_quality(problem, stats.solution)
        row.update(quality.as_row())
    else:
        row.update({
            "cohort_walking_minutes": "",
            "cohort_gap_periods": "",
            "daily_overload_sessions": "",
            "instructor_building_changes": "",
            "soft_penalty": "",
            "quality_score": "",
        })
    return row


def evaluate_all(
    instances: Optional[Sequence[TimetableProblem]] = None,
    configurations: Sequence[SolverConfig] = CONFIGURATIONS,
    *,
    verbose: bool = True,
) -> List[Dict[str, object]]:
    instances = list(instances or build_instances())
    rows: List[Dict[str, object]] = []
    for problem in instances:
        csp = TimetableCSP(problem)
        if verbose:
            print(f"\n{problem.name}  ({len(problem.sessions)} variables, "
                  f"{len(problem.slots)} slots, {len(problem.rooms)} rooms)")
        for config in configurations:
            started = time.perf_counter()
            stats = run_one(problem, config)
            rows.append(row_for(problem, csp, stats))
            if verbose:
                status = "solved" if stats.solved else ("TIMEOUT" if stats.timed_out else "no solution")
                print(f"  {config.name:36} {status:12} "
                      f"nodes={stats.nodes_explored:<7} backtracks={stats.backtracks:<7} "
                      f"checks={stats.constraint_checks:<10} {stats.runtime_ms:9.1f} ms "
                      f"(wall {time.perf_counter() - started:5.1f}s)")
    return rows


def save_results(output_dir: Path, rows: Optional[List[Dict[str, object]]] = None) -> List[Dict[str, object]]:
    rows = rows if rows is not None else evaluate_all()
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "benchmark_results.csv"
    json_path = output_dir / "benchmark_results.json"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)
    return rows


def export_timetable(problem: TimetableProblem, solution: Dict[str, Assignment], path: Path) -> None:
    """Write a solved timetable as a flat CSV for inspection."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["session", "course", "kind", "cohorts", "day", "period",
                         "time", "room", "campus_location", "instructor", "size"])
        for session in problem.sessions:
            value = solution[session.key]
            slot = problem.slot_by_index[value.slot_index]
            room = problem.room_by_code[value.room_code]
            instructor = problem.instructor_by_code[value.instructor_code]
            writer.writerow([
                session.key, session.course_code, session.kind, "+".join(session.groups),
                slot.day, slot.period, slot.label, room.name, room.campus_location,
                instructor.name, session.enrollment,
            ])
