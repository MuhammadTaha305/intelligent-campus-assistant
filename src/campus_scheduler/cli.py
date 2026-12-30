"""Command-line interface for the Smart Scheduler AI."""

from __future__ import annotations

import argparse
from pathlib import Path

from .constraints import violations
from .csp import TimetableCSP
from .instances import build_instances
from .quality import evaluate_quality
from .solver import CONFIGURATIONS, config_by_name, solve


def print_timetable(problem, solution) -> None:
    days = list(dict.fromkeys(s.day for s in problem.slots))
    periods = list(dict.fromkeys(s.period for s in problem.slots))
    label = {s.period: s.label for s in problem.slots}

    placed = {}
    for session in problem.sessions:
        value = solution[session.key]
        slot = problem.slot_by_index[value.slot_index]
        room = problem.room_by_code[value.room_code]
        instructor = problem.instructor_by_code[value.instructor_code]
        placed.setdefault((slot.day, slot.period), []).append(
            f"{session.key:<20} {'+'.join(session.groups):<12} "
            f"{room.name:<24} {instructor.name}"
        )

    for day in days:
        print(f"\n{day}")
        print("-" * 96)
        for period in periods:
            entries = sorted(placed.get((day, period), []))
            header = f"  {period} {label[period]}"
            if not entries:
                print(f"{header}   -")
                continue
            print(f"{header}")
            for entry in entries:
                print(f"      {entry}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Smart University Campus timetable generator")
    parser.add_argument("--instance", default="I3",
                        help="Instance prefix, e.g. I1 ... I9 (default: I3 full campus)")
    parser.add_argument("--config", default="C7 BT + MAC + MRV + Degree + LCV",
                        help="Solver configuration name")
    parser.add_argument("--list", action="store_true", help="List instances and configurations")
    parser.add_argument("--time-limit", type=float, default=30.0)
    parser.add_argument("--node-limit", type=int, default=200_000)
    parser.add_argument("--export", type=Path, help="Optional CSV export path")
    args = parser.parse_args()

    instances = build_instances()

    if args.list:
        print("Instances:")
        for problem in instances:
            print(f"  {problem.name:44} {len(problem.sessions):>3} variables, "
                  f"{len(problem.slots):>2} slots, {len(problem.rooms):>2} rooms")
        print("\nConfigurations:")
        for config in CONFIGURATIONS:
            print(f"  {config.name}")
        return

    problem = next(p for p in instances if p.name.startswith(args.instance))
    config = config_by_name(args.config)
    csp = TimetableCSP(problem)

    print(f"Instance : {problem.name}")
    print(f"           {problem.description}")
    print(f"Config   : {config.name}")
    print(f"Variables: {len(problem.sessions)}   initial domains: {csp.total_domain_size()}   "
          f"raw search space: 10^{csp.search_space_log10():.1f}")

    stats = solve(csp, config, node_limit=args.node_limit, time_limit_s=args.time_limit,
                  instance_name=problem.name)

    print(f"\nSolved   : {stats.solved}"
          + ("  (search budget exhausted)" if stats.timed_out else ""))
    print(f"Nodes    : {stats.nodes_explored}   value retractions: {stats.value_retractions}   "
          f"backtracks: {stats.backtracks}")
    print(f"Checks   : {stats.constraint_checks}   values pruned: {stats.values_pruned}   "
          f"AC-3 prunes: {stats.ac3_prunes}")
    print(f"Runtime  : {stats.runtime_ms:.1f} ms   peak memory: {stats.peak_memory_kb:.1f} KB")

    if not stats.solved:
        return

    problems = violations(problem, stats.solution)
    quality = evaluate_quality(problem, stats.solution)
    print(f"Violations: {len(problems)}")
    print(f"Quality   : score {quality.score:.1f}/100  "
          f"(walking {quality.cohort_walking_minutes:.1f} min, "
          f"{quality.cohort_gap_periods} idle periods, "
          f"{quality.daily_overload_sessions} overloaded, "
          f"{quality.instructor_building_changes} instructor moves)")
    print("Per-cohort walking (minutes): " + ", ".join(
        f"{k} {v:.1f}" for k, v in sorted(quality.per_group_walking.items())))

    print_timetable(problem, stats.solution)

    if args.export:
        from .evaluation import export_timetable

        export_timetable(problem, stats.solution, args.export)
        print(f"\nTimetable exported to {args.export}")


if __name__ == "__main__":
    main()
