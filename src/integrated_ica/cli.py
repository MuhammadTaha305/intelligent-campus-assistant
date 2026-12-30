"""Command-line entry points for the integrated Intelligent Campus Assistant."""

from __future__ import annotations

import argparse
import json

from .core import IntegratedCampusAssistant
from .evaluation import run_all


def _route_text(outcome) -> str:
    return " -> ".join(outcome.path) if outcome.found else "NO ROUTE"


def print_demo(ica: IntegratedCampusAssistant) -> None:
    print("=" * 78)
    print("INTELLIGENT CAMPUS ASSISTANT - FINAL INTEGRATED PROJECT DEMO")
    print("=" * 78)
    print("Campus: Smart University Campus | 41 locations | 39-session timetable")

    print("\n[SCENARIO 1] Dynamic Route Planning")
    route = ica.run_dynamic_route_scenario()
    print(f"  Baseline : {_route_text(route.baseline)}")
    print(f"             {route.baseline.cost_minutes:.2f} min, {route.baseline.nodes_expanded} nodes expanded")
    print(f"  Replanned: {_route_text(route.replanned)}")
    print(f"             {route.replanned.cost_minutes:.2f} min, {route.replanned.nodes_expanded} nodes expanded")
    print(f"  Beliefs  : P(congestion)={route.p_congestion:.1%}, HMM high/critical={route.hmm_high_risk:.1%}")
    print(f"  Why      : {route.explanation}")

    print("\n[SCENARIO 2] Resource Conflict Resolution")
    conflict = ica.repair_room_conflict(
        export_path=ica.project_root / "results" / "resource_conflict_repaired_timetable.csv"
    )
    print(f"  Conflict : {conflict.conflict}")
    print(f"  Affected : {', '.join(conflict.affected_sessions) or 'none'}")
    print(f"  Solver   : solved={conflict.solved}, {conflict.runtime_ms:.1f} ms, {conflict.nodes_explored} nodes")
    for change in conflict.changed_sessions:
        print(
            f"  Repair   : {change.session}: {change.old_slot} / {change.old_room} -> "
            f"{change.new_slot} / {change.new_room}"
        )
    print(f"  Why      : {conflict.explanation}")

    print("\n[SCENARIO 3] Decision Support Under Uncertainty")
    decision = ica.run_uncertainty_scenario()
    print(f"  Slot     : {decision.slot}, scheduled enrolment={decision.scheduled_enrolment}")
    print(
        f"  BN       : P(occupancy)={decision.p_high_occupancy:.1%}, "
        f"P(congestion)={decision.p_congestion:.1%}, P(sensor fault)={decision.p_sensor_fault:.1%}"
    )
    print(
        "  HMM      : " + ", ".join(f"{state}={prob:.1%}" for state, prob in decision.hmm_belief.items())
    )
    print(f"  MDP      : state={decision.mdp_state}, risk={decision.risk_score:.2f}, action={decision.action}")
    print(f"  Why      : {decision.explanation}")

    print("\n" + "=" * 78)
    print("All three required end-to-end scenarios completed.")
    print("=" * 78)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Final Integrated Intelligent Campus Assistant")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Run the three required end-to-end scenarios")
    sub.add_parser("evaluate", help="Regenerate the complete final evaluation")

    nav = sub.add_parser("navigate", help="Run an interactive route query")
    nav.add_argument("start")
    nav.add_argument("goal")
    nav.add_argument("--profile", choices=("student", "accessible", "emergency"), default="student")
    nav.add_argument("--algorithm", default="auto")

    reason = sub.add_parser("reason", help="Run BN/HMM/MDP decision support")
    reason.add_argument("day", choices=("Mon", "Tue", "Wed", "Thu", "Fri"))
    reason.add_argument("period", choices=("P1", "P2", "P3", "P4", "P5"))
    reason.add_argument("--rain", action="store_true")
    reason.add_argument("--reading", action="store_true", help="High occupancy sensor reading")
    reason.add_argument("--sensor-fault", choices=("true", "false", "unknown"), default="unknown")
    reason.add_argument("--network-degraded", choices=("true", "false", "unknown"), default="unknown")
    reason.add_argument("--observations", default="Busy,Busy,Overloaded")
    return parser


def _tri(value: str):
    return None if value == "unknown" else value == "true"


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    ica = IntegratedCampusAssistant()
    if args.command == "demo":
        print_demo(ica)
    elif args.command == "evaluate":
        payload = run_all(ica.project_root)
        print(json.dumps(payload["context"], indent=2))
        print(f"Results written to {ica.project_root / 'results'}")
    elif args.command == "navigate":
        result = ica.navigate(args.start, args.goal, profile=args.profile, algorithm=args.algorithm)
        print(json.dumps(result.to_dict(), indent=2))
    elif args.command == "reason":
        result = ica.reason_and_recommend(
            args.day,
            args.period,
            rain=args.rain,
            high_sensor_reading=args.reading,
            sensor_fault=_tri(args.sensor_fault),
            network_degraded=_tri(args.network_degraded),
            observations=tuple(x.strip() for x in args.observations.split(",") if x.strip()),
        )
        print(json.dumps(result.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
