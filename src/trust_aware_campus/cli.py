"""Command-line interface for the Trust-Aware Campus Assistant."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .context import CampusContext
from .evaluation import evaluate_integrated_scenarios, run_all
from .visualize import generate_all


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Trust-Aware Campus Assistant - Assignment 3")
    parser.add_argument(
        "command",
        choices=("demo", "evaluate", "visualize", "all"),
        help="Operation to run.",
    )
    parser.add_argument(
        "--project-root",
        default=str(Path(__file__).resolve().parents[2]),
        help="Assignment 3 project root containing data/, results/, and figures/.",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    root = Path(args.project_root).resolve()
    if args.command == "demo":
        rows = evaluate_integrated_scenarios(CampusContext.from_project_root(root))
        print(json.dumps(rows, indent=2))
    elif args.command == "evaluate":
        payload = run_all(root)
        print(json.dumps(payload["context"], indent=2))
        print(f"Wrote evaluation files to {root / 'results'}")
    elif args.command == "visualize":
        generate_all(root)
        print(f"Wrote figures to {root / 'figures'}")
    elif args.command == "all":
        run_all(root)
        generate_all(root)
        print(f"Evaluation and figures completed under {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
