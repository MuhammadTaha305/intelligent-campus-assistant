"""Bridge between the scheduling and navigation engines in the integrated ICA.

The final project keeps the Assignment 1 and Assignment 2 packages in one
``src`` tree.  Walking times are therefore computed directly from ``campus_ai``
when a refresh is requested, while the committed cache keeps normal startup
instant and reproducible.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_PATH = PROJECT_ROOT / "data" / "walking_times.json"
WALK_PROFILE = "walking"
ACCESSIBLE_PROFILE = "accessible"


def _import_navigation():
    from campus_ai.campus_data import build_campus_graph
    from campus_ai.models import Scenario, UserProfile
    from campus_ai.search import uniform_cost_search
    return build_campus_graph, Scenario, UserProfile, uniform_cost_search


def compute_walking_matrices(locations: Iterable[str]) -> Dict[str, Dict[Tuple[str, str], float]]:
    """Compute exact pairwise walking times using the live navigation engine."""

    build_campus_graph, Scenario, UserProfile, uniform_cost_search = _import_navigation()
    graph = build_campus_graph()
    profiles = {
        WALK_PROFILE: UserProfile("Student walking", "student", speed_mps=1.40),
        ACCESSIBLE_PROFILE: UserProfile(
            "Wheelchair student", "student", speed_mps=1.05, requires_accessible=True
        ),
    }
    nodes = sorted(set(locations))
    matrices: Dict[str, Dict[Tuple[str, str], float]] = {}
    for profile_name, profile in profiles.items():
        table: Dict[Tuple[str, str], float] = {}
        for source in nodes:
            for target in nodes:
                if source == target:
                    table[(source, target)] = 0.0
                    continue
                scenario = Scenario(
                    name="timetable-transition",
                    start=source,
                    goal=target,
                    profile=profile,
                    description="Inter-session walking transition",
                )
                result = uniform_cost_search(graph, scenario)
                table[(source, target)] = result.path_cost_min if result.found else float("inf")
        matrices[profile_name] = table
    return matrices


def _serialise(matrices: Dict[str, Dict[Tuple[str, str], float]]) -> dict:
    return {
        profile: {
            f"{a}||{b}": (None if value == float("inf") else round(value, 6))
            for (a, b), value in table.items()
        }
        for profile, table in matrices.items()
    }


def _deserialise(payload: dict) -> Dict[str, Dict[Tuple[str, str], float]]:
    matrices: Dict[str, Dict[Tuple[str, str], float]] = {}
    for profile, table in payload.items():
        parsed: Dict[Tuple[str, str], float] = {}
        for key, value in table.items():
            a, b = key.split("||")
            parsed[(a, b)] = float("inf") if value is None else float(value)
        matrices[profile] = parsed
    return matrices


def load_walking_matrices(
    locations: Iterable[str], *, refresh: bool = False
) -> Tuple[Dict[str, Dict[Tuple[str, str], float]], str]:
    """Load cached matrices or recompute them from the live navigation engine."""

    wanted = sorted(set(locations))
    if not refresh and CACHE_PATH.is_file():
        cached = _deserialise(json.loads(CACHE_PATH.read_text(encoding="utf-8")))
        walk = cached.get(WALK_PROFILE, {})
        if all((a, b) in walk for a in wanted for b in wanted):
            return cached, f"cache ({CACHE_PATH.name})"

    matrices = compute_walking_matrices(wanted)
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(_serialise(matrices), indent=2), encoding="utf-8")
    return matrices, "live campus_ai navigation engine (UCS)"


def teaching_locations() -> List[str]:
    from .campus_timetable import ROOMS
    return sorted({room.campus_location for room in ROOMS})
