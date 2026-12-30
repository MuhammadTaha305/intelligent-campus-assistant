"""The benchmark instance family.

Assignment 2 asks for experimental scenarios that vary the number of resources,
the number of courses, the number of constraints, resource availability and
scheduling flexibility.  Each instance below moves **one** axis away from the
common full-campus base so that the effect of that axis can be attributed
cleanly.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

from .campus_timetable import COURSES, PERIODS, ROOMS, build_problem
from .models import TimetableProblem

ALL_CONSTRAINTS = frozenset({
    "walking", "accessibility", "policy", "spread", "continuity", "lab_order", "workload",
})

#: Constraints kept when only the textbook-standard timetabling rules are used.
CORE_ONLY = frozenset({"accessibility", "policy", "workload"})


def _courses(*codes: str):
    by_code = {c.code: c for c in COURSES}
    return [by_code[code] for code in codes]


def _rooms(*codes: str):
    by_code = {r.code: r for r in ROOMS}
    return [by_code[code] for code in codes]


#: Reduced room stock.  The Auditorium, a second CS classroom, the Humanities
#: room and the Innovation Hub studio are withdrawn (refurbishment), leaving
#: only two rooms large enough for the 86-student Linear Algebra cohort.
LEAN_ROOMS = _rooms(
    "LHA", "LHB", "ENG1", "CS1", "SCI1", "BUS1", "DLC1",
    "SWL", "AIL", "ROB", "CHM", "PHY",
)

SMALL_COURSES = _courses("CS-101", "CS-370", "MT-102", "HU-105", "BA-110")
MEDIUM_COURSES = _courses(
    "CS-101", "CS-220", "CS-370", "AI-210", "PH-101", "CH-101",
    "MT-102", "HU-105", "BA-110",
)


def build_instances(shared_walking: Dict = None) -> List[TimetableProblem]:
    """Build the nine benchmark instances, sharing one walking-time matrix."""

    if shared_walking is None:
        from .campus_link import load_walking_matrices

        shared_walking, _ = load_walking_matrices({r.campus_location for r in ROOMS})

    common = dict(walking_matrices=shared_walking)

    return [
        build_problem(
            name="I1 Small faculty block",
            description="Five courses over the full five-day, five-period week. "
                        "Establishes the easy end of the difficulty range.",
            courses=SMALL_COURSES, **common),
        build_problem(
            name="I2 Medium faculty block",
            description="Nine courses over the full week. Doubles the number of "
                        "variables while holding resources constant.",
            courses=MEDIUM_COURSES, **common),
        build_problem(
            name="I3 Full campus",
            description="All thirteen courses over the full five-day, five-period "
                        "week with the complete room stock. The realistic "
                        "operating point.",
            **common),
        build_problem(
            name="I4 Full campus, 4 periods/day",
            description="Scheduling flexibility reduced by withdrawing the last "
                        "period of every day.",
            periods=PERIODS[:4], **common),
        build_problem(
            name="I5 Full campus, 3 periods/day",
            description="Scheduling flexibility reduced to a morning-only "
                        "timetable. Supply of slots is now close to demand.",
            periods=PERIODS[:3], **common),
        build_problem(
            name="I6 Full campus, lean room stock",
            description="Resource availability reduced: four teaching spaces are "
                        "withdrawn for refurbishment.",
            rooms=LEAN_ROOMS, **common),
        build_problem(
            name="I7 3 periods/day + lean rooms",
            description="Both scarcity axes applied together: the tightest "
                        "instance in the family.",
            periods=PERIODS[:3], rooms=LEAN_ROOMS, **common),
        build_problem(
            name="I8 3 periods/day, no walking constraint",
            description="Ablation of I5: the campus walking constraint inherited "
                        "from Assignment 1 is switched off.",
            periods=PERIODS[:3],
            enabled=ALL_CONSTRAINTS - {"walking"}, **common),
        build_problem(
            name="I9 3 periods/day, core constraints only",
            description="Ablation of I5: only clash, capacity, qualification, "
                        "availability, accessibility, policy and workload rules "
                        "remain. Campus-specific structure is removed.",
            periods=PERIODS[:3], enabled=CORE_ONLY, **common),
    ]


def instance_by_name(name: str, instances: Sequence[TimetableProblem] = None) -> TimetableProblem:
    instances = instances or build_instances()
    for problem in instances:
        if problem.name.startswith(name):
            return problem
    raise KeyError(name)
