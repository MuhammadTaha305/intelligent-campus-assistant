"""Solution-quality model.

Hard constraints decide *feasibility*; they say nothing about whether one legal
timetable is nicer to live with than another.  This module scores the soft,
campus-specific preferences that separate two feasible timetables, which is what
the evaluation reports as "solution quality".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from .models import Assignment, TimetableProblem

#: Relative importance of each soft objective.
WEIGHTS = {
    "cohort_walking": 1.0,     # per minute walked between back-to-back classes
    "cohort_gaps": 2.0,        # per idle period stranded inside a cohort's day
    "daily_overload": 3.0,     # per session beyond the comfortable daily maximum
    "instructor_moves": 1.5,   # per building change an instructor must make
}

#: Sessions per day a cohort can comfortably absorb.
COMFORTABLE_DAILY_LOAD = 3


@dataclass
class QualityReport:
    cohort_walking_minutes: float = 0.0
    cohort_gap_periods: int = 0
    daily_overload_sessions: int = 0
    instructor_building_changes: int = 0
    total_penalty: float = 0.0
    score: float = 0.0
    per_group_walking: Dict[str, float] = field(default_factory=dict)

    def as_row(self) -> Dict[str, float]:
        return {
            "cohort_walking_minutes": round(self.cohort_walking_minutes, 3),
            "cohort_gap_periods": self.cohort_gap_periods,
            "daily_overload_sessions": self.daily_overload_sessions,
            "instructor_building_changes": self.instructor_building_changes,
            "soft_penalty": round(self.total_penalty, 3),
            "quality_score": round(self.score, 2),
        }


def evaluate_quality(problem: TimetableProblem, solution: Dict[str, Assignment]) -> QualityReport:
    report = QualityReport()

    # ---- cohort-centred objectives -------------------------------------
    for group in problem.groups:
        placed: List[Tuple[int, str]] = []
        for session in problem.sessions:
            if group.code not in session.groups:
                continue
            value = solution.get(session.key)
            if value is None:
                continue
            placed.append((value.slot_index, problem.room_by_code[value.room_code].campus_location))
        placed.sort()

        by_day: Dict[str, List[Tuple[int, str]]] = {}
        for slot_index, location in placed:
            by_day.setdefault(problem.slot_by_index[slot_index].day, []).append((slot_index, location))

        profile = "accessible" if group.requires_accessible else "walking"
        walked = 0.0
        for day, entries in by_day.items():
            entries.sort()
            periods = [problem.slot_by_index[i].period_index for i, _ in entries]

            # Walking between back-to-back sessions.
            for (slot_a, loc_a), (slot_b, loc_b) in zip(entries, entries[1:]):
                pa = problem.slot_by_index[slot_a].period_index
                pb = problem.slot_by_index[slot_b].period_index
                if pb - pa == 1:
                    minutes = problem.walk_minutes(profile, loc_a, loc_b)
                    if minutes != float("inf"):
                        walked += minutes

            # Idle periods stranded between the first and last class of the day.
            if len(periods) >= 2:
                span = periods[-1] - periods[0] + 1
                report.cohort_gap_periods += span - len(periods)

            # Days that exceed the comfortable teaching load.
            if len(entries) > COMFORTABLE_DAILY_LOAD:
                report.daily_overload_sessions += len(entries) - COMFORTABLE_DAILY_LOAD

        # Stored unrounded so that the per-cohort figures sum exactly to the
        # total; rounding happens only when a row is exported.
        report.per_group_walking[group.code] = walked
        report.cohort_walking_minutes += walked

    # ---- instructor-centred objective ----------------------------------
    for instructor in problem.instructors:
        placed = []
        for session in problem.sessions:
            value = solution.get(session.key)
            if value is not None and value.instructor_code == instructor.code:
                placed.append((value.slot_index, problem.room_by_code[value.room_code].campus_location))
        placed.sort()
        for (slot_a, loc_a), (slot_b, loc_b) in zip(placed, placed[1:]):
            a = problem.slot_by_index[slot_a]
            b = problem.slot_by_index[slot_b]
            if a.day == b.day and b.period_index - a.period_index == 1 and loc_a != loc_b:
                report.instructor_building_changes += 1

    report.total_penalty = (
        WEIGHTS["cohort_walking"] * report.cohort_walking_minutes
        + WEIGHTS["cohort_gaps"] * report.cohort_gap_periods
        + WEIGHTS["daily_overload"] * report.daily_overload_sessions
        + WEIGHTS["instructor_moves"] * report.instructor_building_changes
    )
    # Bounded, monotone decreasing map from penalty to a 0-100 quality score.
    report.score = 100.0 / (1.0 + report.total_penalty / 40.0)
    return report
