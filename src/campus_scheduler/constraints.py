"""Constraint catalogue for the Smart University Campus timetable CSP.

The problem is a *binary* CSP with one global cardinality constraint:

Unary constraints (applied once, as domain filters)
    U1  Room type suitability          U5  Instructor availability
    U2  Room capacity                  U6  Room reservations
    U3  Accessibility of the room      U7  Campus-wide blocked slots
    U4  Instructor qualification       U8  Departmental scheduling policies

Binary constraints (the arcs that AC-3 propagates over)
    B1  Room clash          two sessions cannot share a room in one slot
    B2  Instructor clash    an instructor cannot teach two sessions at once
    B3  Cohort clash        a student group cannot attend two sessions at once
    B4  Campus transition   a cohort must be able to walk between consecutive
                            rooms within the real gap between the two periods,
                            using Assignment 1 walking times
    B5  Weekly spread       two sessions of one course fall on different days
    B6  Teaching continuity all lectures of a course share one instructor
    B7  Lab ordering        a laboratory follows its course's first lecture

Global constraint (enforced incrementally during search, not by AC-3)
    G1  Instructor workload ceiling
"""

from __future__ import annotations

from typing import Dict, List, Set, Tuple

from .models import Assignment, Session, TimetableProblem

# ---------------------------------------------------------------------------
# U1: which physical room types can host which kind of session
# ---------------------------------------------------------------------------

ROOM_TYPE_SUPPORT: Dict[str, Set[str]] = {
    "lecture": {"lecture", "classroom", "smart-classroom"},
    "seminar": {"classroom", "smart-classroom", "project-studio"},
    "lab-computing": {"lab-computing"},
    "lab-ai": {"lab-ai"},
    "lab-robotics": {"lab-robotics"},
    "lab-chemistry": {"lab-chemistry"},
    "lab-physics": {"lab-physics"},
}


def room_supports(room_type: str, required: str) -> bool:
    return room_type in ROOM_TYPE_SUPPORT.get(required, set())


# ---------------------------------------------------------------------------
# Departmental scheduling policies (U8)
# ---------------------------------------------------------------------------


def policy_allows(problem: TimetableProblem, session: Session, slot_index: int) -> bool:
    """Departmental rules that restrict *when* a session may be placed."""

    slot = problem.slot_by_index[slot_index]

    # POL-1  First-year cohorts are protected from the final period of the day.
    if any(problem.group_by_code[g].year == 1 for g in session.groups):
        last_period = max(s.period_index for s in problem.slots)
        if slot.period_index == last_period:
            return False

    # POL-2  Laboratories never occupy the first period: technicians need the
    #        opening period to prepare and safety-check equipment.
    if session.kind == "lab" and slot.period_index == 0:
        return False

    # POL-3  Courses tagged "capstone" are confined to afternoon periods so that
    #        industry mentors can attend.
    course = problem.course_by_code[session.course_code]
    if "capstone" in course.policy_tags and slot.period_index < 3:
        return False

    return True


# ---------------------------------------------------------------------------
# Unary consistency
# ---------------------------------------------------------------------------


def unary_consistent(problem: TimetableProblem, session: Session, value: Assignment) -> bool:
    room = problem.room_by_code[value.room_code]
    instructor = problem.instructor_by_code[value.instructor_code]
    slot_index = value.slot_index

    # U7  campus-wide blocked slot (e.g. the Friday congregation break)
    if slot_index in problem.blocked_slots:
        return False
    # U1  room type suitability
    if not room_supports(room.room_type, session.required_room_type):
        return False
    # U2  room capacity
    if room.capacity < session.enrollment:
        return False
    # U3  accessibility
    if "accessibility" in problem.enabled and session.requires_accessible and not room.accessible:
        return False
    # U6  room reservation
    if slot_index in room.reserved_slots:
        return False
    # U4  instructor qualification
    if session.course_code not in instructor.qualified_courses:
        return False
    # U5  instructor availability
    if slot_index in instructor.unavailable_slots:
        return False
    # U8  departmental policy
    if "policy" in problem.enabled and not policy_allows(problem, session, slot_index):
        return False
    return True


# ---------------------------------------------------------------------------
# Relationship between two sessions, precomputed once
# ---------------------------------------------------------------------------


class SessionRelation:
    """Cached description of which binary constraints link two sessions."""

    __slots__ = ("shared_groups", "same_course", "both_lectures", "lab_after", "accessible")

    def __init__(
        self,
        shared_groups: Tuple[str, ...],
        same_course: bool,
        both_lectures: bool,
        lab_after: bool,
        accessible: bool,
    ) -> None:
        self.shared_groups = shared_groups
        self.same_course = same_course
        self.both_lectures = both_lectures
        self.lab_after = lab_after
        self.accessible = accessible


def build_relations(problem: TimetableProblem) -> Dict[Tuple[str, str], SessionRelation]:
    """Precompute, once, which binary constraints link each pair of sessions.

    Note that B5/B6/B7 are scoped to pairs that both belong to the same course
    *and* share a cohort.  Two laboratory sections of one course serve different
    cohorts, so they are free to run on the same day in different rooms.
    """

    relations: Dict[Tuple[str, str], SessionRelation] = {}
    sessions = problem.sessions
    for i, a in enumerate(sessions):
        for b in sessions[i + 1:]:
            shared = tuple(sorted(set(a.groups) & set(b.groups)))
            same_course = a.course_code == b.course_code and bool(shared)
            both_lectures = same_course and a.kind == "lecture" and b.kind == "lecture"
            # B7: the lab of a course must follow that course's first lecture.
            lab_after = same_course and {a.kind, b.kind} == {"lecture", "lab"} and (
                (a.kind == "lecture" and a.occurrence == 1)
                or (b.kind == "lecture" and b.occurrence == 1)
            )
            accessible = any(problem.group_by_code[g].requires_accessible for g in shared)
            relation = SessionRelation(shared, same_course, both_lectures, lab_after, accessible)
            relations[(a.key, b.key)] = relation
            relations[(b.key, a.key)] = relation
    return relations


# ---------------------------------------------------------------------------
# B4: how much time a cohort actually has to move between two periods
# ---------------------------------------------------------------------------


def transition_minutes(problem: TimetableProblem, slot_a: int, slot_b: int) -> float:
    """Minutes available between the end of ``slot_a`` and the start of ``slot_b``.

    Returns ``inf`` when the two slots are not on the same day or are not
    back-to-back, in which case the walking constraint does not apply.
    """

    a = problem.slot_by_index[slot_a]
    b = problem.slot_by_index[slot_b]
    if a.day != b.day:
        return float("inf")
    first, second = (a, b) if a.period_index < b.period_index else (b, a)
    if second.period_index - first.period_index != 1:
        return float("inf")
    end_first = _minutes(first.label.split("-")[1])
    start_second = _minutes(second.label.split("-")[0])
    return float(start_second - end_first)


def _minutes(hhmm: str) -> int:
    hours, minutes = hhmm.split(":")
    return int(hours) * 60 + int(minutes)


# ---------------------------------------------------------------------------
# Binary consistency
# ---------------------------------------------------------------------------


def binary_consistent(
    problem: TimetableProblem,
    relation: SessionRelation,
    a: Session,
    va: Assignment,
    b: Session,
    vb: Assignment,
) -> bool:
    """True when the pair of assignments violates no binary constraint."""

    same_slot = va.slot_index == vb.slot_index

    # B1  two sessions cannot occupy the same room at the same time
    if same_slot and va.room_code == vb.room_code:
        return False
    # B2  an instructor cannot be in two places at once
    if same_slot and va.instructor_code == vb.instructor_code:
        return False

    enabled = problem.enabled

    if relation.shared_groups:
        # B3  a cohort cannot attend two sessions simultaneously
        if same_slot:
            return False
        # B4  the cohort must be able to walk between consecutive rooms
        if "walking" in enabled:
            available = transition_minutes(problem, va.slot_index, vb.slot_index)
            if available != float("inf"):
                accessible = relation.accessible and "accessibility" in enabled
                profile = "accessible" if accessible else "walking"
                source = problem.room_by_code[va.room_code].campus_location
                target = problem.room_by_code[vb.room_code].campus_location
                if va.slot_index > vb.slot_index:
                    source, target = target, source
                if problem.walk_minutes(profile, source, target) > available:
                    return False

    if relation.same_course:
        # B5  sessions of one course are spread across different days
        if "spread" in enabled:
            if problem.slot_by_index[va.slot_index].day == problem.slot_by_index[vb.slot_index].day:
                return False
        # B6  every lecture of a course is delivered by the same instructor
        if "continuity" in enabled and relation.both_lectures:
            if va.instructor_code != vb.instructor_code:
                return False
        # B7  the laboratory follows the course's first lecture
        if "lab_order" in enabled and relation.lab_after:
            lecture_slot = va.slot_index if a.kind == "lecture" else vb.slot_index
            lab_slot = vb.slot_index if a.kind == "lecture" else va.slot_index
            if lab_slot <= lecture_slot:
                return False

    return True


# ---------------------------------------------------------------------------
# G1: global instructor workload
# ---------------------------------------------------------------------------


def workload_ok(
    problem: TimetableProblem, assignment: Dict[str, Assignment], candidate: Assignment
) -> bool:
    if "workload" not in problem.enabled:
        return True
    instructor = problem.instructor_by_code[candidate.instructor_code]
    used = sum(1 for value in assignment.values() if value.instructor_code == candidate.instructor_code)
    return used + 1 <= instructor.max_sessions


# ---------------------------------------------------------------------------
# Independent verification of a complete solution
# ---------------------------------------------------------------------------


def violations(problem: TimetableProblem, solution: Dict[str, Assignment]) -> List[str]:
    """Re-check a finished timetable from scratch.

    Deliberately written independently of the solver so that it can be used as
    an external oracle in the test-suite and evaluation.
    """

    problems: List[str] = []
    sessions = problem.sessions

    for session in sessions:
        value = solution.get(session.key)
        if value is None:
            problems.append(f"{session.key}: unassigned")
            continue
        if not unary_consistent(problem, session, value):
            problems.append(f"{session.key}: unary constraint violated")

    relations = build_relations(problem)
    for i, a in enumerate(sessions):
        for b in sessions[i + 1:]:
            va, vb = solution.get(a.key), solution.get(b.key)
            if va is None or vb is None:
                continue
            if not binary_consistent(problem, relations[(a.key, b.key)], a, va, b, vb):
                problems.append(f"{a.key} <-> {b.key}: binary constraint violated")

    if "workload" in problem.enabled:
        counts: Dict[str, int] = {}
        for value in solution.values():
            counts[value.instructor_code] = counts.get(value.instructor_code, 0) + 1
        for code, count in counts.items():
            limit = problem.instructor_by_code[code].max_sessions
            if count > limit:
                problems.append(f"{code}: workload {count} exceeds ceiling {limit}")

    return problems
