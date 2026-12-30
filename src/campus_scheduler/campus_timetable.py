"""The Smart University Campus teaching instance for Assignment 2.

Every room in this file is a real teaching space *inside a location that already
exists in the Assignment 1 campus graph*, which is what allows the scheduler to
reason about walking times between back-to-back classes.

Nothing here is a generic timetable benchmark: the room inventory, the
accessibility flags, the reserved slots and the departmental policies are all
consequences of modelling decisions made for this specific campus.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

from .models import (
    Course,
    Instructor,
    Room,
    Session,
    StudentGroup,
    TimetableProblem,
    build_time_slots,
    DAYS,
    PERIODS,
)

PERIODS_PER_DAY = len(PERIODS)


def slot(day: str, period: int) -> int:
    """Slot index for ``day`` and 1-based ``period``."""

    return DAYS.index(day) * PERIODS_PER_DAY + (period - 1)


def slots(day: str, *periods: int) -> frozenset:
    return frozenset(slot(day, p) for p in periods)


# ---------------------------------------------------------------------------
# Rooms.  ``campus_location`` values are Assignment 1 graph nodes.
# ---------------------------------------------------------------------------

ROOMS: List[Room] = [
    Room("AUD", "Auditorium", "Auditorium", 300, "lecture", True,
         # Convocation rehearsal blocks Wednesday afternoon; Friday assembly.
         slots("Wed", 4, 5) | slots("Fri", 1),
         "Ceremonial venue shared with campus events"),
    Room("LHA", "Lecture Hall A", "Lecture Hall A", 120, "lecture", True,
         frozenset(), "Main teaching hall, step-free from Central Plaza"),
    Room("LHB", "Lecture Hall B", "Lecture Hall B", 90, "lecture", True,
         frozenset(), "Served by the one-way crowd-flow corridor to the Plaza"),
    Room("ENG1", "Engineering E-101", "Engineering Block", 60, "classroom", True),
    Room("CS1", "CS C-201", "CS Department", 45, "classroom", True),
    Room("CS2", "CS C-202", "CS Department", 45, "classroom", True),
    Room("SCI1", "Science S-110", "Science Block", 70, "classroom", True),
    Room("BUS1", "Business B-105", "Business School", 80, "classroom", False,
         frozenset(),
         "Reached only by the terraced steps modelled in Assignment 1, so it is "
         "not step-free"),
    Room("HUM1", "Humanities H-102", "Humanities Block", 50, "classroom", True),
    Room("DLC1", "Digital Learning Studio", "Digital Learning Center", 40,
         "smart-classroom", True, frozenset(), "Instrumented smart-learning space"),
    Room("INV1", "Innovation Hub Studio", "Innovation Hub", 35, "project-studio", True),
    Room("SWL", "CS Software Lab C-105", "CS Department", 40, "lab-computing", True),
    Room("AIL", "AI Lab", "AI Lab", 30, "lab-ai", True),
    Room("ROB", "Robotics Lab", "Robotics Lab", 30, "lab-robotics", True),
    Room("CHM", "Chemistry Lab", "Chemistry Lab", 32, "lab-chemistry", True),
    Room("PHY", "Physics Lab", "Physics Lab", 36, "lab-physics", False,
         frozenset(),
         "On the science tower upper floor, reachable only by the stairs edge "
         "modelled in Assignment 1"),
]


# ---------------------------------------------------------------------------
# Student cohorts
# ---------------------------------------------------------------------------

GROUPS: List[StudentGroup] = [
    StudentGroup("CS1A", "BS Computer Science - Year 1 Section A", 32, False, 1),
    StudentGroup("CS1B", "BS Computer Science - Year 1 Section B", 30, True, 1),
    StudentGroup("CS3A", "BS Computer Science - Year 3", 28, False, 3),
    StudentGroup("AI2A", "BS Artificial Intelligence - Year 2", 24, False, 2),
    StudentGroup("EE2A", "BS Electrical Engineering - Year 2", 26, False, 2),
    StudentGroup("BBA1A", "BBA - Year 1", 38, False, 1),
]


# ---------------------------------------------------------------------------
# Courses
# ---------------------------------------------------------------------------

COURSES: List[Course] = [
    Course("CS-101", "Programming Fundamentals", "Computing", 2, 1, "lab-computing", ("CS1A", "CS1B")),
    Course("CS-220", "Data Structures", "Computing", 2, 1, "lab-computing", ("CS3A",)),
    Course("CS-370", "Artificial Intelligence", "Computing", 2, 1, "lab-ai", ("CS3A", "AI2A")),
    Course("AI-210", "Machine Learning", "Computing", 2, 1, "lab-ai", ("AI2A",)),
    Course("RB-240", "Robotic Systems", "Electrical", 2, 1, "lab-robotics", ("EE2A", "AI2A")),
    Course("EE-201", "Circuits and Signals", "Electrical", 2, 1, "lab-physics", ("EE2A",)),
    Course("PH-101", "Applied Physics", "Sciences", 2, 1, "lab-physics", ("CS1A", "EE2A")),
    Course("CH-101", "Chemistry for Engineers", "Sciences", 2, 1, "lab-chemistry", ("CS1B",)),
    Course("MT-102", "Linear Algebra", "Sciences", 2, 0, "", ("CS1A", "CS1B", "AI2A")),
    Course("HU-105", "Communication Skills", "Humanities", 2, 0, "", ("CS1A", "CS1B")),
    Course("HU-210", "Professional Ethics", "Humanities", 2, 0, "", ("CS3A", "EE2A")),
    Course("BA-110", "Principles of Management", "Business", 2, 0, "", ("BBA1A",)),
    Course("BA-215", "Business Analytics", "Business", 2, 1, "lab-computing", ("BBA1A",)),
]


# ---------------------------------------------------------------------------
# Faculty
# ---------------------------------------------------------------------------

INSTRUCTORS: List[Instructor] = [
    Instructor("F01", "Dr. Ayesha Siddiqui", "Computing", frozenset({"CS-101", "CS-220"}),
               slots("Wed", 1, 2), 8, "CS Department"),
    Instructor("F02", "Dr. Bilal Ahmed", "Computing", frozenset({"CS-370", "AI-210"}),
               slots("Mon", 1, 2), 8, "AI Lab"),
    Instructor("F03", "Dr. Hina Raza", "Computing", frozenset({"CS-101", "CS-220", "BA-215"}),
               frozenset(), 8, "CS Department"),
    Instructor("F04", "Dr. Kamran Tariq", "Electrical", frozenset({"RB-240", "EE-201"}),
               slots("Tue", 5) | slots("Wed", 5), 8, "Engineering Block"),
    Instructor("F05", "Dr. Nadia Farooq", "Electrical", frozenset({"EE-201", "RB-240"}),
               slots("Thu", 1, 2), 8, "Engineering Block"),
    Instructor("F06", "Dr. Owais Khan", "Sciences", frozenset({"PH-101"}),
               slots("Thu", 1, 2, 3, 4, 5), 8, "Science Block"),
    Instructor("F07", "Dr. Rabia Aslam", "Sciences", frozenset({"CH-101", "PH-101"}),
               slots("Mon", 5), 8, "Chemistry Lab"),
    Instructor("F08", "Dr. Sana Javed", "Sciences", frozenset({"MT-102"}),
               slots("Fri", 4, 5), 8, "Science Block"),
    Instructor("F09", "Mr. Talha Iqbal", "Humanities", frozenset({"HU-105", "HU-210"}),
               slots("Wed", 4, 5), 8, "Humanities Block"),
    Instructor("F10", "Dr. Usman Sheikh", "Business", frozenset({"BA-110", "BA-215"}),
               slots("Mon", 1) | slots("Tue", 1), 8, "Business School"),
    Instructor("F11", "Dr. Zoya Malik", "Computing", frozenset({"CS-370", "AI-210", "MT-102"}),
               slots("Fri", 1, 2), 8, "Innovation Hub"),
]


#: Campus-wide protected slot: the Friday congregation break.
BLOCKED_SLOTS = slots("Fri", 3)

POLICY_NOTES: Tuple[str, ...] = (
    "POL-1  Year-1 cohorts are never timetabled in the final period of a day.",
    "POL-2  Laboratory sessions never occupy period 1; technicians prepare and "
    "safety-check equipment during that period.",
    "POL-3  Capstone-tagged courses are confined to afternoon periods so that "
    "industry mentors can attend.",
    "POL-4  Friday period 3 is a campus-wide congregation break and carries no "
    "teaching.",
)


# ---------------------------------------------------------------------------
# Session expansion: courses -> CSP variables
# ---------------------------------------------------------------------------


def expand_sessions(courses: Sequence[Course], groups: Sequence[StudentGroup]) -> List[Session]:
    """Turn course requirements into CSP variables.

    Lectures are delivered to all registered cohorts together, so one lecture
    session covers every group.  Laboratories are capacity-bound and are
    therefore *sectioned per cohort*: each registered group gets its own lab
    session, which is how the campus actually runs practical work.
    """

    by_code: Dict[str, StudentGroup] = {g.code: g for g in groups}
    sessions: List[Session] = []
    for course in courses:
        enrollment = sum(by_code[g].size for g in course.groups)
        accessible = any(by_code[g].requires_accessible for g in course.groups)
        for occurrence in range(1, course.lecture_sessions + 1):
            sessions.append(Session(
                key=f"{course.code}-L{occurrence}",
                course_code=course.code,
                kind="lecture",
                occurrence=occurrence,
                groups=course.groups,
                required_room_type="lecture",
                enrollment=enrollment,
                requires_accessible=accessible,
            ))
        for occurrence in range(1, course.lab_sessions + 1):
            for group_code in course.groups:
                group = by_code[group_code]
                sessions.append(Session(
                    key=f"{course.code}-B{occurrence}-{group_code}",
                    course_code=course.code,
                    kind="lab",
                    occurrence=occurrence,
                    groups=(group_code,),
                    required_room_type=course.lab_type,
                    enrollment=group.size,
                    requires_accessible=group.requires_accessible,
                ))
    return sessions


def build_problem(
    *,
    name: str = "Full campus timetable",
    description: str = "Complete weekly timetable for the Smart University Campus.",
    courses: Sequence[Course] = None,
    rooms: Sequence[Room] = None,
    instructors: Sequence[Instructor] = None,
    groups: Sequence[StudentGroup] = None,
    days: Sequence[str] = DAYS,
    periods: Sequence[Tuple[str, str]] = PERIODS,
    blocked_slots=None,
    walking_matrices: Dict = None,
    enabled=None,
) -> TimetableProblem:
    """Assemble a :class:`TimetableProblem`, loading Assignment 1 walking times."""

    from .campus_link import load_walking_matrices

    courses = list(COURSES if courses is None else courses)
    rooms = list(ROOMS if rooms is None else rooms)
    instructors = list(INSTRUCTORS if instructors is None else instructors)
    groups = list(GROUPS if groups is None else groups)
    blocked = BLOCKED_SLOTS if blocked_slots is None else blocked_slots

    # Keep only cohorts and rooms that the reduced instance actually needs.
    used_groups = {code for course in courses for code in course.groups}
    groups = [g for g in groups if g.code in used_groups] or groups

    time_slots = build_time_slots(days, periods)
    valid = {s.index for s in time_slots}
    blocked = frozenset(i for i in blocked if i in valid)
    rooms = [
        Room(r.code, r.name, r.campus_location, r.capacity, r.room_type, r.accessible,
             frozenset(i for i in r.reserved_slots if i in valid), r.note)
        for r in rooms
    ]
    instructors = [
        Instructor(i.code, i.name, i.department, i.qualified_courses,
                   frozenset(s for s in i.unavailable_slots if s in valid),
                   i.max_sessions, i.office_location)
        for i in instructors
    ]

    sessions = expand_sessions(courses, groups)

    if walking_matrices is None:
        walking_matrices, _ = load_walking_matrices({r.campus_location for r in rooms})

    kwargs = {}
    if enabled is not None:
        kwargs["enabled"] = frozenset(enabled)

    return TimetableProblem(
        name=name,
        description=description,
        slots=time_slots,
        rooms=rooms,
        instructors=instructors,
        groups=groups,
        courses=courses,
        sessions=sessions,
        walking_minutes=walking_matrices,
        blocked_slots=blocked,
        policy_notes=POLICY_NOTES,
        **kwargs,
    )
