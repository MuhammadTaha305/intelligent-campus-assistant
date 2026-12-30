"""Core data structures for the Smart University Campus timetable CSP.

The timetabling problem is modelled as a Constraint Satisfaction Problem in
which every *teaching session* is a variable and every value is a composite
assignment of (time slot, room, instructor).  The entities below are all
derived from the Smart University Campus ecosystem created in Assignment 1:
rooms are physical Assignment 1 locations, and inter-room transition costs are
taken from the Assignment 1 navigation engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Calendar
# ---------------------------------------------------------------------------

DAYS: Tuple[str, ...] = ("Mon", "Tue", "Wed", "Thu", "Fri")

#: Teaching periods.  Each period lasts 80 minutes and consecutive periods are
#: separated by only a 5 minute changeover.  That tight changeover is what makes
#: campus geography a real scheduling constraint: 12% of room pairs are more
#: than 5 walking minutes apart for an ambulant student, rising to 46% for a
#: wheelchair user restricted to step-free routes.  The long midday gap between
#: P3 and P4 is the lunch break and imposes no walking constraint.
PERIODS: Tuple[Tuple[str, str], ...] = (
    ("P1", "08:30-09:50"),
    ("P2", "09:55-11:15"),
    ("P3", "11:20-12:40"),
    ("P4", "14:00-15:20"),
    ("P5", "15:25-16:45"),
)

#: Standard changeover between two back-to-back periods, in minutes.
CHANGEOVER_MINUTES: float = 5.0


@dataclass(frozen=True, order=True)
class TimeSlot:
    """A single teaching period on a single day."""

    index: int
    day: str
    period: str
    label: str

    @property
    def day_index(self) -> int:
        return DAYS.index(self.day)

    @property
    def period_index(self) -> int:
        return int(self.period[1:]) - 1

    def is_adjacent_to(self, other: "TimeSlot") -> bool:
        """True when ``other`` is the next period on the same day."""

        return self.day == other.day and abs(self.period_index - other.period_index) == 1

    def __str__(self) -> str:  # pragma: no cover - display helper
        return f"{self.day} {self.label}"


def build_time_slots(days: Sequence[str] = DAYS, periods: Sequence[Tuple[str, str]] = PERIODS) -> List[TimeSlot]:
    slots: List[TimeSlot] = []
    index = 0
    for day in days:
        for period, label in periods:
            slots.append(TimeSlot(index, day, period, label))
            index += 1
    return slots


# ---------------------------------------------------------------------------
# Campus resources
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Room:
    """A teachable space located at an Assignment 1 campus location.

    ``campus_location`` must be the exact node name used by the Assignment 1
    navigation graph so that walking times can be looked up directly.
    """

    code: str
    name: str
    campus_location: str
    capacity: int
    room_type: str
    accessible: bool = True
    #: Slot indices during which the room cannot be timetabled (events, etc.).
    reserved_slots: FrozenSet[int] = frozenset()
    note: str = ""


@dataclass(frozen=True)
class Instructor:
    """A faculty member with qualifications, availability and workload limits."""

    code: str
    name: str
    department: str
    qualified_courses: FrozenSet[str]
    #: Slot indices during which the instructor cannot teach.
    unavailable_slots: FrozenSet[int] = frozenset()
    max_sessions: int = 8
    #: Home building, used for the instructor travel soft objective.
    office_location: str = "Administration Building"


@dataclass(frozen=True)
class StudentGroup:
    """A cohort that attends every session of every course it registers."""

    code: str
    name: str
    size: int
    #: True when at least one registered student needs step-free routing.
    requires_accessible: bool = False
    year: int = 1


@dataclass(frozen=True)
class Course:
    """A course offering owned by a department."""

    code: str
    title: str
    department: str
    #: Number of lecture sessions required per week.
    lecture_sessions: int = 2
    #: Number of laboratory sessions required per week.
    lab_sessions: int = 0
    #: Room type required for laboratory sessions (``""`` when no lab).
    lab_type: str = ""
    #: Student groups registered for this course.
    groups: Tuple[str, ...] = ()
    #: Policy tag consumed by departmental scheduling rules.
    policy_tags: FrozenSet[str] = frozenset()


@dataclass(frozen=True)
class Session:
    """A CSP variable: one concrete class meeting that must be timetabled."""

    key: str
    course_code: str
    kind: str  # "lecture" or "lab"
    occurrence: int
    groups: Tuple[str, ...]
    required_room_type: str
    enrollment: int
    requires_accessible: bool

    def __str__(self) -> str:  # pragma: no cover - display helper
        return self.key


#: A CSP value: the composite decision taken for one session.
@dataclass(frozen=True, order=True)
class Assignment:
    slot_index: int
    room_code: str
    instructor_code: str


@dataclass
class TimetableProblem:
    """A complete, self-describing timetabling instance."""

    name: str
    description: str
    slots: List[TimeSlot]
    rooms: List[Room]
    instructors: List[Instructor]
    groups: List[StudentGroup]
    courses: List[Course]
    sessions: List[Session]
    #: ``walking_minutes[profile][(loc_a, loc_b)]`` from the Assignment 1 engine.
    walking_minutes: Dict[str, Dict[Tuple[str, str], float]] = field(default_factory=dict)
    #: Campus-wide reserved slot indices (e.g. the Friday congregation break).
    blocked_slots: FrozenSet[int] = frozenset()
    policy_notes: Tuple[str, ...] = ()
    #: Which optional constraints are switched on.  Used by the evaluation to
    #: vary the *number of constraints* while holding everything else fixed.
    enabled: FrozenSet[str] = frozenset({
        "walking", "accessibility", "policy", "spread", "continuity", "lab_order", "workload",
    })

    def __post_init__(self) -> None:
        self.room_by_code = {room.code: room for room in self.rooms}
        self.instructor_by_code = {i.code: i for i in self.instructors}
        self.group_by_code = {g.code: g for g in self.groups}
        self.course_by_code = {c.code: c for c in self.courses}
        self.session_by_key = {s.key: s for s in self.sessions}
        self.slot_by_index = {s.index: s for s in self.slots}

    # -- convenience ------------------------------------------------------
    def group_size(self, codes: Sequence[str]) -> int:
        return sum(self.group_by_code[code].size for code in codes)

    def walk_minutes(self, profile: str, source: str, target: str) -> float:
        if source == target:
            return 0.0
        table = self.walking_minutes.get(profile, {})
        return table.get((source, target), float("inf"))


@dataclass
class SolveStats:
    """Instrumentation captured during a solve."""

    config: str
    instance: str
    solved: bool = False
    timed_out: bool = False
    #: Which budget stopped the run: "nodes", "time" or "" when it finished.
    #: Node-censored runs are exactly reproducible; time-censored runs are not.
    budget_hit: str = ""
    nodes_explored: int = 0
    assignments_tried: int = 0
    #: Times a value was undone after being placed (thrashing indicator).
    value_retractions: int = 0
    #: Times a variable exhausted every value and control returned to its parent.
    backtracks: int = 0
    constraint_checks: int = 0
    values_pruned: int = 0
    ac3_revisions: int = 0
    ac3_prunes: int = 0
    runtime_ms: float = 0.0
    peak_memory_kb: float = 0.0
    hard_violations: int = -1
    soft_penalty: float = float("nan")
    quality_score: float = float("nan")
    solution: Optional[Dict[str, Assignment]] = None
