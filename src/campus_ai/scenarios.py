"""Evaluation scenarios required by the Assignment 1 brief."""

from __future__ import annotations

from .models import Scenario, UserProfile


STUDENT = UserProfile("Student walking", "student", speed_mps=1.40)
WHEELCHAIR_STUDENT = UserProfile(
    "Wheelchair student", "student", speed_mps=1.05, requires_accessible=True
)
EMERGENCY_RESPONDER = UserProfile(
    "Emergency responder", "emergency", speed_mps=2.20, can_use_emergency_routes=True
)


SCENARIOS = [
    Scenario(
        name="S1 Standard Route",
        start="Main Gate",
        goal="Innovation Hub",
        profile=STUDENT,
        description=(
            "Normal daytime navigation for a student arriving at the main gate and "
            "travelling to the Innovation Hub."
        ),
        congestion={
            ("Central Plaza", "Central Library"): 1.15,
            ("Central Library", "Central Plaza"): 1.15,
        },
    ),
    Scenario(
        name="S2 Blocked and Restricted",
        start="Hostel A",
        goal="Robotics Lab",
        profile=STUDENT,
        description=(
            "A construction closure blocks two central links. The student must also "
            "respect staff-only Data Center routes."
        ),
        blocked_edges=frozenset({
            ("Central Plaza", "Engineering Block"),
            ("Engineering Block", "Central Plaza"),
            ("Digital Learning Center", "Innovation Hub"),
            ("Innovation Hub", "Digital Learning Center"),
        }),
        congestion={
            ("Central Plaza", "Lecture Hall A"): 1.55,
            ("Lecture Hall A", "Central Plaza"): 1.55,
            ("Engineering Block", "CS Department"): 1.25,
            ("CS Department", "Engineering Block"): 1.25,
        },
    ),
    Scenario(
        name="S3 Emergency Response",
        start="Stadium",
        goal="Security Center",
        profile=EMERGENCY_RESPONDER,
        description=(
            "A security incident requires rapid cross-campus response. The responder "
            "may use emergency-only lanes and secure facilities."
        ),
        congestion={
            ("Gymnasium", "Medical Center"): 1.80,
            ("Medical Center", "Gymnasium"): 1.80,
            ("Lake Walk", "Solar Garden"): 1.40,
            ("Solar Garden", "Lake Walk"): 1.40,
        },
    ),
    Scenario(
        name="S4 Accessible Navigation",
        start="South Gate",
        goal="Auditorium",
        profile=WHEELCHAIR_STUDENT,
        description=(
            "A wheelchair user needs a route to the Auditorium. Stair-only shortcuts "
            "are removed automatically by the transition model."
        ),
        blocked_edges=frozenset({
            ("Green Park", "Central Plaza"),
            ("Central Plaza", "Green Park"),
        }),
        congestion={
            ("Hostel A", "Green Park"): 1.20,
            ("Green Park", "Hostel A"): 1.20,
        },
    ),
]


def get_scenario(name: str) -> Scenario:
    for scenario in SCENARIOS:
        if scenario.name == name:
            return scenario
    raise KeyError(name)
