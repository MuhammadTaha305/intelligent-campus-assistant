"""Original Smart University Campus map used by Assignment 1.

The environment is fictional and contains 41 locations. It deliberately mixes
academic, administrative, residential, medical, transport, recreation, and
smart-infrastructure facilities.
"""

from __future__ import annotations

from typing import List

from .models import CampusGraph, Connection, Location


STAFF_ROLES = frozenset({"staff", "security", "emergency"})
LAB_ROLES = frozenset({"student", "staff", "security", "emergency"})
EMERGENCY_ROLES = frozenset({"security", "emergency"})


LOCATIONS = [
    Location("Main Gate", 100, 400, "West", "gate"),
    Location("North Gate", 500, 850, "North", "gate"),
    Location("South Gate", 500, 50, "South", "gate"),
    Location("Visitor Parking", 180, 360, "West", "parking"),
    Location("Staff Parking", 820, 380, "East", "parking"),
    Location("Bus Terminal", 120, 500, "West", "transport"),
    Location("Shuttle Depot", 900, 500, "East", "transport", STAFF_ROLES),
    Location("Administration Building", 300, 500, "West-Central", "administration"),
    Location("Admissions Office", 260, 560, "West-Central", "administration"),
    Location("Finance Office", 340, 560, "West-Central", "administration"),
    Location("Security Center", 220, 430, "West", "security", EMERGENCY_ROLES),
    Location("Data Center", 750, 580, "East", "smart-infrastructure", STAFF_ROLES),
    Location("Engineering Block", 520, 620, "Academic Core", "academic"),
    Location("CS Department", 600, 650, "Academic Core", "academic"),
    Location("AI Lab", 660, 700, "Academic Core", "laboratory", LAB_ROLES),
    Location("Robotics Lab", 720, 680, "Academic Core", "laboratory", LAB_ROLES),
    Location("Science Block", 480, 720, "North Academic", "academic"),
    Location("Chemistry Lab", 410, 760, "North Academic", "laboratory", LAB_ROLES),
    Location("Physics Lab", 520, 800, "North Academic", "laboratory", LAB_ROLES),
    Location("Business School", 350, 650, "North-West Academic", "academic"),
    Location("Humanities Block", 280, 700, "North-West Academic", "academic"),
    Location("Lecture Hall A", 430, 600, "Academic Core", "teaching"),
    Location("Lecture Hall B", 470, 550, "Academic Core", "teaching"),
    Location("Auditorium", 380, 430, "Central", "event"),
    Location("Central Library", 500, 470, "Central", "student-service"),
    Location("Digital Learning Center", 570, 480, "Central-East", "smart-learning"),
    Location("Innovation Hub", 650, 520, "Central-East", "innovation"),
    Location("Student Center", 460, 380, "Central", "student-service"),
    Location("Cafeteria", 550, 360, "Central-South", "food"),
    Location("Medical Center", 620, 300, "South-East", "medical"),
    Location("Counseling Center", 520, 300, "South-Central", "medical"),
    Location("Hostel A", 300, 220, "South-West", "residential"),
    Location("Hostel B", 420, 170, "South", "residential"),
    Location("Faculty Residence", 700, 180, "South-East", "residential"),
    Location("Sports Complex", 800, 250, "South-East", "recreation"),
    Location("Gymnasium", 760, 320, "South-East", "recreation"),
    Location("Stadium", 900, 230, "South-East", "recreation"),
    Location("Central Plaza", 480, 500, "Central", "open-space"),
    Location("Green Park", 380, 320, "South-Central", "open-space"),
    Location("Solar Garden", 650, 420, "East-Central", "sustainability"),
    Location("Lake Walk", 720, 400, "East-Central", "open-space"),
]


def _two_way(
    a: str,
    b: str,
    distance: float,
    *,
    mode: str = "walkway",
    time_factor: float = 1.0,
    accessible: bool = True,
    required_roles=frozenset(),
    emergency_only: bool = False,
    label: str = "",
) -> List[Connection]:
    kwargs = dict(
        distance_m=distance,
        mode=mode,
        time_factor=time_factor,
        accessible=accessible,
        required_roles=required_roles,
        emergency_only=emergency_only,
        label=label,
    )
    return [Connection(a, b, **kwargs), Connection(b, a, **kwargs)]


def build_connections() -> List[Connection]:
    edges: List[Connection] = []
    add = edges.extend

    # West entrance and administration zone.
    add(_two_way("Main Gate", "Visitor Parking", 90, label="entry walkway"))
    add(_two_way("Main Gate", "Security Center", 135, required_roles=EMERGENCY_ROLES, label="secure gate lane"))
    add(_two_way("Main Gate", "Bus Terminal", 125, label="arrival promenade"))
    # One-way arrival ramp models controlled traffic flow.
    edges.append(Connection("Visitor Parking", "Administration Building", 155, "ramp", 1.05, True, label="one-way arrival ramp"))
    add(_two_way("Visitor Parking", "Security Center", 85, required_roles=EMERGENCY_ROLES, label="security access"))
    add(_two_way("Bus Terminal", "Admissions Office", 175, label="visitor path"))
    add(_two_way("Bus Terminal", "Administration Building", 190, label="administration path"))
    add(_two_way("Administration Building", "Admissions Office", 75, mode="indoor", time_factor=1.05))
    add(_two_way("Administration Building", "Finance Office", 80, mode="indoor", time_factor=1.05))
    add(_two_way("Administration Building", "Auditorium", 135, label="ceremonial walk"))
    add(_two_way("Administration Building", "Central Plaza", 185, label="central avenue"))
    add(_two_way("Security Center", "Auditorium", 165, required_roles=EMERGENCY_ROLES, label="patrol route"))
    add(_two_way("Security Center", "Hostel A", 225, required_roles=EMERGENCY_ROLES, label="patrol route"))

    # North academic zone.
    add(_two_way("Admissions Office", "Business School", 135))
    add(_two_way("Finance Office", "Lecture Hall A", 120))
    add(_two_way("Business School", "Humanities Block", 95))
    add(_two_way("Business School", "Lecture Hall A", 105, accessible=False, mode="stairs", time_factor=1.08, label="terraced steps"))
    add(_two_way("Business School", "Science Block", 155))
    add(_two_way("Humanities Block", "North Gate", 275))
    add(_two_way("Humanities Block", "Science Block", 205))
    add(_two_way("Science Block", "Chemistry Lab", 90))
    add(_two_way("Science Block", "Physics Lab", 95, accessible=False, mode="stairs", time_factor=1.05, label="science tower stairs"))
    add(_two_way("Science Block", "Engineering Block", 130))
    add(_two_way("Science Block", "Lecture Hall A", 140))
    add(_two_way("Chemistry Lab", "North Gate", 130))
    add(_two_way("Physics Lab", "North Gate", 80))
    add(_two_way("Physics Lab", "AI Lab", 160))

    # Engineering and smart-learning zone.
    add(_two_way("Engineering Block", "CS Department", 95, mode="covered walkway"))
    add(_two_way("Engineering Block", "Lecture Hall A", 100))
    add(_two_way("Engineering Block", "Lecture Hall B", 85))
    add(_two_way("Engineering Block", "Innovation Hub", 150, mode="smart walkway"))
    add(_two_way("CS Department", "AI Lab", 95, mode="indoor", time_factor=1.04))
    add(_two_way("CS Department", "Robotics Lab", 140, mode="covered walkway"))
    add(_two_way("CS Department", "Digital Learning Center", 170))
    # Peak-hour one-way lab corridor: AI Lab -> Robotics Lab only.
    edges.append(Connection("AI Lab", "Robotics Lab", 80, "indoor", 1.03, True, LAB_ROLES, label="one-way smart lab corridor"))
    add(_two_way("Robotics Lab", "Data Center", 130, required_roles=STAFF_ROLES, mode="secure walkway"))
    add(_two_way("Data Center", "Innovation Hub", 140, required_roles=STAFF_ROLES, mode="secure walkway"))
    add(_two_way("Data Center", "Shuttle Depot", 180, required_roles=STAFF_ROLES, mode="service road", time_factor=1.10))

    # Central teaching and services.
    add(_two_way("Lecture Hall A", "Lecture Hall B", 75))
    add(_two_way("Lecture Hall A", "Central Plaza", 90))
    # Hall B has a one-way outward crowd-flow corridor to the plaza.
    edges.append(Connection("Lecture Hall B", "Central Plaza", 70, "moving walkway", 1.00, True, label="one-way crowd-flow corridor"))
    add(_two_way("Lecture Hall B", "Central Library", 80))
    add(_two_way("Auditorium", "Central Plaza", 130, mode="ramp", time_factor=1.05))
    add(_two_way("Auditorium", "Student Center", 110))
    add(_two_way("Auditorium", "Green Park", 125, accessible=False, mode="stairs", time_factor=1.10, label="garden steps"))
    add(_two_way("Central Plaza", "Central Library", 45, mode="smart walkway"))
    add(_two_way("Central Plaza", "Student Center", 120))
    add(_two_way("Central Plaza", "Digital Learning Center", 95, mode="smart walkway"))
    add(_two_way("Central Plaza", "Engineering Block", 150))
    add(_two_way("Central Plaza", "Green Park", 180))
    add(_two_way("Central Library", "Digital Learning Center", 75, mode="covered walkway"))
    add(_two_way("Central Library", "Student Center", 115))
    add(_two_way("Central Library", "Cafeteria", 130))
    add(_two_way("Digital Learning Center", "Innovation Hub", 100, mode="smart walkway"))
    add(_two_way("Digital Learning Center", "Solar Garden", 100))
    add(_two_way("Innovation Hub", "Solar Garden", 100, mode="smart walkway"))

    # South residential and wellbeing zone.
    add(_two_way("Student Center", "Cafeteria", 100))
    add(_two_way("Student Center", "Counseling Center", 105))
    # Green Park -> Student Center is a one-way micromobility route.
    edges.append(Connection("Green Park", "Student Center", 100, "cycle-walk lane", 1.00, True, label="one-way micromobility lane"))
    add(_two_way("Cafeteria", "Medical Center", 105))
    add(_two_way("Cafeteria", "Counseling Center", 90))
    add(_two_way("Cafeteria", "Solar Garden", 95))
    add(_two_way("Medical Center", "Counseling Center", 100))
    add(_two_way("Medical Center", "Gymnasium", 125))
    add(_two_way("Medical Center", "Faculty Residence", 180))
    add(_two_way("Counseling Center", "Hostel B", 170))
    add(_two_way("Counseling Center", "Green Park", 140))
    add(_two_way("Hostel A", "Hostel B", 150))
    add(_two_way("Hostel A", "Green Park", 140, mode="ramp", time_factor=1.08))
    add(_two_way("Hostel A", "South Gate", 270))
    add(_two_way("Hostel B", "South Gate", 180))
    add(_two_way("Hostel B", "Faculty Residence", 280))
    add(_two_way("Green Park", "South Gate", 205))

    # East recreation, sustainability, and infrastructure zone.
    add(_two_way("Faculty Residence", "Sports Complex", 150))
    add(_two_way("Faculty Residence", "South Gate", 250))
    add(_two_way("Sports Complex", "Gymnasium", 90))
    add(_two_way("Sports Complex", "Stadium", 120))
    add(_two_way("Sports Complex", "Lake Walk", 140))
    add(_two_way("Gymnasium", "Stadium", 150))
    add(_two_way("Gymnasium", "Lake Walk", 90))
    add(_two_way("Stadium", "Shuttle Depot", 300, required_roles=STAFF_ROLES, mode="service road", time_factor=1.12))
    add(_two_way("Solar Garden", "Lake Walk", 80))
    add(_two_way("Solar Garden", "Staff Parking", 190))
    add(_two_way("Lake Walk", "Staff Parking", 120))
    add(_two_way("Lake Walk", "Shuttle Depot", 200, required_roles=STAFF_ROLES))
    add(_two_way("Staff Parking", "Shuttle Depot", 140, required_roles=STAFF_ROLES, mode="service road"))
    # One-way staff service lane toward the Data Center.
    edges.append(Connection("Staff Parking", "Data Center", 220, "service road", 1.08, True, STAFF_ROLES, label="one-way staff service lane"))

    # Emergency-only response corridors. These are ignored for ordinary users.
    add(_two_way("Sports Complex", "Medical Center", 175, mode="emergency lane", time_factor=1.00, required_roles=EMERGENCY_ROLES, emergency_only=True, label="emergency cart lane"))
    add(_two_way("Stadium", "Medical Center", 225, mode="emergency lane", time_factor=1.00, required_roles=EMERGENCY_ROLES, emergency_only=True, label="stadium emergency lane"))
    add(_two_way("Medical Center", "Security Center", 350, mode="emergency lane", time_factor=1.00, required_roles=EMERGENCY_ROLES, emergency_only=True, label="cross-campus response lane"))
    add(_two_way("Data Center", "Security Center", 430, mode="secure tunnel", time_factor=1.05, required_roles=EMERGENCY_ROLES, emergency_only=True, label="secure emergency tunnel"))

    return edges


def build_campus_graph() -> CampusGraph:
    return CampusGraph(LOCATIONS, build_connections())
