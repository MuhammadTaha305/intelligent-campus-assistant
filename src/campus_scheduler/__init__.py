"""Smart University Campus - Assignment 2 Smart Scheduler AI (CSP track)."""

from .campus_timetable import build_problem
from .csp import TimetableCSP
from .solver import CONFIGURATIONS, SolverConfig, ac3, solve

__all__ = [
    "build_problem",
    "TimetableCSP",
    "SolverConfig",
    "CONFIGURATIONS",
    "solve",
    "ac3",
]
