"""CSP wrapper: variables, domains, neighbours and consistency counters."""

from __future__ import annotations

from typing import Dict, List, Tuple

from .constraints import (
    SessionRelation,
    binary_consistent,
    build_relations,
    unary_consistent,
    workload_ok,
)
from .models import Assignment, Session, TimetableProblem


class TimetableCSP:
    """A binary CSP over teaching sessions.

    *   **Variables**  one per session that must be timetabled.
    *   **Domain**     the legal ``(slot, room, instructor)`` triples for that
        session, already filtered by every unary constraint.
    *   **Neighbours** every other session, because room and instructor clashes
        can arise between any two sessions.
    """

    def __init__(self, problem: TimetableProblem) -> None:
        self.problem = problem
        self.variables: List[str] = [s.key for s in problem.sessions]
        self.session: Dict[str, Session] = {s.key: s for s in problem.sessions}
        self.relations: Dict[Tuple[str, str], SessionRelation] = build_relations(problem)
        self.constraint_checks = 0
        self.domains: Dict[str, List[Assignment]] = self._build_domains()
        self.neighbours: Dict[str, Tuple[str, ...]] = {
            key: tuple(other for other in self.variables if other != key)
            for key in self.variables
        }

    # -- construction -----------------------------------------------------
    def _build_domains(self) -> Dict[str, List[Assignment]]:
        problem = self.problem
        domains: Dict[str, List[Assignment]] = {}
        for session in problem.sessions:
            values: List[Assignment] = []
            for slot in problem.slots:
                for room in problem.rooms:
                    for instructor in problem.instructors:
                        value = Assignment(slot.index, room.code, instructor.code)
                        if unary_consistent(problem, session, value):
                            values.append(value)
            domains[session.key] = values
        return domains

    # -- consistency ------------------------------------------------------
    def consistent(self, a: str, va: Assignment, b: str, vb: Assignment) -> bool:
        self.constraint_checks += 1
        return binary_consistent(
            self.problem, self.relations[(a, b)], self.session[a], va, self.session[b], vb
        )

    def assignment_consistent(
        self, variable: str, value: Assignment, assignment: Dict[str, Assignment]
    ) -> bool:
        """Check ``value`` against every already-assigned variable, plus G1."""

        if not workload_ok(self.problem, assignment, value):
            self.constraint_checks += 1
            return False
        for other, other_value in assignment.items():
            if not self.consistent(variable, value, other, other_value):
                return False
        return True

    # -- reporting --------------------------------------------------------
    def domain_sizes(self) -> Dict[str, int]:
        return {key: len(values) for key, values in self.domains.items()}

    def total_domain_size(self) -> int:
        return sum(len(values) for values in self.domains.values())

    def search_space_log10(self) -> float:
        """log10 of the raw product of domain sizes, before any propagation."""

        import math

        total = 0.0
        for values in self.domains.values():
            if not values:
                return float("-inf")
            total += math.log10(len(values))
        return total

    def copy_domains(self) -> Dict[str, List[Assignment]]:
        return {key: list(values) for key, values in self.domains.items()}
