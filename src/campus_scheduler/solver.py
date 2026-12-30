"""Backtracking search with MRV, LCV, forward checking and AC-3 (MAC).

Every optimisation technique is an independently switchable component of
:class:`SolverConfig`, so the evaluation can isolate the contribution of each
one instead of only comparing "optimised" against "non-optimised".
"""

from __future__ import annotations

import time
import tracemalloc
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

from .csp import TimetableCSP
from .models import Assignment, SolveStats
from .quality import evaluate_quality


@dataclass(frozen=True)
class SolverConfig:
    """Switchable search strategy."""

    name: str
    #: "static" (declaration order) or "mrv" (minimum remaining values)
    variable_order: str = "static"
    #: Break MRV ties on the degree heuristic (most constraining variable).
    degree_tiebreak: bool = False
    #: "static" or "lcv" (least constraining value)
    value_order: str = "static"
    #: "none", "fc" (forward checking) or "mac" (maintaining arc consistency)
    inference: str = "none"
    #: Run AC-3 once before search begins.
    ac3_preprocess: bool = False

    @property
    def label(self) -> str:
        return self.name


# ---------------------------------------------------------------------------
# AC-3
# ---------------------------------------------------------------------------


def ac3(
    csp: TimetableCSP,
    domains: Dict[str, List[Assignment]],
    queue: Optional[Deque[Tuple[str, str]]] = None,
    stats: Optional[SolveStats] = None,
) -> bool:
    """Enforce arc consistency.  Returns ``False`` on a wipe-out.

    ``queue`` may be seeded with a subset of arcs, which is what turns AC-3 into
    MAC when it is called after each assignment.
    """

    if queue is None:
        queue = deque(
            (x, y) for x in csp.variables for y in csp.neighbours[x]
        )

    while queue:
        x, y = queue.popleft()
        if stats is not None:
            stats.ac3_revisions += 1
        removed = _revise(csp, domains, x, y, stats)
        if removed:
            if not domains[x]:
                return False
            for z in csp.neighbours[x]:
                if z != y:
                    queue.append((z, x))
    return True


def _revise(
    csp: TimetableCSP,
    domains: Dict[str, List[Assignment]],
    x: str,
    y: str,
    stats: Optional[SolveStats],
) -> bool:
    """Remove every value of ``x`` with no support in ``y``."""

    kept: List[Assignment] = []
    removed = False
    y_values = domains[y]
    for vx in domains[x]:
        if any(csp.consistent(x, vx, y, vy) for vy in y_values):
            kept.append(vx)
        else:
            removed = True
            if stats is not None:
                stats.ac3_prunes += 1
    if removed:
        domains[x] = kept
    return removed


# ---------------------------------------------------------------------------
# Ordering heuristics
# ---------------------------------------------------------------------------


def num_legal_values(
    csp: TimetableCSP,
    variable: str,
    domains: Dict[str, List[Assignment]],
    assignment: Dict[str, Assignment],
) -> int:
    """Count values of ``variable`` still consistent with ``assignment``.

    This is the textbook definition of "remaining values".  It matters that MRV
    uses *this* count rather than ``len(domains[variable])``: without inference
    the stored domains are never narrowed, so raw domain size is a static
    property that carries no search information at all.  When forward checking
    or MAC is running the stored domains are already filtered, and the cheaper
    ``len`` is used instead.
    """

    total = 0
    for value in domains[variable]:
        if all(
            csp.consistent(variable, value, other, other_value)
            for other, other_value in assignment.items()
        ):
            total += 1
    return total


def select_unassigned_variable(
    csp: TimetableCSP,
    domains: Dict[str, List[Assignment]],
    assignment: Dict[str, Assignment],
    config: SolverConfig,
) -> str:
    unassigned = [v for v in csp.variables if v not in assignment]
    if config.variable_order != "mrv":
        return unassigned[0]

    if config.inference == "none":
        remaining = {v: num_legal_values(csp, v, domains, assignment) for v in unassigned}
    else:
        remaining = {v: len(domains[v]) for v in unassigned}

    if config.degree_tiebreak:
        # MRV, ties broken by the degree heuristic: prefer the variable sharing
        # constraints with the most still-unassigned variables.
        def key(variable: str) -> Tuple[int, int]:
            degree = sum(1 for n in csp.neighbours[variable] if n not in assignment)
            return (remaining[variable], -degree)

        return min(unassigned, key=key)

    return min(unassigned, key=lambda v: remaining[v])


def order_domain_values(
    csp: TimetableCSP,
    variable: str,
    domains: Dict[str, List[Assignment]],
    assignment: Dict[str, Assignment],
    config: SolverConfig,
    deadline: float = float("inf"),
) -> List[Assignment]:
    values = domains[variable]
    if config.value_order != "lcv":
        return list(values)

    neighbours = [n for n in csp.neighbours[variable] if n not in assignment]

    def conflicts(value: Assignment) -> int:
        """How many neighbour values this choice rules out (lower is better)."""

        # Scoring a single value costs O(neighbours x domain size).  Without
        # propagation the domains are never narrowed, so this loop dominates the
        # whole solve; the budget therefore has to be checked here too.
        if time.perf_counter() > deadline:
            raise SearchLimit("time")
        total = 0
        for other in neighbours:
            for other_value in domains[other]:
                if not csp.consistent(variable, value, other, other_value):
                    total += 1
        return total

    return sorted(values, key=conflicts)


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------


def forward_check(
    csp: TimetableCSP,
    domains: Dict[str, List[Assignment]],
    variable: str,
    value: Assignment,
    assignment: Dict[str, Assignment],
    stats: SolveStats,
) -> Optional[Dict[str, List[Assignment]]]:
    """Prune neighbour domains; return ``None`` on a wipe-out."""

    pruned: Dict[str, List[Assignment]] = {}
    for other in csp.neighbours[variable]:
        if other in assignment:
            continue
        kept = [v for v in domains[other] if csp.consistent(variable, value, other, v)]
        if len(kept) != len(domains[other]):
            stats.values_pruned += len(domains[other]) - len(kept)
            pruned[other] = kept
            if not kept:
                return None
    return pruned


# ---------------------------------------------------------------------------
# Backtracking search
# ---------------------------------------------------------------------------


class SearchLimit(Exception):
    """Raised internally when a node or time budget is exhausted.

    ``kind`` records which budget bound, because a run stopped by the node
    budget is exactly reproducible whereas one stopped by the wall-clock budget
    depends on machine speed and load.
    """

    def __init__(self, kind: str) -> None:
        super().__init__(kind)
        self.kind = kind


def solve(
    csp: TimetableCSP,
    config: SolverConfig,
    *,
    node_limit: int = 200_000,
    time_limit_s: float = 30.0,
    measure_memory: bool = True,
    instance_name: str = "",
) -> SolveStats:
    """Run backtracking search under ``config`` and return instrumented stats."""

    csp.constraint_checks = 0
    stats = SolveStats(config=config.label, instance=instance_name or csp.problem.name)
    domains = csp.copy_domains()

    if measure_memory:
        tracemalloc.start()
    started = time.perf_counter()
    deadline = started + time_limit_s

    if config.ac3_preprocess:
        if not ac3(csp, domains, stats=stats):
            stats.runtime_ms = (time.perf_counter() - started) * 1000.0
            stats.constraint_checks = csp.constraint_checks
            if measure_memory:
                tracemalloc.stop()
            return stats

    solution: Optional[Dict[str, Assignment]] = None

    def backtrack(assignment: Dict[str, Assignment]) -> Optional[Dict[str, Assignment]]:
        if len(assignment) == len(csp.variables):
            return dict(assignment)

        stats.nodes_explored += 1
        if stats.nodes_explored > node_limit:
            raise SearchLimit("nodes")
        if time.perf_counter() > deadline:
            raise SearchLimit("time")

        variable = select_unassigned_variable(csp, domains, assignment, config)
        for value in order_domain_values(csp, variable, domains, assignment, config, deadline):
            # Checked inside the value loop as well: a single LCV-ordered node
            # can be expensive, so the budget must be honoured promptly.
            if time.perf_counter() > deadline:
                raise SearchLimit("time")
            stats.assignments_tried += 1
            if not csp.assignment_consistent(variable, value, assignment):
                continue

            # Snapshot every domain we may touch, so that undoing inference is
            # a single unconditional restore rather than bespoke bookkeeping.
            saved = dict(domains)
            assignment[variable] = value
            domains[variable] = [value]
            ok = True

            if config.inference in ("fc", "mac"):
                pruned = forward_check(csp, domains, variable, value, assignment, stats)
                if pruned is None:
                    ok = False
                else:
                    domains.update(pruned)

            if ok and config.inference == "mac":
                arcs = deque(
                    (other, variable)
                    for other in csp.neighbours[variable]
                    if other not in assignment
                )
                ok = ac3(csp, domains, arcs, stats)

            if ok:
                found = backtrack(assignment)
                if found is not None:
                    return found

            domains.clear()
            domains.update(saved)
            del assignment[variable]
            stats.value_retractions += 1

        # Every value for this variable failed: control returns to the parent.
        stats.backtracks += 1
        return None

    try:
        solution = backtrack({})
    except SearchLimit as limit:
        stats.timed_out = True
        stats.budget_hit = limit.kind
        solution = None
    except RecursionError:
        stats.timed_out = True
        stats.budget_hit = "recursion"
        solution = None

    stats.runtime_ms = (time.perf_counter() - started) * 1000.0
    if measure_memory:
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        stats.peak_memory_kb = peak / 1024.0
    stats.constraint_checks = csp.constraint_checks
    stats.solved = solution is not None
    stats.solution = solution

    if solution is not None:
        from .constraints import violations

        stats.hard_violations = len(violations(csp.problem, solution))
        quality = evaluate_quality(csp.problem, solution)
        stats.soft_penalty = quality.total_penalty
        stats.quality_score = quality.score
    return stats


# ---------------------------------------------------------------------------
# The configurations compared in the report
# ---------------------------------------------------------------------------

CONFIGURATIONS: Tuple[SolverConfig, ...] = (
    SolverConfig("C1 BT (baseline)"),
    SolverConfig("C2 BT + MRV", variable_order="mrv"),
    SolverConfig("C3 BT + MRV + Degree", variable_order="mrv", degree_tiebreak=True),
    SolverConfig("C4 BT + MRV + Degree + LCV", variable_order="mrv",
                 degree_tiebreak=True, value_order="lcv"),
    SolverConfig("C5 BT + FC", inference="fc"),
    SolverConfig("C6 BT + FC + MRV + Degree + LCV", variable_order="mrv",
                 degree_tiebreak=True, value_order="lcv", inference="fc"),
    SolverConfig("C7 BT + MAC + MRV + Degree + LCV", variable_order="mrv",
                 degree_tiebreak=True, value_order="lcv", inference="mac"),
    SolverConfig("C8 AC-3 preprocess + C7", variable_order="mrv", degree_tiebreak=True,
                 value_order="lcv", inference="mac", ac3_preprocess=True),
)


def config_by_name(name: str) -> SolverConfig:
    for config in CONFIGURATIONS:
        if config.name == name:
            return config
    raise KeyError(name)
