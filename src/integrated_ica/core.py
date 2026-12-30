"""Unified service layer for the Final Integrated Intelligent Campus Assistant.

This module is deliberately thin: it does not re-implement the three assignment
engines.  It composes them through explicit adapters so every end-to-end demo
uses the original algorithms and data structures.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from campus_ai.campus_data import build_campus_graph
from campus_ai.heuristics import campus_landmark_time, euclidean_time
from campus_ai.models import Scenario, UserProfile
from campus_ai.search import (
    a_star_search,
    breadth_first_search,
    depth_first_search,
    uniform_cost_search,
)
from campus_scheduler.campus_timetable import ROOMS, build_problem, slot as slot_index
from campus_scheduler.constraints import violations
from campus_scheduler.csp import TimetableCSP
from campus_scheduler.evaluation import export_timetable
from campus_scheduler.models import Assignment
from campus_scheduler.quality import evaluate_quality
from campus_scheduler.solver import SolverConfig, solve
from trust_aware_campus.context import CampusContext
from trust_aware_campus.scenario import (
    build_bayesian_network,
    build_intervention_mdp,
    build_occupancy_hmm,
    map_probabilities_to_mdp_state,
    RewardProfile,
)


@dataclass(frozen=True)
class NavigationOutcome:
    start: str
    goal: str
    algorithm: str
    profile: str
    found: bool
    path: Tuple[str, ...]
    cost_minutes: float
    nodes_expanded: int
    max_frontier: int
    blocked_edges: Tuple[Tuple[str, str], ...]
    explanation: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DynamicRouteOutcome:
    slot: str
    scheduled_enrolment: int
    p_congestion: float
    p_disruption: float
    hmm_high_risk: float
    risk_score: float
    baseline: NavigationOutcome
    replanned: NavigationOutcome
    closure: Tuple[Tuple[str, str], ...]
    congestion_multiplier: float
    explanation: str

    def to_dict(self) -> Dict[str, object]:
        payload = asdict(self)
        return payload


@dataclass(frozen=True)
class ScheduleChange:
    session: str
    old_slot: str
    old_room: str
    new_slot: str
    new_room: str
    instructor: str


@dataclass(frozen=True)
class ResourceConflictOutcome:
    conflict: str
    affected_sessions: Tuple[str, ...]
    solved: bool
    runtime_ms: float
    nodes_explored: int
    hard_violations: int
    quality_score: float
    changed_sessions: Tuple[ScheduleChange, ...]
    timetable_rows: Tuple[Mapping[str, str], ...]
    solver_config: str
    enabled_constraints: Tuple[str, ...]
    closures: Tuple[str, ...]
    room_overrides: Tuple[str, ...]
    explanation: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DecisionOutcome:
    slot: str
    scheduled_enrolment: int
    session_count: int
    evidence: Mapping[str, bool]
    observations: Tuple[str, ...]
    p_high_occupancy: float
    p_congestion: float
    p_disruption: float
    p_sensor_fault: float
    bn_posteriors: Mapping[str, float]
    sensor_quality: float
    hmm_initial: Mapping[str, float]
    hmm_belief: Mapping[str, float]
    hmm_trace: Tuple[Mapping[str, float], ...]
    hmm_high_risk: float
    hmm_confidence: float
    risk_score: float
    mdp_state: str
    high_trust: bool
    reward_profile: str
    mdp_discount: float
    mdp_iterations: int
    mdp_residual: float
    mdp_utility: float
    action_values: Mapping[str, float]
    mdp_policy: Mapping[str, str]
    mdp_utilities: Mapping[str, float]
    priors: Mapping[str, float]
    action: str
    explanation: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


STUDENT = UserProfile("Student walking", "student", 1.40)
WHEELCHAIR_STUDENT = UserProfile(
    "Wheelchair student", "student", 1.05, requires_accessible=True
)
EMERGENCY_RESPONDER = UserProfile(
    "Emergency responder", "emergency", 2.20, can_use_emergency_routes=True
)
PROFILES: Mapping[str, UserProfile] = {
    "student": STUDENT,
    "accessible": WHEELCHAIR_STUDENT,
    "emergency": EMERGENCY_RESPONDER,
}


class IntegratedCampusAssistant:
    """Facade over navigation, CSP scheduling, BN/HMM reasoning, and the MDP."""

    def __init__(self, project_root: str | Path | None = None) -> None:
        self.project_root = Path(project_root or Path(__file__).resolve().parents[2]).resolve()
        self.graph = build_campus_graph()
        # Heuristic preprocessing is static for this campus, so build it once.
        self._euclidean_heuristic = euclidean_time(self.graph)
        self._landmark_heuristic = campus_landmark_time(self.graph)
        self.context = CampusContext.from_project_root(self.project_root)
        self._baseline_rows = self._read_baseline_timetable()
        self._baseline_problem = build_problem()
        self._baseline_assignments = self._baseline_assignment_map(self._baseline_problem)

    # ------------------------------------------------------------------
    # Navigation
    # ------------------------------------------------------------------
    def navigate(
        self,
        start: str,
        goal: str,
        *,
        profile: str | UserProfile = "student",
        algorithm: str = "auto",
        blocked_nodes: Iterable[str] = (),
        blocked_edges: Iterable[Tuple[str, str]] = (),
        congestion: Mapping[Tuple[str, str], float] | None = None,
        description: str = "Interactive route request",
    ) -> NavigationOutcome:
        user = PROFILES[profile] if isinstance(profile, str) else profile
        scenario = Scenario(
            name="integrated-route",
            start=start,
            goal=goal,
            profile=user,
            description=description,
            blocked_nodes=frozenset(blocked_nodes),
            blocked_edges=frozenset(blocked_edges),
            congestion=dict(congestion or {}),
        )
        key = algorithm.strip().lower()
        if key in {"auto", "a*", "astar", "a-star", "landmark"}:
            result = a_star_search(
                self.graph, scenario, self._landmark_heuristic, "Campus-landmark"
            )
            selected = "A* (campus-landmark)"
        elif key in {"euclidean", "a*-euclidean", "astar-euclidean"}:
            result = a_star_search(
                self.graph, scenario, self._euclidean_heuristic, "Calibrated-Euclidean"
            )
            selected = "A* (calibrated Euclidean)"
        elif key == "ucs":
            result = uniform_cost_search(self.graph, scenario)
            selected = "Uniform Cost Search"
        elif key == "bfs":
            result = breadth_first_search(self.graph, scenario)
            selected = "Breadth-First Search"
        elif key == "dfs":
            result = depth_first_search(self.graph, scenario)
            selected = "Depth-First Search"
        else:
            raise ValueError(f"Unknown navigation algorithm: {algorithm}")

        if result.found:
            constraints = []
            if scenario.blocked_edges:
                constraints.append(f"avoiding {len(scenario.blocked_edges)} blocked directed links")
            if scenario.blocked_nodes:
                constraints.append(f"avoiding {len(scenario.blocked_nodes)} closed locations")
            if user.requires_accessible:
                constraints.append("using step-free links only")
            constraint_text = ", ".join(constraints) if constraints else "under current campus conditions"
            explanation = (
                f"{selected} selected a {result.path_cost_min:.2f}-minute route {constraint_text}. "
                f"It expanded {result.nodes_expanded} nodes and all returned transitions passed the shared "
                "role, accessibility, closure, and congestion checks."
            )
        else:
            explanation = f"No feasible route exists from {start} to {goal} under the supplied constraints."

        return NavigationOutcome(
            start=start,
            goal=goal,
            algorithm=selected,
            profile=user.name,
            found=result.found,
            path=tuple(result.path),
            cost_minutes=result.path_cost_min,
            nodes_expanded=result.nodes_expanded,
            max_frontier=result.max_frontier,
            blocked_edges=tuple(sorted(scenario.blocked_edges)),
            explanation=explanation,
        )

    def run_dynamic_route_scenario(self) -> DynamicRouteOutcome:
        """Required scenario 1: weather/closure -> belief update -> route replanning."""

        slot_ctx = self.context.slot("Mon", "P2")
        bn = build_bayesian_network(self.context.timetable_priors())
        evidence = {
            "Rain": True,
            "PeakPeriod": slot_ctx.peak_period,
            "HighScheduledLoad": slot_ctx.high_scheduled_load,
            "HighSensorReading": True,
            "SensorFault": False,
            "NetworkDegraded": True,
        }
        p_congestion = bn.query("CorridorCongestion", evidence)[True]
        p_disruption = bn.query("ClassDisruption", evidence)[True]
        hmm = build_occupancy_hmm(
            sensor_quality=0.90,
            initial=self.context.initial_occupancy_distribution(slot_ctx),
        )
        final_belief = hmm.forward(("Busy", "Overloaded", "Overloaded")).beliefs[-1]
        p_hmm_high = float(final_belief["High"] + final_belief["Critical"])
        confidence = max(float(v) for v in final_belief.values())
        p_sensor_fault = bn.query("SensorFault", evidence)[True]
        _, risk_score, _ = map_probabilities_to_mdp_state(
            p_congestion, p_disruption, p_hmm_high, p_sensor_fault, confidence
        )

        baseline = self.navigate("Main Gate", "Innovation Hub", algorithm="auto")

        # Heavy rain floods the direct Administration <-> Central Plaza avenue.
        closure = (
            ("Administration Building", "Central Plaza"),
            ("Central Plaza", "Administration Building"),
        )
        multiplier = 1.0 + 0.75 * p_congestion
        congestion: Dict[Tuple[str, str], float] = {}
        hot_zones = {"Academic Core", "Central", "Central-East", "West-Central"}
        for edge in self.graph.connections.values():
            source_zone = self.graph.locations[edge.source].zone
            target_zone = self.graph.locations[edge.target].zone
            if source_zone in hot_zones or target_zone in hot_zones:
                congestion[(edge.source, edge.target)] = multiplier

        replanned = self.navigate(
            "Main Gate",
            "Innovation Hub",
            algorithm="auto",
            blocked_edges=closure,
            congestion=congestion,
            description="Rain-induced closure and congestion replanning",
        )
        delta = replanned.cost_minutes - baseline.cost_minutes
        explanation = (
            f"The Monday P2 timetable places {slot_ctx.scheduled_enrolment} students in {slot_ctx.session_count} "
            f"simultaneous sessions. With rain, a trusted high reading, and degraded communications, the BN "
            f"estimates corridor congestion at {p_congestion:.1%}; the HMM assigns {p_hmm_high:.1%} probability "
            f"to High/Critical occupancy. The flooded Administration-Plaza avenue is removed and remaining core "
            f"links receive a {multiplier:.2f}x congestion factor. The assistant therefore replaces the normal "
            f"route with a legal alternative; predicted travel time changes by {delta:+.2f} minutes."
        )
        return DynamicRouteOutcome(
            slot="Mon P2",
            scheduled_enrolment=slot_ctx.scheduled_enrolment,
            p_congestion=p_congestion,
            p_disruption=p_disruption,
            hmm_high_risk=p_hmm_high,
            risk_score=risk_score,
            baseline=baseline,
            replanned=replanned,
            closure=closure,
            congestion_multiplier=multiplier,
            explanation=explanation,
        )

    # ------------------------------------------------------------------
    # Scheduling / resource management
    # ------------------------------------------------------------------
    def repair_resource_conflicts(
        self,
        closures: Sequence[Tuple[str, str, int]] = (),
        *,
        room_overrides: Mapping[str, Mapping[str, object]] | None = None,
        variable_order: str = "mrv",
        degree_tiebreak: bool = True,
        value_order: str = "static",
        inference: str = "fc",
        ac3_preprocess: bool = False,
        enabled_constraints: Iterable[str] | None = None,
        node_limit: int = 25_000,
        time_limit_s: float = 15.0,
        export_path: str | Path | None = None,
    ) -> ResourceConflictOutcome:
        """Repair one or more resource changes with a configurable CSP search.

        ``closures`` contains ``(room_code, day, period_number)`` tuples.
        ``room_overrides`` may change a room's ``capacity`` and/or
        ``accessible`` flag for what-if analysis. The published timetable is
        always used as the preferred seed so unnecessary changes are avoided.
        """

        room_by_code = {room.code: room for room in ROOMS}
        closure_slots: Dict[str, set[int]] = {}
        closure_labels: List[str] = []
        for room_code, day, period in closures:
            if room_code not in room_by_code:
                raise KeyError(f"Unknown room code {room_code!r}")
            if day not in {"Mon", "Tue", "Wed", "Thu", "Fri"}:
                raise ValueError(f"Unknown day {day!r}")
            if int(period) not in {1, 2, 3, 4, 5}:
                raise ValueError("Period must be between 1 and 5.")
            idx = slot_index(day, int(period))
            closure_slots.setdefault(room_code, set()).add(idx)
            closure_labels.append(f"{room_code} closed {day} P{int(period)}")

        overrides = {code: dict(values) for code, values in (room_overrides or {}).items()}
        override_labels: List[str] = []
        rooms = []
        for room in ROOMS:
            values = overrides.get(room.code, {})
            if room.code in overrides and room.code not in room_by_code:
                raise KeyError(f"Unknown room code {room.code!r}")
            capacity = int(values.get("capacity", room.capacity))
            if capacity <= 0:
                raise ValueError(f"Capacity for {room.code} must be positive.")
            accessible = bool(values.get("accessible", room.accessible))
            reserved = frozenset(set(room.reserved_slots) | closure_slots.get(room.code, set()))
            notes = []
            if room.code in closure_slots:
                notes.append("dynamic closure")
            if capacity != room.capacity:
                notes.append(f"capacity {room.capacity}->{capacity}")
                override_labels.append(f"{room.code} capacity={capacity}")
            if accessible != room.accessible:
                notes.append(f"accessible {room.accessible}->{accessible}")
                override_labels.append(f"{room.code} accessible={accessible}")
            note = room.note
            if notes:
                note = (note + " | " + "; ".join(notes)).strip(" |")
            rooms.append(replace(room, capacity=capacity, accessible=accessible, reserved_slots=reserved, note=note))

        unknown_override_codes = set(overrides) - set(room_by_code)
        if unknown_override_codes:
            raise KeyError(f"Unknown room code(s): {sorted(unknown_override_codes)}")

        enabled = None if enabled_constraints is None else frozenset(enabled_constraints)
        problem = build_problem(
            name="Interactive resource repair",
            description="Dynamic room closures and resource what-if overrides from the integrated GUI.",
            rooms=rooms,
            enabled=enabled,
        )
        csp = TimetableCSP(problem)

        # Prefer the currently published timetable for a low-disruption repair.
        for variable in csp.variables:
            preferred = self._baseline_assignments.get(variable)
            if preferred in csp.domains[variable]:
                csp.domains[variable].remove(preferred)
                csp.domains[variable].insert(0, preferred)

        config = SolverConfig(
            f"Interactive: {variable_order.upper()} / {value_order.upper()} / {inference.upper()}",
            variable_order=variable_order,
            degree_tiebreak=degree_tiebreak,
            value_order=value_order,
            inference=inference,
            ac3_preprocess=ac3_preprocess,
        )
        stats = solve(
            csp,
            config,
            node_limit=int(node_limit),
            time_limit_s=float(time_limit_s),
            measure_memory=False,
        )

        # A published assignment is directly affected when its old value is no
        # longer in the legal domain after the resource changes.
        affected: List[str] = []
        for variable in csp.variables:
            old = self._baseline_assignments.get(variable)
            if old is not None and old not in csp.domains[variable]:
                affected.append(variable)

        changes: List[ScheduleChange] = []
        timetable_rows: Tuple[Mapping[str, str], ...] = tuple(self._baseline_rows)
        quality_score = float("nan")
        hard_violations = -1
        if stats.solved and stats.solution is not None:
            hard_violations = len(violations(problem, stats.solution))
            quality_score = evaluate_quality(problem, stats.solution).score
            for session in problem.sessions:
                old = self._baseline_assignments.get(session.key)
                new = stats.solution[session.key]
                if old is None or old == new:
                    continue
                old_slot = self._baseline_problem.slot_by_index[old.slot_index]
                old_room = self._baseline_problem.room_by_code[old.room_code]
                new_slot = problem.slot_by_index[new.slot_index]
                new_room = problem.room_by_code[new.room_code]
                instructor = problem.instructor_by_code[new.instructor_code]
                changes.append(
                    ScheduleChange(
                        session=session.key,
                        old_slot=f"{old_slot.day} {old_slot.period}",
                        old_room=old_room.name,
                        new_slot=f"{new_slot.day} {new_slot.period}",
                        new_room=new_room.name,
                        instructor=instructor.name,
                    )
                )
            timetable_rows = self._solution_rows(problem, stats.solution)
            if export_path is not None:
                export_timetable(problem, stats.solution, Path(export_path))

        enabled_tuple = tuple(sorted(problem.enabled))
        event_parts = closure_labels + override_labels
        event_text = "; ".join(event_parts) if event_parts else "no resource changes"
        if stats.solved:
            explanation = (
                f"The resource scenario applies {event_text}. {len(affected)} published session(s) become directly "
                f"invalid. The seeded {config.label} repair finds a zero-violation timetable in {stats.runtime_ms:.1f} ms "
                f"after exploring {stats.nodes_explored} nodes and changes {len(changes)} session(s). Active optional "
                f"constraints: {', '.join(enabled_tuple) if enabled_tuple else 'none'}."
            )
        else:
            explanation = (
                f"No repaired timetable was found within the configured budget ({node_limit} nodes, {time_limit_s:.1f} s) "
                f"for: {event_text}. Try stronger inference, a larger budget, or relax a what-if constraint."
            )

        return ResourceConflictOutcome(
            conflict=event_text,
            affected_sessions=tuple(affected),
            solved=stats.solved,
            runtime_ms=stats.runtime_ms,
            nodes_explored=stats.nodes_explored,
            hard_violations=hard_violations,
            quality_score=quality_score,
            changed_sessions=tuple(changes),
            timetable_rows=timetable_rows,
            solver_config=config.label,
            enabled_constraints=enabled_tuple,
            closures=tuple(closure_labels),
            room_overrides=tuple(override_labels),
            explanation=explanation,
        )

    def repair_room_conflict(
        self,
        room_code: str = "LHA",
        day: str = "Mon",
        period: int = 2,
        *,
        export_path: str | Path | None = None,
    ) -> ResourceConflictOutcome:
        """Backward-compatible single-room closure used by the required demo."""

        return self.repair_resource_conflicts(
            ((room_code, day, int(period)),),
            export_path=export_path,
        )

    def baseline_timetable_rows(self) -> Tuple[Mapping[str, str], ...]:
        """Return a safe copy of the currently published timetable for the UI."""

        return tuple(dict(row) for row in self._baseline_rows)

    @staticmethod
    def _solution_rows(problem, solution: Mapping[str, Assignment]) -> Tuple[Mapping[str, str], ...]:
        rows: List[Mapping[str, str]] = []
        for session in problem.sessions:
            value = solution[session.key]
            slot = problem.slot_by_index[value.slot_index]
            room = problem.room_by_code[value.room_code]
            instructor = problem.instructor_by_code[value.instructor_code]
            rows.append({
                "session": session.key,
                "course": session.course_code,
                "kind": session.kind,
                "cohorts": "+".join(session.groups),
                "day": slot.day,
                "period": slot.period,
                "time": slot.label,
                "room": room.name,
                "campus_location": room.campus_location,
                "instructor": instructor.name,
                "size": str(session.enrollment),
            })
        return tuple(rows)

    # ------------------------------------------------------------------
    # Probabilistic reasoning + MDP decision support
    # ------------------------------------------------------------------
    def reason_and_recommend(
        self,
        day: str,
        period: str,
        *,
        rain: Optional[bool],
        high_sensor_reading: Optional[bool],
        observations: Sequence[str],
        sensor_fault: Optional[bool] = None,
        network_degraded: Optional[bool] = None,
        peak_period: Optional[bool] = None,
        high_scheduled_load: Optional[bool] = None,
        observe_peak_period: bool = True,
        observe_scheduled_load: bool = True,
        sensor_quality: float = 0.90,
        hmm_initial: Mapping[str, float] | None = None,
        priors: Mapping[str, float] | None = None,
        reward_profile: str | RewardProfile = "balanced",
        mdp_discount: float = 0.94,
        value_tolerance: float = 1e-9,
    ) -> DecisionOutcome:
        """Fuse configurable BN/HMM evidence and obtain an MDP recommendation.

        Optional evidence may be omitted by passing ``None``. Timetable-derived
        peak/load evidence can be overridden or excluded, HMM sensor quality and
        initial belief can be changed, and the MDP reward profile/discount can be
        explored directly from the GUI.
        """

        slot_ctx = self.context.slot(day, period)
        prior_values = dict(self.context.timetable_priors())
        prior_values.update(dict(priors or {}))
        bn = build_bayesian_network(prior_values)
        evidence: Dict[str, bool] = {}
        if rain is not None:
            evidence["Rain"] = bool(rain)
        if observe_peak_period:
            evidence["PeakPeriod"] = slot_ctx.peak_period if peak_period is None else bool(peak_period)
        if observe_scheduled_load:
            evidence["HighScheduledLoad"] = slot_ctx.high_scheduled_load if high_scheduled_load is None else bool(high_scheduled_load)
        if high_sensor_reading is not None:
            evidence["HighSensorReading"] = bool(high_sensor_reading)
        if sensor_fault is not None:
            evidence["SensorFault"] = bool(sensor_fault)
        if network_degraded is not None:
            evidence["NetworkDegraded"] = bool(network_degraded)

        bn_posteriors = {name: bn.query(name, evidence)[True] for name in bn.variable_names}
        p_high_occupancy = bn_posteriors["HighOccupancy"]
        p_congestion = bn_posteriors["CorridorCongestion"]
        p_disruption = bn_posteriors["ClassDisruption"]
        p_sensor_fault = bn_posteriors["SensorFault"]

        if not 0.0 <= float(sensor_quality) <= 1.0:
            raise ValueError("sensor_quality must be in [0, 1].")
        if hmm_initial is None:
            initial = dict(self.context.initial_occupancy_distribution(slot_ctx))
        else:
            required = {"Low", "Moderate", "High", "Critical"}
            if set(hmm_initial) != required:
                raise ValueError(f"HMM initial belief must contain exactly {sorted(required)}.")
            initial = {key: float(hmm_initial[key]) for key in required}
            if any(value < 0.0 for value in initial.values()):
                raise ValueError("HMM initial belief cannot contain negative values.")
            total = sum(initial.values())
            if total <= 0.0:
                raise ValueError("HMM initial belief must have positive total mass.")
            initial = {key: value / total for key, value in initial.items()}

        hmm = build_occupancy_hmm(sensor_quality=float(sensor_quality), initial=initial)
        observation_tuple = tuple(observations)
        forward = hmm.forward(observation_tuple)
        if forward.beliefs:
            final_belief = dict(forward.beliefs[-1])
        else:
            final_belief = dict(hmm.initial)
        p_hmm_high = float(final_belief["High"] + final_belief["Critical"])
        confidence = max(float(v) for v in final_belief.values())
        mdp_state, risk_score, high_trust = map_probabilities_to_mdp_state(
            p_congestion,
            p_disruption,
            p_hmm_high,
            p_sensor_fault,
            confidence,
        )
        mdp = build_intervention_mdp(reward_profile, discount=float(mdp_discount))
        mdp_result = mdp.value_iteration(tolerance=float(value_tolerance))
        action = mdp_result.policy[mdp_state]
        action_values = {
            str(candidate): mdp.q_value(mdp_state, candidate, mdp_result.utilities)
            for candidate in mdp.available_actions(mdp_state)
        }
        profile_name = reward_profile if isinstance(reward_profile, str) else reward_profile.name
        explanation = self._decision_explanation(
            action,
            slot_ctx.scheduled_enrolment,
            risk_score,
            high_trust,
            p_sensor_fault,
            p_hmm_high,
        ) + (
            f" MDP profile={profile_name}, discount={float(mdp_discount):.2f}; "
            f"Value Iteration converged in {mdp_result.iterations} iterations."
        )
        return DecisionOutcome(
            slot=f"{day} {period}",
            scheduled_enrolment=slot_ctx.scheduled_enrolment,
            session_count=slot_ctx.session_count,
            evidence=evidence,
            observations=observation_tuple,
            p_high_occupancy=p_high_occupancy,
            p_congestion=p_congestion,
            p_disruption=p_disruption,
            p_sensor_fault=p_sensor_fault,
            bn_posteriors=bn_posteriors,
            sensor_quality=float(sensor_quality),
            hmm_initial=initial,
            hmm_belief=final_belief,
            hmm_trace=tuple(dict(row) for row in forward.beliefs),
            hmm_high_risk=p_hmm_high,
            hmm_confidence=confidence,
            risk_score=risk_score,
            mdp_state=mdp_state,
            high_trust=high_trust,
            reward_profile=str(profile_name),
            mdp_discount=float(mdp_discount),
            mdp_iterations=mdp_result.iterations,
            mdp_residual=mdp_result.residual,
            mdp_utility=float(mdp_result.utilities[mdp_state]),
            action_values=action_values,
            mdp_policy={str(k): str(v) for k, v in mdp_result.policy.items()},
            mdp_utilities={str(k): float(v) for k, v in mdp_result.utilities.items()},
            priors={k: float(v) for k, v in prior_values.items()},
            action=str(action),
            explanation=explanation,
        )

    def run_uncertainty_scenario(self) -> DecisionOutcome:
        """Required scenario 3: conflicting evidence should trigger verification."""

        return self.reason_and_recommend(
            "Tue",
            "P1",
            rain=False,
            high_sensor_reading=True,
            sensor_fault=True,
            network_degraded=False,
            observations=("Quiet", "Quiet", "Busy"),
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _read_baseline_timetable(self) -> List[Dict[str, str]]:
        path = self.project_root / "data" / "timetable_full_campus.csv"
        with path.open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    def _baseline_assignment_map(self, problem) -> Dict[str, Assignment]:
        rooms_by_name = {room.name: room.code for room in problem.rooms}
        instructors_by_name = {inst.name: inst.code for inst in problem.instructors}
        slots = {(s.day, s.period): s.index for s in problem.slots}
        mapping: Dict[str, Assignment] = {}
        for row in self._baseline_rows:
            try:
                mapping[row["session"]] = Assignment(
                    slot_index=slots[(row["day"], row["period"])],
                    room_code=rooms_by_name[row["room"]],
                    instructor_code=instructors_by_name[row["instructor"]],
                )
            except KeyError:
                continue
        return mapping

    @staticmethod
    def _decision_explanation(
        action: str,
        scheduled_enrolment: int,
        risk_score: float,
        high_trust: bool,
        p_sensor_fault: float,
        p_hmm_high: float,
    ) -> str:
        action_text = {
            "MONITOR": "continue monitoring because intervention cost is not justified",
            "VERIFY": "verify the occupancy sensor before committing operational resources",
            "ROUTE_ADVISORY": "issue a navigation advisory around the affected academic-core links",
            "DEPLOY_SHUTTLE": "deploy the campus shuttle to reduce transition pressure",
            "REASSIGN_ROOM": "invoke the scheduling engine to reassign an affected teaching session",
        }[action]
        trust_text = "high-confidence" if high_trust else "low-confidence"
        return (
            f"The slot has {scheduled_enrolment} scheduled students. Fused risk is {risk_score:.2f}; HMM High/Critical "
            f"occupancy probability is {p_hmm_high:.1%}; posterior sensor-fault probability is {p_sensor_fault:.1%}. "
            f"Because the evidence is {trust_text}, Value Iteration selects {action}: {action_text}."
        )
