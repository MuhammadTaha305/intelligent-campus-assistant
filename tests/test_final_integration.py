from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from campus_ai.campus_data import build_campus_graph
from campus_ai.heuristics import campus_landmark_time, euclidean_time
from campus_ai.models import Scenario
from campus_ai.scenarios import SCENARIOS, STUDENT
from campus_ai.search import a_star_search, uniform_cost_search
from campus_scheduler.constraints import violations
from trust_aware_campus.scenario import build_bayesian_network, build_intervention_mdp, build_occupancy_hmm
from integrated_ica.core import IntegratedCampusAssistant


def test_environment_and_timetable_scale():
    ica = IntegratedCampusAssistant(ROOT)
    assert len(ica.graph.locations) == 41
    assert len(ica.graph.connections) == 177
    assert len(ica.context.rows) == 39


def test_calibrated_astar_is_optimal_on_all_assignment_scenarios():
    graph = build_campus_graph()
    for scenario in SCENARIOS:
        ucs = uniform_cost_search(graph, scenario)
        for h, name in [
            (euclidean_time(graph), "calibrated"),
            (campus_landmark_time(graph), "landmark"),
        ]:
            astar = a_star_search(graph, scenario, h, name)
            assert astar.found and ucs.found
            assert astar.path_cost_min == ucs.path_cost_min


def test_both_heuristics_are_consistent_on_every_student_edge_and_goal():
    graph = build_campus_graph()
    scenario = Scenario("audit", "Main Gate", "Innovation Hub", STUDENT, "audit")
    for h in (euclidean_time(graph), campus_landmark_time(graph)):
        for goal in graph.locations:
            for edge in graph.connections.values():
                if not graph.is_node_allowed(edge.source, STUDENT, scenario):
                    continue
                if not graph.is_edge_allowed(edge, STUDENT, scenario):
                    continue
                lhs = h(edge.source, goal, STUDENT)
                rhs = graph.edge_cost_minutes(edge, STUDENT, scenario) + h(edge.target, goal, STUDENT)
                assert lhs <= rhs + 1e-9


def test_published_timetable_is_violation_free():
    ica = IntegratedCampusAssistant(ROOT)
    assert violations(ica._baseline_problem, ica._baseline_assignments) == []


def test_resource_conflict_repair_is_minimal_and_legal():
    ica = IntegratedCampusAssistant(ROOT)
    outcome = ica.repair_room_conflict("LHA", "Mon", 2)
    assert outcome.solved
    assert outcome.hard_violations == 0
    assert outcome.affected_sessions == ("MT-102-L2",)
    assert len(outcome.changed_sessions) == 1
    change = outcome.changed_sessions[0]
    assert change.old_room == "Lecture Hall A"
    assert change.new_room == "Auditorium"


def test_bayesian_sensor_trust_changes_interpretation_of_same_high_reading():
    ica = IntegratedCampusAssistant(ROOT)
    bn = build_bayesian_network(ica.context.timetable_priors())
    common = {"HighSensorReading": True, "Rain": False, "HighScheduledLoad": False, "PeakPeriod": False}
    healthy = bn.query("HighOccupancy", {**common, "SensorFault": False})[True]
    faulty = bn.query("HighOccupancy", {**common, "SensorFault": True})[True]
    assert healthy > faulty


def test_hmm_forward_beliefs_normalize():
    hmm = build_occupancy_hmm()
    result = hmm.forward(("Busy", "Overloaded", "Busy"))
    assert len(result.beliefs) == 3
    for belief in result.beliefs:
        assert abs(sum(belief.values()) - 1.0) < 1e-9


def test_mdp_value_iteration_produces_policy_for_six_operational_states():
    result = build_intervention_mdp("balanced").value_iteration()
    assert len(result.policy) == 6
    assert result.residual < 1e-8


def test_dynamic_route_scenario_replans_after_closure_and_uncertainty():
    ica = IntegratedCampusAssistant(ROOT)
    outcome = ica.run_dynamic_route_scenario()
    assert outcome.p_congestion > 0.8
    assert outcome.replanned.found
    assert outcome.baseline.path != outcome.replanned.path
    for edge in outcome.closure:
        assert edge not in set(zip(outcome.replanned.path, outcome.replanned.path[1:]))


def test_uncertain_faulty_sensor_leads_to_verification_not_disruptive_action():
    ica = IntegratedCampusAssistant(ROOT)
    outcome = ica.run_uncertainty_scenario()
    assert outcome.p_sensor_fault == 1.0
    assert not outcome.high_trust
    assert outcome.action == "VERIFY"


def test_interactive_navigation_accepts_custom_profile_and_dynamic_conditions():
    from campus_ai.models import UserProfile

    ica = IntegratedCampusAssistant(ROOT)
    profile = UserProfile(
        "Interactive accessible student",
        "student",
        1.20,
        requires_accessible=True,
        can_use_emergency_routes=False,
    )
    outcome = ica.navigate(
        "Main Gate",
        "Innovation Hub",
        profile=profile,
        algorithm="euclidean",
        blocked_nodes=("Central Plaza",),
        congestion={("Main Gate", "Visitor Parking"): 1.8},
    )
    assert outcome.found
    assert "Central Plaza" not in outcome.path
    assert outcome.algorithm == "A* (calibrated Euclidean)"


def test_resource_manager_supports_multiple_closures_and_room_overrides():
    ica = IntegratedCampusAssistant(ROOT)
    outcome = ica.repair_resource_conflicts(
        (("LHA", "Mon", 2), ("LHB", "Mon", 2)),
        room_overrides={"AUD": {"capacity": 75}},
        variable_order="mrv",
        degree_tiebreak=True,
        value_order="static",
        inference="fc",
        enabled_constraints=("walking", "accessibility", "policy", "spread", "continuity", "lab_order", "workload"),
    )
    assert outcome.solved
    assert outcome.hard_violations == 0
    assert set(outcome.affected_sessions) >= {"MT-102-L2", "HU-210-L2"}
    assert len(outcome.timetable_rows) == 39
    assert len(outcome.closures) == 2


def test_trust_lab_supports_unknown_evidence_manual_hmm_and_custom_mdp_profile():
    from trust_aware_campus.scenario import RewardProfile

    ica = IntegratedCampusAssistant(ROOT)
    outcome = ica.reason_and_recommend(
        "Wed",
        "P4",
        rain=None,
        high_sensor_reading=True,
        sensor_fault=None,
        network_degraded=True,
        observe_peak_period=False,
        observe_scheduled_load=False,
        sensor_quality=0.65,
        hmm_initial={"Low": 1, "Moderate": 1, "High": 2, "Critical": 1},
        priors={
            "p_rain": 0.40,
            "p_peak_period": 0.50,
            "p_high_scheduled_load": 0.60,
            "p_sensor_fault": 0.20,
        },
        observations=("Busy", "Overloaded"),
        reward_profile=RewardProfile("GUI custom", -50.0, 20.0, 1.2, 0.8),
        mdp_discount=0.90,
    )
    assert len(outcome.bn_posteriors) == 12
    assert len(outcome.hmm_trace) == 2
    assert abs(sum(outcome.hmm_initial.values()) - 1.0) < 1e-9
    assert len(outcome.mdp_policy) == 6
    assert len(outcome.mdp_utilities) == 8
    assert len(outcome.action_values) == 5
    assert 0.0 <= outcome.risk_score <= 1.0
