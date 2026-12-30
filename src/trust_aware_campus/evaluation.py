"""Reproducible experimental evaluation for Assignment 3."""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from random import Random
from statistics import mean
from typing import Dict, List, Mapping, Sequence, Tuple

from .context import CampusContext
from .scenario import (
    REWARD_PROFILES,
    build_bayesian_network,
    build_intervention_mdp,
    build_occupancy_hmm,
    map_probabilities_to_mdp_state,
)


@dataclass(frozen=True)
class IntegratedScenario:
    name: str
    description: str
    day: str
    period: str
    rain: bool
    sensor_fault: bool | None
    high_sensor_reading: bool
    network_degraded: bool | None
    observations: Tuple[str, ...]


INTEGRATED_SCENARIOS: Tuple[IntegratedScenario, ...] = (
    IntegratedScenario(
        name="S1 Normal teaching transition",
        description="Moderate Monday P3 teaching load, clear weather, healthy sensor and mixed quiet/busy evidence.",
        day="Mon",
        period="P3",
        rain=False,
        sensor_fault=False,
        high_sensor_reading=False,
        network_degraded=False,
        observations=("Quiet", "Busy", "Busy"),
    ),
    IntegratedScenario(
        name="S2 Rainy peak congestion",
        description="The 178-student Monday P2 peak occurs in rain with a trusted high reading and overloaded observations.",
        day="Mon",
        period="P2",
        rain=True,
        sensor_fault=False,
        high_sensor_reading=True,
        network_degraded=True,
        observations=("Busy", "Overloaded", "Overloaded"),
    ),
    IntegratedScenario(
        name="S3 Suspected sensor fault",
        description="A high reading during the light Tuesday P1 slot conflicts with quiet observations and a diagnosed sensor fault.",
        day="Tue",
        period="P1",
        rain=False,
        sensor_fault=True,
        high_sensor_reading=True,
        network_degraded=False,
        observations=("Quiet", "Quiet", "Busy"),
    ),
    IntegratedScenario(
        name="S4 High load with delayed alerts",
        description="The 178-student Wednesday P4 slot is combined with degraded communications and rising occupancy evidence.",
        day="Wed",
        period="P4",
        rain=False,
        sensor_fault=None,
        high_sensor_reading=True,
        network_degraded=True,
        observations=("Busy", "Busy", "Overloaded"),
    ),
)


def run_all(project_root: str | Path) -> Dict[str, object]:
    root = Path(project_root)
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    context = CampusContext.from_project_root(root)

    bn_rows = evaluate_bayesian_network(context)
    _write_csv(results_dir / "bayesian_sensitivity.csv", bn_rows)

    hmm_summary, hmm_steps = evaluate_hmm()
    _write_csv(results_dir / "hmm_quality_summary.csv", hmm_summary)
    _write_csv(results_dir / "hmm_accuracy_by_step.csv", hmm_steps)

    mdp_policy, mdp_summary = evaluate_mdp()
    _write_csv(results_dir / "mdp_policy.csv", mdp_policy)
    _write_csv(results_dir / "mdp_reward_summary.csv", mdp_summary)

    integrated_rows = evaluate_integrated_scenarios(context)
    _write_csv(results_dir / "integrated_scenarios.csv", integrated_rows)

    payload = {
        "context": context.describe_integration(),
        "bayesian_sensitivity": bn_rows,
        "hmm_quality_summary": hmm_summary,
        "hmm_accuracy_by_step": hmm_steps,
        "mdp_policy": mdp_policy,
        "mdp_reward_summary": mdp_summary,
        "integrated_scenarios": integrated_rows,
    }
    (results_dir / "evaluation_results.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return payload


def evaluate_bayesian_network(context: CampusContext) -> List[Dict[str, object]]:
    bn = build_bayesian_network(context.timetable_priors())
    scenarios: Sequence[Tuple[str, Mapping[str, bool]]] = (
        ("B1 Prior with no evidence", {}),
        ("B2 Heavy scheduled peak", {"HighScheduledLoad": True, "PeakPeriod": True}),
        (
            "B3 Rain plus heavy peak",
            {"Rain": True, "HighScheduledLoad": True, "PeakPeriod": True},
        ),
        (
            "B4 High reading, health unknown",
            {
                "Rain": True,
                "HighScheduledLoad": True,
                "PeakPeriod": True,
                "HighSensorReading": True,
            },
        ),
        (
            "B5 High reading, sensor verified healthy",
            {
                "Rain": True,
                "HighScheduledLoad": True,
                "PeakPeriod": True,
                "HighSensorReading": True,
                "SensorFault": False,
            },
        ),
        (
            "B6 High reading, sensor diagnosed faulty",
            {
                "Rain": False,
                "HighScheduledLoad": False,
                "PeakPeriod": False,
                "HighSensorReading": True,
                "SensorFault": True,
            },
        ),
        (
            "B7 Congestion plus degraded alerts",
            {
                "CorridorCongestion": True,
                "NetworkDegraded": True,
                "ShuttleDelay": True,
            },
        ),
    )

    rows: List[Dict[str, object]] = []
    for name, evidence in scenarios:
        rows.append(
            {
                "scenario": name,
                "evidence": _format_evidence(evidence),
                "p_high_occupancy": bn.query("HighOccupancy", evidence)[True],
                "p_corridor_congestion": bn.query("CorridorCongestion", evidence)[True],
                "p_class_disruption": bn.query("ClassDisruption", evidence)[True],
                "p_sensor_fault": bn.query("SensorFault", evidence)[True],
            }
        )
    return rows


def evaluate_hmm(
    qualities: Sequence[float] = (0.45, 0.60, 0.75, 0.90, 1.00),
    sequences: int = 350,
    length: int = 10,
    seed: int = 370,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    summary_rows: List[Dict[str, object]] = []
    step_rows: List[Dict[str, object]] = []

    for quality in qualities:
        rng = Random(seed + round(quality * 1000))
        hmm = build_occupancy_hmm(sensor_quality=quality)
        correct_by_step = [0 for _ in range(length)]
        posterior_true_by_step: List[List[float]] = [[] for _ in range(length)]
        confidence_by_step: List[List[float]] = [[] for _ in range(length)]
        log_likelihoods: List[float] = []

        for _ in range(sequences):
            hidden, observations = hmm.simulate(length, rng)
            forward = hmm.forward(observations)
            log_likelihoods.append(forward.log_likelihood)
            for step, (true_state, belief) in enumerate(zip(hidden, forward.beliefs)):
                predicted = max(belief, key=belief.get)
                correct_by_step[step] += int(predicted == true_state)
                posterior_true_by_step[step].append(float(belief[true_state]))
                confidence_by_step[step].append(max(float(v) for v in belief.values()))

        accuracies = [correct / sequences for correct in correct_by_step]
        true_posteriors = [mean(values) for values in posterior_true_by_step]
        confidences = [mean(values) for values in confidence_by_step]
        summary_rows.append(
            {
                "sensor_quality": quality,
                "mean_filtering_accuracy": mean(accuracies),
                "final_step_accuracy": accuracies[-1],
                "mean_true_state_posterior": mean(true_posteriors),
                "final_mean_confidence": confidences[-1],
                "mean_log_likelihood": mean(log_likelihoods),
                "sequences": sequences,
                "sequence_length": length,
            }
        )
        for step in range(length):
            step_rows.append(
                {
                    "sensor_quality": quality,
                    "observations_incorporated": step + 1,
                    "filtering_accuracy": accuracies[step],
                    "mean_true_state_posterior": true_posteriors[step],
                    "mean_max_confidence": confidences[step],
                }
            )
    return summary_rows, step_rows


def evaluate_mdp() -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    policy_rows: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []
    aggressive = {"ROUTE_ADVISORY", "DEPLOY_SHUTTLE", "REASSIGN_ROOM"}

    for key, profile in REWARD_PROFILES.items():
        mdp = build_intervention_mdp(key)
        result = mdp.value_iteration()
        action_counts = Counter(result.policy.values())
        for state, action in result.policy.items():
            risk, trust = state.split("|")
            policy_rows.append(
                {
                    "reward_profile": key,
                    "profile_label": profile.name,
                    "state": state,
                    "risk": risk,
                    "trust": trust,
                    "optimal_action": action,
                    "utility": result.utilities[state],
                }
            )
        summary_rows.append(
            {
                "reward_profile": key,
                "profile_label": profile.name,
                "value_iterations": result.iterations,
                "final_residual": result.residual,
                "aggressive_policy_states": sum(action_counts[a] for a in aggressive),
                "verify_policy_states": action_counts["VERIFY"],
                "monitor_policy_states": action_counts["MONITOR"],
                "utility_low_high_trust": result.utilities["LOW|HIGH_TRUST"],
                "utility_moderate_high_trust": result.utilities["MODERATE|HIGH_TRUST"],
                "utility_high_high_trust": result.utilities["HIGH|HIGH_TRUST"],
            }
        )
    return policy_rows, summary_rows


def evaluate_integrated_scenarios(context: CampusContext) -> List[Dict[str, object]]:
    bn = build_bayesian_network(context.timetable_priors())
    mdp_result = build_intervention_mdp("balanced").value_iteration()
    rows: List[Dict[str, object]] = []

    for scenario in INTEGRATED_SCENARIOS:
        slot = context.slot(scenario.day, scenario.period)
        evidence: Dict[str, bool] = {
            "Rain": scenario.rain,
            "PeakPeriod": slot.peak_period,
            "HighScheduledLoad": slot.high_scheduled_load,
            "HighSensorReading": scenario.high_sensor_reading,
        }
        if scenario.sensor_fault is not None:
            evidence["SensorFault"] = scenario.sensor_fault
        if scenario.network_degraded is not None:
            evidence["NetworkDegraded"] = scenario.network_degraded

        p_congestion = bn.query("CorridorCongestion", evidence)[True]
        p_disruption = bn.query("ClassDisruption", evidence)[True]
        p_sensor_fault = bn.query("SensorFault", evidence)[True]

        initial = context.initial_occupancy_distribution(slot)
        hmm = build_occupancy_hmm(sensor_quality=0.90, initial=initial)
        forward = hmm.forward(scenario.observations)
        final_belief = forward.beliefs[-1]
        p_hmm_high = final_belief["High"] + final_belief["Critical"]
        confidence = max(final_belief.values())
        mdp_state, risk_score, high_trust = map_probabilities_to_mdp_state(
            p_congestion,
            p_disruption,
            p_hmm_high,
            p_sensor_fault,
            confidence,
        )
        action = mdp_result.policy[mdp_state]
        rows.append(
            {
                "scenario": scenario.name,
                "description": scenario.description,
                "slot": f"{scenario.day} {scenario.period}",
                "scheduled_enrolment": slot.scheduled_enrolment,
                "session_count": slot.session_count,
                "locations": "; ".join(slot.locations),
                "observations": " -> ".join(scenario.observations),
                "p_congestion": p_congestion,
                "p_disruption": p_disruption,
                "p_sensor_fault": p_sensor_fault,
                "hmm_low": final_belief["Low"],
                "hmm_moderate": final_belief["Moderate"],
                "hmm_high": final_belief["High"],
                "hmm_critical": final_belief["Critical"],
                "hmm_high_risk": p_hmm_high,
                "hmm_confidence": confidence,
                "risk_score": risk_score,
                "mdp_state": mdp_state,
                "trust_high": high_trust,
                "recommended_action": action,
                "explanation": _action_explanation(action, slot.scheduled_enrolment, risk_score, high_trust),
            }
        )
    return rows


def _action_explanation(action: str, scheduled_enrolment: int, risk_score: float, high_trust: bool) -> str:
    trust_text = "trusted" if high_trust else "low-confidence"
    action_text = {
        "MONITOR": "continue monitoring without disrupting teaching",
        "VERIFY": "verify the occupancy sensor before committing resources",
        "ROUTE_ADVISORY": "send an Assignment 1 route advisory around the academic core",
        "DEPLOY_SHUTTLE": "dispatch the campus shuttle to reduce transition pressure",
        "REASSIGN_ROOM": "request an Assignment 2 room reassignment for the affected session",
    }[action]
    return (
        f"With {scheduled_enrolment} students scheduled, fused risk={risk_score:.2f} and "
        f"{trust_text} evidence, the optimal balanced-policy action is to {action_text}."
    )


def _format_evidence(evidence: Mapping[str, bool]) -> str:
    if not evidence:
        return "none"
    return "; ".join(f"{name}={value}" for name, value in evidence.items())


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
