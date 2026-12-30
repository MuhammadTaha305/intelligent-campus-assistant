"""Campus-specific Bayesian Network, HMM, and MDP model builders."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Dict, Mapping, Tuple

from .bayes import BayesianNetwork, binary_node
from .hmm import HiddenMarkovModel
from .mdp import MarkovDecisionProcess


BN_VARIABLE_LABELS: Mapping[str, str] = {
    "Rain": "Rain or severe weather",
    "PeakPeriod": "Peak class-transition period",
    "HighScheduledLoad": "High load in the Assignment 2 timetable",
    "ShuttleDelay": "Campus shuttle delay",
    "HighAttendance": "High realised student attendance",
    "HighOccupancy": "High true academic-core occupancy",
    "CorridorCongestion": "Congested academic-core corridors",
    "SensorFault": "Occupancy sensor fault",
    "HighSensorReading": "High occupancy sensor reading",
    "NetworkDegraded": "Degraded campus network",
    "AlertDelayed": "Delayed route or safety alert",
    "ClassDisruption": "Teaching disruption",
}


@dataclass(frozen=True)
class RewardProfile:
    name: str
    disruption_penalty: float
    stabilised_reward: float
    action_cost_multiplier: float
    unnecessary_action_multiplier: float


REWARD_PROFILES: Mapping[str, RewardProfile] = {
    "balanced": RewardProfile("Balanced operations", -38.0, 14.0, 1.0, 1.0),
    "safety_first": RewardProfile("Safety-first", -65.0, 18.0, 0.75, 0.7),
    "budget_constrained": RewardProfile("Budget-constrained", -30.0, 11.0, 1.65, 1.4),
}


def build_bayesian_network(priors: Mapping[str, float] | None = None) -> BayesianNetwork:
    """Build the 12-variable trust-aware campus Bayesian Network."""

    priors = dict(priors or {})
    p_high_load = float(priors.get("p_high_scheduled_load", 0.28))
    p_peak = float(priors.get("p_peak_period", 0.32))
    p_rain = float(priors.get("p_rain", 0.20))
    p_sensor_fault = float(priors.get("p_sensor_fault", 0.09))
    for label, probability in {
        "p_high_scheduled_load": p_high_load,
        "p_peak_period": p_peak,
        "p_rain": p_rain,
        "p_sensor_fault": p_sensor_fault,
    }.items():
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f"{label} must be in [0, 1].")

    shuttle_delay = {
        (rain, peak): min(0.95, 0.06 + 0.28 * rain + 0.15 * peak + 0.08 * rain * peak)
        for rain, peak in product((False, True), repeat=2)
    }

    high_attendance: Dict[Tuple[bool, bool, bool], float] = {}
    for high_load, delayed, rain in product((False, True), repeat=3):
        probability = 0.28 + 0.50 * high_load - 0.17 * delayed - 0.08 * rain
        high_attendance[(high_load, delayed, rain)] = min(0.95, max(0.05, probability))

    high_occupancy = {
        (False, False): 0.07,
        (False, True): 0.34,
        (True, False): 0.54,
        (True, True): 0.91,
    }

    congestion: Dict[Tuple[bool, bool, bool], float] = {}
    for occupancy, peak, rain in product((False, True), repeat=3):
        probability = 0.045 + 0.57 * occupancy + 0.18 * peak + 0.13 * rain
        if occupancy and peak:
            probability += 0.07
        congestion[(occupancy, peak, rain)] = min(0.97, probability)

    sensor_reading = {
        (False, False): 0.08,
        (True, False): 0.92,
        (False, True): 0.48,
        (True, True): 0.62,
    }

    network_degraded = {(False,): 0.07, (True,): 0.30}
    alert_delayed = {(False,): 0.06, (True,): 0.58}

    disruption: Dict[Tuple[bool, bool, bool], float] = {}
    for congested, alert_delay, shuttle_delay_value in product((False, True), repeat=3):
        probability = 0.02 + 0.47 * congested + 0.22 * alert_delay + 0.17 * shuttle_delay_value
        if congested and alert_delay:
            probability += 0.06
        disruption[(congested, alert_delay, shuttle_delay_value)] = min(0.96, probability)

    return BayesianNetwork(
        [
            binary_node("Rain", (), p_rain),
            binary_node("PeakPeriod", (), p_peak),
            binary_node("HighScheduledLoad", (), p_high_load),
            binary_node("ShuttleDelay", ("Rain", "PeakPeriod"), shuttle_delay),
            binary_node(
                "HighAttendance",
                ("HighScheduledLoad", "ShuttleDelay", "Rain"),
                high_attendance,
            ),
            binary_node(
                "HighOccupancy",
                ("HighScheduledLoad", "HighAttendance"),
                high_occupancy,
            ),
            binary_node(
                "CorridorCongestion",
                ("HighOccupancy", "PeakPeriod", "Rain"),
                congestion,
            ),
            binary_node("SensorFault", (), p_sensor_fault),
            binary_node(
                "HighSensorReading",
                ("HighOccupancy", "SensorFault"),
                sensor_reading,
            ),
            binary_node("NetworkDegraded", ("Rain",), network_degraded),
            binary_node("AlertDelayed", ("NetworkDegraded",), alert_delayed),
            binary_node(
                "ClassDisruption",
                ("CorridorCongestion", "AlertDelayed", "ShuttleDelay"),
                disruption,
            ),
        ]
    )


def build_occupancy_hmm(
    sensor_quality: float = 0.90,
    initial: Mapping[str, float] | None = None,
) -> HiddenMarkovModel:
    """Build the four-state academic-core occupancy HMM.

    ``sensor_quality`` blends the calibrated emission matrix with an uninformative
    uniform sensor.  It therefore changes observation quality without changing
    the hidden campus dynamics.
    """

    if not 0.0 <= sensor_quality <= 1.0:
        raise ValueError("sensor_quality must be in [0, 1].")

    states = ("Low", "Moderate", "High", "Critical")
    observations = ("Quiet", "Busy", "Overloaded")
    initial_distribution = dict(
        initial
        or {"Low": 0.25, "Moderate": 0.38, "High": 0.27, "Critical": 0.10}
    )
    transition = {
        "Low": {"Low": 0.56, "Moderate": 0.31, "High": 0.10, "Critical": 0.03},
        "Moderate": {"Low": 0.17, "Moderate": 0.50, "High": 0.26, "Critical": 0.07},
        "High": {"Low": 0.05, "Moderate": 0.23, "High": 0.50, "Critical": 0.22},
        "Critical": {"Low": 0.02, "Moderate": 0.12, "High": 0.34, "Critical": 0.52},
    }
    calibrated = {
        "Low": {"Quiet": 0.88, "Busy": 0.10, "Overloaded": 0.02},
        "Moderate": {"Quiet": 0.20, "Busy": 0.66, "Overloaded": 0.14},
        "High": {"Quiet": 0.05, "Busy": 0.43, "Overloaded": 0.52},
        "Critical": {"Quiet": 0.02, "Busy": 0.16, "Overloaded": 0.82},
    }
    uniform = 1.0 / len(observations)
    emission = {
        state: {
            observation: sensor_quality * calibrated[state][observation]
            + (1.0 - sensor_quality) * uniform
            for observation in observations
        }
        for state in states
    }
    return HiddenMarkovModel(states, observations, initial_distribution, transition, emission)


RISK_LEVELS = ("LOW", "MODERATE", "HIGH")
TRUST_LEVELS = ("LOW_TRUST", "HIGH_TRUST")
MDP_ACTIONS = ("MONITOR", "VERIFY", "ROUTE_ADVISORY", "DEPLOY_SHUTTLE", "REASSIGN_ROOM")
TERMINAL_STATES = ("STABILISED", "DISRUPTED")


def build_intervention_mdp(
    profile: str | RewardProfile = "balanced",
    *,
    discount: float = 0.94,
) -> MarkovDecisionProcess:
    """Build the trust-aware academic-core intervention MDP."""

    if isinstance(profile, str):
        try:
            reward_profile = REWARD_PROFILES[profile]
        except KeyError as exc:
            raise KeyError(f"Unknown reward profile {profile!r}.") from exc
    else:
        reward_profile = profile

    states = tuple(f"{risk}|{trust}" for risk in RISK_LEVELS for trust in TRUST_LEVELS) + TERMINAL_STATES
    transitions: Dict[str, Dict[str, Dict[str, float]]] = {}

    for risk in RISK_LEVELS:
        for trust in TRUST_LEVELS:
            state = f"{risk}|{trust}"
            transitions[state] = {
                action: _action_transitions(risk, trust, action) for action in MDP_ACTIONS
            }

    action_cost = {
        "MONITOR": 0.2,
        "VERIFY": 1.2,
        "ROUTE_ADVISORY": 2.6,
        "DEPLOY_SHUTTLE": 6.0,
        "REASSIGN_ROOM": 10.0,
    }
    state_cost = {"LOW": -0.5, "MODERATE": -3.2, "HIGH": -9.0}
    aggression = {
        "MONITOR": 0,
        "VERIFY": 0,
        "ROUTE_ADVISORY": 1,
        "DEPLOY_SHUTTLE": 2,
        "REASSIGN_ROOM": 3,
    }

    def reward(state: str, action: str, next_state: str) -> float:
        if state in TERMINAL_STATES:
            return 0.0
        risk, trust = state.split("|")
        value = state_cost[risk] - reward_profile.action_cost_multiplier * action_cost[action]
        if risk == "LOW" and aggression[action] > 0:
            value -= reward_profile.unnecessary_action_multiplier * 1.8 * aggression[action]
        if trust == "LOW_TRUST" and aggression[action] > 0:
            value -= reward_profile.unnecessary_action_multiplier * 1.1 * aggression[action]
        if action == "VERIFY" and trust == "HIGH_TRUST":
            value -= 1.6
        if next_state == "STABILISED":
            value += reward_profile.stabilised_reward
        elif next_state == "DISRUPTED":
            value += reward_profile.disruption_penalty
        return value

    return MarkovDecisionProcess(
        states=states,
        actions=MDP_ACTIONS,
        transitions=transitions,
        reward=reward,
        terminal_states=TERMINAL_STATES,
        discount=discount,
    )


def _action_transitions(risk: str, trust: str, action: str) -> Dict[str, float]:
    """Construct one interpretable transition row for the intervention MDP."""

    risk_index = RISK_LEVELS.index(risk)
    high_trust = trust == "HIGH_TRUST"

    terminal_stabilised = {
        "MONITOR": (0.16, 0.07, 0.01),
        "VERIFY": (0.12, 0.08, 0.03),
        "ROUTE_ADVISORY": (0.28, 0.22, 0.12),
        "DEPLOY_SHUTTLE": (0.36, 0.34, 0.23),
        "REASSIGN_ROOM": (0.38, 0.34, 0.35),
    }[action][risk_index]
    terminal_disrupted = {
        "MONITOR": (0.01, 0.09, 0.30),
        "VERIFY": (0.01, 0.07, 0.20),
        "ROUTE_ADVISORY": (0.01, 0.05, 0.13),
        "DEPLOY_SHUTTLE": (0.01, 0.03, 0.08),
        "REASSIGN_ROOM": (0.01, 0.02, 0.05),
    }[action][risk_index]

    if not high_trust and action in {"ROUTE_ADVISORY", "DEPLOY_SHUTTLE", "REASSIGN_ROOM"}:
        # An uncertain diagnosis makes a targeted intervention less effective.
        terminal_stabilised *= 0.78
        terminal_disrupted = min(0.40, terminal_disrupted + 0.025)

    remaining = 1.0 - terminal_stabilised - terminal_disrupted

    # Risk movement among non-terminal states.
    improvement = {
        "MONITOR": 0.08,
        "VERIFY": 0.10,
        "ROUTE_ADVISORY": 0.45,
        "DEPLOY_SHUTTLE": 0.61,
        "REASSIGN_ROOM": 0.68,
    }[action]
    worsening = {
        "MONITOR": 0.24,
        "VERIFY": 0.16,
        "ROUTE_ADVISORY": 0.10,
        "DEPLOY_SHUTTLE": 0.06,
        "REASSIGN_ROOM": 0.04,
    }[action]
    if high_trust:
        improvement += 0.05 if action not in {"MONITOR", "VERIFY"} else 0.0
    else:
        worsening += 0.05 if action not in {"VERIFY"} else 0.0

    improvement = min(improvement, 0.82)
    worsening = min(worsening, 0.42)
    stay = max(0.0, 1.0 - improvement - worsening)

    risk_weights: Dict[str, float] = {level: 0.0 for level in RISK_LEVELS}
    lower = RISK_LEVELS[max(0, risk_index - 1)]
    higher = RISK_LEVELS[min(len(RISK_LEVELS) - 1, risk_index + 1)]
    risk_weights[lower] += improvement
    risk_weights[risk] += stay
    risk_weights[higher] += worsening

    # Trust transition. Verification is designed to be the best way to turn a
    # low-confidence estimate into a high-confidence state.
    if action == "VERIFY":
        p_high_trust = 0.93 if high_trust else 0.82
    else:
        p_high_trust = 0.91 if high_trust else 0.22

    distribution: Dict[str, float] = {
        "STABILISED": terminal_stabilised,
        "DISRUPTED": terminal_disrupted,
    }
    for next_risk, risk_weight in risk_weights.items():
        distribution[f"{next_risk}|HIGH_TRUST"] = distribution.get(
            f"{next_risk}|HIGH_TRUST", 0.0
        ) + remaining * risk_weight * p_high_trust
        distribution[f"{next_risk}|LOW_TRUST"] = distribution.get(
            f"{next_risk}|LOW_TRUST", 0.0
        ) + remaining * risk_weight * (1.0 - p_high_trust)

    # Numerical cleanup.
    total = sum(distribution.values())
    return {state: probability / total for state, probability in distribution.items() if probability > 0.0}


def map_probabilities_to_mdp_state(
    congestion_probability: float,
    disruption_probability: float,
    hmm_high_risk_probability: float,
    sensor_fault_probability: float,
    hmm_confidence: float,
) -> Tuple[str, float, bool]:
    """Fuse BN and HMM outputs into an MDP state and explainable score."""

    score = (
        0.44 * congestion_probability
        + 0.26 * disruption_probability
        + 0.30 * hmm_high_risk_probability
    )
    if score < 0.30:
        risk = "LOW"
    elif score < 0.57:
        risk = "MODERATE"
    else:
        risk = "HIGH"

    high_trust = sensor_fault_probability < 0.32 and hmm_confidence >= 0.50
    trust = "HIGH_TRUST" if high_trust else "LOW_TRUST"
    return f"{risk}|{trust}", score, high_trust
