"""Generate figures for the Assignment 3 technical report."""

from __future__ import annotations

import csv
from pathlib import Path
from textwrap import fill
from typing import Dict, List

import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.patches import FancyBboxPatch

from .scenario import BN_VARIABLE_LABELS


def generate_all(project_root: str | Path) -> None:
    root = Path(project_root)
    figures = root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    results = root / "results"

    draw_architecture(figures / "architecture.png")
    draw_bayesian_network(figures / "bayesian_network.png")
    draw_hmm(figures / "hmm_model.png")
    draw_bn_sensitivity(results / "bayesian_sensitivity.csv", figures / "bayesian_sensitivity.png")
    draw_hmm_quality(
        results / "hmm_quality_summary.csv",
        results / "hmm_accuracy_by_step.csv",
        figures / "hmm_observation_quality.png",
    )
    draw_mdp_policy(results / "mdp_policy.csv", figures / "mdp_policy.png")
    draw_mdp_sensitivity(results / "mdp_reward_summary.csv", figures / "mdp_reward_sensitivity.png")
    draw_integrated(results / "integrated_scenarios.csv", figures / "integrated_scenarios.png")


def draw_architecture(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 5.8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")

    boxes = [
        (0.4, 2.0, 2.0, 2.1, "Assignments 1-2\nCampus graph + timetable\n41 locations, 39 sessions"),
        (3.0, 3.25, 2.0, 1.65, "Bayesian Network\nCausal risk inference\n12 variables"),
        (3.0, 0.85, 2.0, 1.65, "Hidden Markov Model\nTemporal occupancy tracking\nForward Algorithm"),
        (5.8, 2.0, 2.0, 2.1, "Trust-aware fusion\nRisk score + evidence confidence\nExplainable MDP state"),
        (8.6, 2.0, 2.0, 2.1, "Markov Decision Process\nValue Iteration\nLong-term policy"),
        (11.0, 2.0, 0.8, 2.1, "Action\nMonitor\nVerify\nReroute\nShuttle\nRoom"),
    ]
    for x, y, w, h, text in boxes:
        patch = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08", linewidth=1.5, facecolor="#edf3f8"
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9.4)

    arrows = [
        ((2.4, 3.15), (3.0, 4.05)),
        ((2.4, 2.95), (3.0, 1.65)),
        ((5.0, 4.05), (5.8, 3.3)),
        ((5.0, 1.65), (5.8, 2.8)),
        ((7.8, 3.05), (8.6, 3.05)),
        ((10.6, 3.05), (11.0, 3.05)),
    ]
    for start, end in arrows:
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="->", lw=1.6))

    ax.text(6, 5.55, "Trust-Aware Campus Assistant: Assignment 3 Architecture", ha="center", fontsize=15, weight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def draw_bayesian_network(path: Path) -> None:
    graph = nx.DiGraph()
    edges = [
        ("Rain", "ShuttleDelay"),
        ("PeakPeriod", "ShuttleDelay"),
        ("HighScheduledLoad", "HighAttendance"),
        ("ShuttleDelay", "HighAttendance"),
        ("Rain", "HighAttendance"),
        ("HighScheduledLoad", "HighOccupancy"),
        ("HighAttendance", "HighOccupancy"),
        ("HighOccupancy", "CorridorCongestion"),
        ("PeakPeriod", "CorridorCongestion"),
        ("Rain", "CorridorCongestion"),
        ("HighOccupancy", "HighSensorReading"),
        ("SensorFault", "HighSensorReading"),
        ("Rain", "NetworkDegraded"),
        ("NetworkDegraded", "AlertDelayed"),
        ("CorridorCongestion", "ClassDisruption"),
        ("AlertDelayed", "ClassDisruption"),
        ("ShuttleDelay", "ClassDisruption"),
    ]
    graph.add_edges_from(edges)
    positions = {
        "Rain": (0.4, 3.5),
        "PeakPeriod": (0.4, 2.3),
        "HighScheduledLoad": (0.4, 1.0),
        "SensorFault": (3.5, 0.1),
        "ShuttleDelay": (2.3, 3.3),
        "HighAttendance": (2.3, 1.7),
        "NetworkDegraded": (2.3, 4.6),
        "HighOccupancy": (4.3, 1.7),
        "HighSensorReading": (5.6, 0.45),
        "CorridorCongestion": (6.0, 2.6),
        "AlertDelayed": (4.3, 4.6),
        "ClassDisruption": (8.0, 3.4),
    }
    labels = {name: fill(BN_VARIABLE_LABELS[name], 19) for name in graph.nodes}
    fig, ax = plt.subplots(figsize=(13.5, 7.3))
    nx.draw_networkx_edges(graph, positions, ax=ax, arrows=True, arrowstyle="-|>", arrowsize=18, width=1.4, connectionstyle="arc3,rad=0.04")
    root_nodes = {"Rain", "PeakPeriod", "HighScheduledLoad", "SensorFault"}
    observed_nodes = {"HighSensorReading"}
    colors = [
        "#dbeafe" if node in root_nodes else "#fdecc8" if node in observed_nodes else "#e9f4e5"
        for node in graph.nodes
    ]
    nx.draw_networkx_nodes(graph, positions, ax=ax, node_size=3200, node_color=colors, edgecolors="#425466", linewidths=1.4)
    nx.draw_networkx_labels(graph, positions, labels=labels, ax=ax, font_size=8.4)
    ax.set_title("Bayesian Network: causal uncertainty and sensor trust", fontsize=15, weight="bold")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def draw_hmm(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")
    states = ["Low", "Moderate", "High", "Critical"]
    xs = [1.3, 4.2, 7.1, 10.0]
    for x, state in zip(xs, states):
        circle = plt.Circle((x, 3.7), 0.72, facecolor="#e9f4e5", edgecolor="#425466", linewidth=1.5)
        ax.add_patch(circle)
        ax.text(x, 3.7, state, ha="center", va="center", fontsize=11, weight="bold")
        ax.annotate("", xy=(x + 0.54, 4.23), xytext=(x - 0.54, 4.23), arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-0.75", lw=1.1))
    for left, right in zip(xs, xs[1:]):
        ax.annotate("", xy=(right - 0.75, 3.85), xytext=(left + 0.75, 3.85), arrowprops=dict(arrowstyle="->", lw=1.5))
        ax.annotate("", xy=(left + 0.75, 3.45), xytext=(right - 0.75, 3.45), arrowprops=dict(arrowstyle="->", lw=1.0, linestyle="--"))

    observations = ["Quiet", "Busy", "Overloaded"]
    obs_x = [2.4, 6.0, 9.5]
    for x, obs in zip(obs_x, observations):
        patch = FancyBboxPatch((x - 0.75, 0.65), 1.5, 0.75, boxstyle="round,pad=0.05", facecolor="#fdecc8", edgecolor="#425466")
        ax.add_patch(patch)
        ax.text(x, 1.02, obs, ha="center", va="center", fontsize=10)
    for x in xs:
        for ox in obs_x:
            if abs(x - ox) < 3.4:
                ax.annotate("", xy=(ox, 1.42), xytext=(x, 2.95), arrowprops=dict(arrowstyle="->", lw=0.7, alpha=0.45))

    ax.text(6, 5.5, "Hidden Markov Model: actual academic-core occupancy is hidden", ha="center", fontsize=15, weight="bold")
    ax.text(6, 0.18, "Observed evidence fuses Wi-Fi counts, turnstiles, and occupancy sensors; quality controls emission reliability.", ha="center", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def draw_bn_sensitivity(csv_path: Path, path: Path) -> None:
    rows = _read_csv(csv_path)
    labels = [row["scenario"].split(" ", 1)[1] for row in rows]
    x = range(len(rows))
    width = 0.25
    fig, ax = plt.subplots(figsize=(13, 6.4))
    ax.bar([i - width for i in x], [float(r["p_high_occupancy"]) for r in rows], width, label="High occupancy")
    ax.bar(list(x), [float(r["p_corridor_congestion"]) for r in rows], width, label="Corridor congestion")
    ax.bar([i + width for i in x], [float(r["p_class_disruption"]) for r in rows], width, label="Class disruption")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Posterior probability")
    ax.set_xticks(list(x), [fill(label, 18) for label in labels], rotation=16, ha="right")
    ax.set_title("Bayesian sensitivity to timetable, weather, sensor trust, and communications evidence", weight="bold")
    ax.legend(ncol=3, loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def draw_hmm_quality(summary_csv: Path, steps_csv: Path, path: Path) -> None:
    summary = _read_csv(summary_csv)
    steps = _read_csv(steps_csv)
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    qualities = [float(r["sensor_quality"]) for r in summary]
    ax.plot(qualities, [float(r["mean_filtering_accuracy"]) for r in summary], marker="o", label="Mean filtering accuracy")
    ax.plot(qualities, [float(r["final_step_accuracy"]) for r in summary], marker="s", label="Final-step accuracy")
    ax.plot(qualities, [float(r["mean_true_state_posterior"]) for r in summary], marker="^", label="Mean posterior on true state")
    ax.set_xlabel("Observation quality")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.set_title("HMM performance improves as occupancy observations become more reliable", weight="bold")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Separate figure showing additional observations; stored alongside first.
    second_path = path.with_name("hmm_accuracy_over_time.png")
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    for quality in (0.45, 0.75, 1.0):
        subset = [r for r in steps if abs(float(r["sensor_quality"]) - quality) < 1e-9]
        ax.plot(
            [int(r["observations_incorporated"]) for r in subset],
            [float(r["mean_true_state_posterior"]) for r in subset],
            marker="o",
            label=f"quality={quality:.2f}",
        )
    ax.set_xlabel("Observations incorporated")
    ax.set_ylabel("Mean posterior probability of the true state")
    ax.set_ylim(0, 1)
    ax.set_title("Forward filtering belief as new observations arrive", weight="bold")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(second_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def draw_mdp_policy(csv_path: Path, path: Path) -> None:
    rows = [r for r in _read_csv(csv_path) if r["reward_profile"] == "balanced"]
    risk_order = ["LOW", "MODERATE", "HIGH"]
    trust_order = ["LOW_TRUST", "HIGH_TRUST"]
    actions = {r["state"]: r["optimal_action"].replace("_", " ") for r in rows}
    utilities = {r["state"]: float(r["utility"]) for r in rows}

    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    ax.axis("off")
    table_data = []
    for risk in risk_order:
        table_data.append([
            f"{actions[f'{risk}|{trust}']}\nU={utilities[f'{risk}|{trust}']:.2f}"
            for trust in trust_order
        ])
    table = ax.table(
        cellText=table_data,
        rowLabels=["Low risk", "Moderate risk", "High risk"],
        colLabels=["Low-confidence evidence", "High-confidence evidence"],
        cellLoc="center",
        loc="center",
        bbox=[0.06, 0.08, 0.9, 0.78],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.8)
    ax.set_title("Balanced Value-Iteration policy: action changes with both risk and trust", fontsize=14, weight="bold", pad=18)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def draw_mdp_sensitivity(csv_path: Path, path: Path) -> None:
    rows = _read_csv(csv_path)
    labels = [r["profile_label"] for r in rows]
    x = range(len(rows))
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    ax.bar(x, [int(r["aggressive_policy_states"]) for r in rows], label="States choosing operational intervention")
    ax.bar(x, [int(r["verify_policy_states"]) for r in rows], bottom=[int(r["aggressive_policy_states"]) for r in rows], label="States choosing verification")
    ax.set_xticks(list(x), labels)
    ax.set_ylabel("Number of the six non-terminal states")
    ax.set_ylim(0, 6.5)
    ax.set_title("Reward design changes the optimal MDP policy", weight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def draw_integrated(csv_path: Path, path: Path) -> None:
    rows = _read_csv(csv_path)
    labels = [r["scenario"].split(" ", 1)[1] for r in rows]
    scores = [float(r["risk_score"]) for r in rows]
    actions = [r["recommended_action"].replace("_", " ") for r in rows]
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    bars = ax.bar(range(len(rows)), scores)
    ax.axhline(0.30, linestyle="--", linewidth=1, label="Moderate threshold")
    ax.axhline(0.57, linestyle=":", linewidth=1.4, label="High threshold")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Fused risk score")
    ax.set_xticks(range(len(rows)), [fill(label, 18) for label in labels])
    ax.set_title("End-to-end scenarios: timetable + BN + HMM + MDP", weight="bold")
    for bar, action in zip(bars, actions):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.025, fill(action, 15), ha="center", va="bottom", fontsize=8.5)
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.22)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))
