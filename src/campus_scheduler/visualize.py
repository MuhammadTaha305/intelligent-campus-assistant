"""Figures for the Assignment 2 report."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .models import Assignment, TimetableProblem  # noqa: E402


def _save(fig, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# The timetable itself
# ---------------------------------------------------------------------------


def plot_timetable(
    problem: TimetableProblem,
    solution: Dict[str, Assignment],
    output_path: Path,
    title: str = "Smart University Campus - generated weekly timetable",
) -> None:
    """Render the solved timetable as a day x period grid."""

    days = list(dict.fromkeys(s.day for s in problem.slots))
    periods = list(dict.fromkeys(s.period for s in problem.slots))
    cell: Dict[tuple, List[str]] = {}

    for session in problem.sessions:
        value = solution.get(session.key)
        if value is None:
            continue
        slot = problem.slot_by_index[value.slot_index]
        room = problem.room_by_code[value.room_code]
        label = f"{session.course_code} {'LAB' if session.kind == 'lab' else ''}".strip()
        cell.setdefault((slot.day, slot.period), []).append(
            f"{label} | {'+'.join(session.groups)} | {room.code}"
        )

    fig, ax = plt.subplots(figsize=(2.9 * len(days) + 1.6, 1.55 * len(periods) + 1.8))
    ax.set_xlim(0, len(days))
    ax.set_ylim(0, len(periods))
    ax.invert_yaxis()

    for x in range(len(days) + 1):
        ax.axvline(x, linewidth=0.9, color="0.55")
    for y in range(len(periods) + 1):
        ax.axhline(y, linewidth=0.9, color="0.55")

    for di, day in enumerate(days):
        for pi, period in enumerate(periods):
            entries = sorted(cell.get((day, period), []))
            blocked = any(
                s.index in problem.blocked_slots
                for s in problem.slots if s.day == day and s.period == period
            )
            if blocked:
                ax.add_patch(plt.Rectangle((di, pi), 1, 1, color="0.85", zorder=0))
                ax.text(di + 0.5, pi + 0.5, "campus\nbreak", ha="center", va="center",
                        fontsize=8, style="italic", color="0.35")
                continue
            for k, entry in enumerate(entries[:5]):
                ax.text(di + 0.04, pi + 0.16 + 0.16 * k, entry, fontsize=6.6, va="center")
            if len(entries) > 5:
                ax.text(di + 0.04, pi + 0.16 + 0.16 * 5, f"+{len(entries) - 5} more",
                        fontsize=6.6, style="italic", va="center")

    ax.set_xticks([i + 0.5 for i in range(len(days))])
    ax.set_xticklabels(days, fontsize=11)
    ax.xaxis.set_ticks_position("top")
    label_by_period = {s.period: s.label for s in problem.slots}
    ax.set_yticks([i + 0.5 for i in range(len(periods))])
    ax.set_yticklabels([f"{p}\n{label_by_period[p]}" for p in periods], fontsize=9)
    ax.set_title(title, fontsize=13, pad=28)
    for spine in ax.spines.values():
        spine.set_visible(False)
    _save(fig, output_path)


# ---------------------------------------------------------------------------
# Optimisation comparisons
# ---------------------------------------------------------------------------


def _series(rows: Sequence[dict], instance: str, field: str):
    configs, values = [], []
    for row in rows:
        if row["instance"].startswith(instance):
            configs.append(str(row["config"]))
            raw = row[field]
            values.append(float(raw) if raw not in ("", None) else 0.0)
    return configs, values


def plot_optimisation_impact(rows: Sequence[dict], instance: str, output_path: Path) -> None:
    """Nodes, retractions and runtime per configuration on one instance."""

    configs, nodes = _series(rows, instance, "nodes_explored")
    _, retractions = _series(rows, instance, "value_retractions")
    _, runtime = _series(rows, instance, "runtime_ms")
    solved = [bool(r["solved"]) for r in rows if r["instance"].startswith(instance)]

    # Stacked vertically: the figure is placed at page width in the report, so a
    # tall layout keeps the bars and labels legible.
    fig, axes = plt.subplots(3, 1, figsize=(9.0, 10.2))
    for ax, values, title in zip(
        axes, (nodes, retractions, runtime),
        ("Nodes explored", "Value retractions", "Runtime (ms)"),
    ):
        colours = ["0.35" if ok else "0.75" for ok in solved]
        ax.bar(range(len(configs)), values, color=colours, width=0.62)
        ax.set_title(title, fontsize=12, pad=8)
        ax.set_xticks(range(len(configs)))
        ax.set_xticklabels(configs, fontsize=8.5, rotation=18, ha="right")
        ax.set_yscale("symlog")
        ax.grid(axis="y", linewidth=0.3, alpha=0.4)
        # Headroom so the value labels never collide with the title.
        ax.set_ylim(top=max(values + [1.0]) * 6)
        for i, (value, ok) in enumerate(zip(values, solved)):
            ax.text(i, value * 1.15, "budget" if not ok else f"{value:,.0f}",
                    ha="center", va="bottom", fontsize=8.4)

    fig.suptitle(f"Impact of CSP optimisation techniques - {instance} "
                 f"(light bars did not solve within budget)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig, output_path)


def plot_scaling(
    rows: Sequence[dict],
    instances: Sequence[str],
    output_path: Path,
    node_limit: int = 60_000,
    time_limit_s: float = 8.0,
) -> None:
    """Runtime of each configuration as instances get harder."""

    configs = list(dict.fromkeys(str(r["config"]) for r in rows))
    fig, ax = plt.subplots(figsize=(9.4, 7.0))
    for config in configs:
        xs, ys, marks = [], [], []
        for i, instance in enumerate(instances):
            match = [r for r in rows
                     if r["instance"].startswith(instance) and r["config"] == config]
            if not match:
                continue
            row = match[0]
            xs.append(i)
            ys.append(float(row["runtime_ms"]))
            marks.append(bool(row["solved"]))
        ax.plot(xs, ys, marker="o", markersize=5, linewidth=1.6, label=config)
        for x, y, ok in zip(xs, ys, marks):
            if not ok:
                ax.scatter([x], [y], marker="x", s=70, zorder=5, color="black")

    ax.set_xticks(range(len(instances)))
    ax.set_xticklabels(instances, fontsize=10)
    ax.set_yscale("log")
    ax.set_ylabel("Runtime (ms, log scale)")
    ax.set_xlabel("Instance, ordered by difficulty")
    ax.set_title("Runtime across the instance family\n"
                 f"(x marks a run that hit the {time_limit_s:.0f} s / "
                 f"{node_limit // 1000}k node budget)", fontsize=12)
    ax.grid(linewidth=0.3, alpha=0.4)
    ax.legend(fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, -0.42), ncol=2)
    fig.subplots_adjust(bottom=0.34)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_quality(rows: Sequence[dict], instance: str, output_path: Path) -> None:
    """Soft-objective breakdown of the timetables each configuration produced."""

    entries = [r for r in rows if r["instance"].startswith(instance) and r["solved"]]
    configs = [str(r["config"]).split(" ", 1)[0] for r in entries]
    walking = [float(r["cohort_walking_minutes"] or 0) for r in entries]
    gaps = [float(r["cohort_gap_periods"] or 0) for r in entries]
    overload = [float(r["daily_overload_sessions"] or 0) for r in entries]
    moves = [float(r["instructor_building_changes"] or 0) for r in entries]
    score = [float(r["quality_score"] or 0) for r in entries]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.0, 8.6))
    width = 0.6
    bottom = [0.0] * len(entries)
    for values, label in (
        (walking, "cohort walking (min)"),
        (gaps, "idle periods"),
        (overload, "overloaded sessions"),
        (moves, "instructor building changes"),
    ):
        ax1.bar(range(len(entries)), values, width, bottom=bottom, label=label)
        bottom = [b + v for b, v in zip(bottom, values)]
    ax1.set_xticks(range(len(entries)))
    ax1.set_xticklabels(configs, fontsize=9)
    ax1.set_title("Soft-objective components")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", linewidth=0.3, alpha=0.4)

    ax2.bar(range(len(entries)), score, width, color="0.4")
    ax2.set_xticks(range(len(entries)))
    ax2.set_xticklabels(configs, fontsize=9)
    ax2.set_ylim(0, 100)
    ax2.set_title("Quality score (higher is better)")
    ax2.grid(axis="y", linewidth=0.3, alpha=0.4)
    for i, value in enumerate(score):
        ax2.text(i, value + 1, f"{value:.1f}", ha="center", fontsize=8)

    fig.suptitle(f"Solution quality of feasible timetables - {instance}", fontsize=12.5)
    _save(fig, output_path)


def plot_constraint_ablation(rows: Sequence[dict], output_path: Path) -> None:
    """How the campus-specific constraints change search difficulty."""

    labels = {
        "I5": "I5 all constraints",
        "I8": "I8 no walking constraint",
        "I9": "I9 core constraints only",
    }
    configs = list(dict.fromkeys(str(r["config"]) for r in rows))
    fig, ax = plt.subplots(figsize=(9.6, 6.4))
    width = 0.26
    for offset, (prefix, label) in enumerate(labels.items()):
        values, solved = [], []
        for config in configs:
            match = [r for r in rows
                     if r["instance"].startswith(prefix) and r["config"] == config]
            values.append(float(match[0]["nodes_explored"]) if match else 0.0)
            solved.append(bool(match[0]["solved"]) if match else False)
        xs = [i + (offset - 1) * width for i in range(len(configs))]
        bars = ax.bar(xs, values, width, label=label)
        for bar, ok in zip(bars, solved):
            if not ok:
                bar.set_hatch("//")
                bar.set_alpha(0.55)

    ax.set_xticks(range(len(configs)))
    ax.set_xticklabels(configs, fontsize=8.5, rotation=18, ha="right")
    ax.set_yscale("symlog")
    ax.set_ylabel("Nodes explored")
    ax.set_ylim(top=max(
        float(r["nodes_explored"]) for r in rows
        if any(r["instance"].startswith(p) for p in labels)) * 20)
    ax.set_title("Constraint ablation on the 3-period instance\n"
                 "(hatched bars were censored at the 8,000 node budget)", fontsize=12)
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(axis="y", linewidth=0.3, alpha=0.4)
    _save(fig, output_path)


def plot_domain_reduction(before: Dict[str, int], after: Dict[str, int], output_path: Path) -> None:
    """Domain sizes before and after AC-3 preprocessing.

    Drawn horizontally: there is one bar per session variable, and horizontal
    bars keep the session keys readable at page width.
    """

    keys = sorted(before, key=lambda k: before[k])
    fig, ax = plt.subplots(figsize=(9.0, 0.23 * len(keys) + 1.6))
    ys = range(len(keys))
    ax.barh(ys, [before[k] for k in keys], 0.74, label="after unary filtering", color="0.74")
    ax.barh(ys, [after[k] for k in keys], 0.74, label="after AC-3", color="0.28")
    ax.set_yticks(list(ys))
    ax.set_yticklabels(keys, fontsize=7.6)
    ax.set_xlabel("Domain size (number of legal (slot, room, instructor) triples)")
    removed = sum(before.values()) - sum(after.values())
    ax.set_title(f"Effect of AC-3 preprocessing on domain sizes\n"
                 f"{removed:,} of {sum(before.values()):,} values removed "
                 f"({100 * removed / sum(before.values()):.1f}%)", fontsize=12)
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(axis="x", linewidth=0.3, alpha=0.4)
    ax.margins(y=0.01)
    _save(fig, output_path)
