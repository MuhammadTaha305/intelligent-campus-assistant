"""Campus map visualization used by the report and demonstration."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import matplotlib.pyplot as plt

from .models import CampusGraph


def plot_campus(graph: CampusGraph, output_path: Path, highlighted_path: Optional[Sequence[str]] = None) -> None:
    fig, ax = plt.subplots(figsize=(13, 9))
    highlighted = set(zip(highlighted_path or [], (highlighted_path or [])[1:]))
    highlighted |= {(b, a) for a, b in highlighted}

    drawn = set()
    for edge in graph.connections.values():
        undirected_key = tuple(sorted((edge.source, edge.target)))
        if undirected_key in drawn:
            continue
        drawn.add(undirected_key)
        a = graph.locations[edge.source]
        b = graph.locations[edge.target]
        is_path = (edge.source, edge.target) in highlighted
        ax.plot(
            [a.x, b.x], [a.y, b.y],
            linewidth=2.8 if is_path else 0.7,
            alpha=0.95 if is_path else 0.40,
            zorder=1,
        )

    for location in graph.locations.values():
        ax.scatter(location.x, location.y, s=42, zorder=3)
        ax.text(location.x + 8, location.y + 7, location.name, fontsize=7.3, zorder=4)

    ax.set_title("Smart University Campus - Assignment 1 Navigation Environment")
    ax.set_xlabel("Campus x-coordinate (m, schematic)")
    ax.set_ylabel("Campus y-coordinate (m, schematic)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linewidth=0.3, alpha=0.35)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
