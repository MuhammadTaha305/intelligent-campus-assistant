"""Core data structures for the Smart University Campus navigation engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class Location:
    """A campus location represented as a node in the state-space graph."""

    name: str
    x: float
    y: float
    zone: str
    category: str
    required_roles: FrozenSet[str] = frozenset()


@dataclass(frozen=True)
class Connection:
    """A directed campus connection.

    Bidirectional physical links are stored as two Connection objects. This keeps
    one-way links explicit and makes the transition model easy to inspect.
    """

    source: str
    target: str
    distance_m: float
    mode: str = "walkway"
    time_factor: float = 1.0
    accessible: bool = True
    required_roles: FrozenSet[str] = frozenset()
    emergency_only: bool = False
    label: str = ""


@dataclass(frozen=True)
class UserProfile:
    """Navigation requirements supplied by a user or operational role."""

    name: str
    role: str
    speed_mps: float
    requires_accessible: bool = False
    can_use_emergency_routes: bool = False


@dataclass(frozen=True)
class Scenario:
    """Dynamic conditions applied to the same reusable campus environment."""

    name: str
    start: str
    goal: str
    profile: UserProfile
    description: str
    blocked_nodes: FrozenSet[str] = frozenset()
    blocked_edges: FrozenSet[Tuple[str, str]] = frozenset()
    congestion: Mapping[Tuple[str, str], float] = field(default_factory=dict)


@dataclass
class SearchResult:
    """Search output and evaluation metrics."""

    algorithm: str
    found: bool
    path: List[str]
    path_cost_min: float
    nodes_expanded: int
    max_frontier: int
    visited_count: int
    runtime_ms: float = 0.0
    peak_memory_kb: float = 0.0
    heuristic: Optional[str] = None

    @property
    def steps(self) -> int:
        return max(0, len(self.path) - 1)


class CampusGraph:
    """Directed weighted graph plus domain-aware transition and cost functions."""

    def __init__(self, locations: Iterable[Location], connections: Iterable[Connection]):
        self.locations: Dict[str, Location] = {loc.name: loc for loc in locations}
        self.adjacency: Dict[str, List[Connection]] = {name: [] for name in self.locations}
        self.connections: Dict[Tuple[str, str], Connection] = {}

        for connection in connections:
            if connection.source not in self.locations or connection.target not in self.locations:
                raise ValueError(f"Unknown endpoint in connection: {connection}")
            key = (connection.source, connection.target)
            if key in self.connections:
                raise ValueError(f"Duplicate directed connection: {key}")
            self.connections[key] = connection
            self.adjacency[connection.source].append(connection)

        for outgoing in self.adjacency.values():
            outgoing.sort(key=lambda edge: edge.target)

    def validate_location(self, name: str) -> None:
        if name not in self.locations:
            raise KeyError(f"Unknown campus location: {name}")

    def is_node_allowed(self, node: str, profile: UserProfile, scenario: Scenario) -> bool:
        if node in scenario.blocked_nodes:
            return False
        required = self.locations[node].required_roles
        return not required or profile.role in required or profile.can_use_emergency_routes

    def is_edge_allowed(self, edge: Connection, profile: UserProfile, scenario: Scenario) -> bool:
        if (edge.source, edge.target) in scenario.blocked_edges:
            return False
        if not self.is_node_allowed(edge.target, profile, scenario):
            return False
        if profile.requires_accessible and not edge.accessible:
            return False
        if edge.emergency_only and not profile.can_use_emergency_routes:
            return False
        if edge.required_roles and profile.role not in edge.required_roles and not profile.can_use_emergency_routes:
            return False
        return True

    def neighbors(self, node: str, profile: UserProfile, scenario: Scenario) -> Sequence[Connection]:
        return tuple(
            edge for edge in self.adjacency[node] if self.is_edge_allowed(edge, profile, scenario)
        )

    def edge_cost_minutes(self, edge: Connection, profile: UserProfile, scenario: Scenario) -> float:
        """Travel-time path cost in minutes.

        Every factor is >= 1.0.  The integrated A* implementation additionally
        calibrates schematic map coordinates against declared edge lengths before
        using a geometric lower bound.
        """

        multiplier = scenario.congestion.get((edge.source, edge.target), 1.0)
        return (edge.distance_m / profile.speed_mps / 60.0) * edge.time_factor * multiplier

    def path_cost_minutes(self, path: Sequence[str], profile: UserProfile, scenario: Scenario) -> float:
        if len(path) < 2:
            return 0.0
        total = 0.0
        for source, target in zip(path, path[1:]):
            edge = self.connections.get((source, target))
            if edge is None:
                raise ValueError(f"Path contains a missing directed edge: {source} -> {target}")
            total += self.edge_cost_minutes(edge, profile, scenario)
        return total
