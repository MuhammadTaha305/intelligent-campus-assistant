"""Small exact-inference Bayesian Network implementation.

The assignment deliberately implements inference directly rather than wrapping a
probabilistic-programming package.  The network is discrete, acyclic, and small
enough for enumeration to be transparent during the viva.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import isclose
from typing import Dict, Hashable, Mapping, MutableMapping, Sequence, Tuple

Value = Hashable
Assignment = Mapping[str, Value]


@dataclass(frozen=True)
class BayesianNode:
    """One discrete Bayesian-network variable.

    ``cpt`` maps a tuple of parent values, in ``parents`` order, to a complete
    probability distribution over ``states``.
    """

    name: str
    states: Tuple[Value, ...]
    parents: Tuple[str, ...]
    cpt: Mapping[Tuple[Value, ...], Mapping[Value, float]]

    def probability(self, value: Value, assignment: Assignment) -> float:
        try:
            parent_key = tuple(assignment[parent] for parent in self.parents)
        except KeyError as exc:
            raise KeyError(
                f"Parent {exc.args[0]!r} must be assigned before evaluating {self.name!r}."
            ) from exc
        try:
            return float(self.cpt[parent_key][value])
        except KeyError as exc:
            raise KeyError(
                f"Missing CPT entry for {self.name!r}, parents={parent_key!r}, value={value!r}."
            ) from exc

    def validate(self) -> None:
        if not self.states:
            raise ValueError(f"Node {self.name!r} has no states.")
        expected_parent_rows = set(product(*([None] * 0))) if not self.parents else None
        for parent_key, distribution in self.cpt.items():
            if len(parent_key) != len(self.parents):
                raise ValueError(
                    f"CPT row {parent_key!r} for {self.name!r} has the wrong parent arity."
                )
            if set(distribution) != set(self.states):
                raise ValueError(
                    f"CPT row {parent_key!r} for {self.name!r} does not cover every state."
                )
            total = sum(float(distribution[s]) for s in self.states)
            if not isclose(total, 1.0, abs_tol=1e-9):
                raise ValueError(
                    f"CPT row {parent_key!r} for {self.name!r} sums to {total}, not 1."
                )
            if any(float(distribution[s]) < 0.0 for s in self.states):
                raise ValueError(f"Negative probability in node {self.name!r}.")


class BayesianNetwork:
    """A topologically ordered discrete Bayesian Network with exact inference."""

    def __init__(self, nodes: Sequence[BayesianNode]):
        if not nodes:
            raise ValueError("A Bayesian Network needs at least one node.")
        self.nodes = tuple(nodes)
        self.by_name = {node.name: node for node in self.nodes}
        if len(self.by_name) != len(self.nodes):
            raise ValueError("Bayesian Network node names must be unique.")

        seen: set[str] = set()
        for node in self.nodes:
            node.validate()
            missing = [parent for parent in node.parents if parent not in seen]
            if missing:
                raise ValueError(
                    f"Nodes must be topologically ordered. {node.name!r} has unseen parents {missing}."
                )
            seen.add(node.name)

    @property
    def variable_names(self) -> Tuple[str, ...]:
        return tuple(node.name for node in self.nodes)

    def query(self, variable: str, evidence: Mapping[str, Value] | None = None) -> Dict[Value, float]:
        """Return ``P(variable | evidence)`` using enumeration."""

        if variable not in self.by_name:
            raise KeyError(f"Unknown Bayesian-network variable {variable!r}.")
        evidence_dict: Dict[str, Value] = dict(evidence or {})
        self._validate_evidence(evidence_dict)

        node = self.by_name[variable]
        if variable in evidence_dict:
            observed = evidence_dict[variable]
            return {state: 1.0 if state == observed else 0.0 for state in node.states}

        unnormalised: Dict[Value, float] = {}
        for state in node.states:
            extended = dict(evidence_dict)
            extended[variable] = state
            unnormalised[state] = self._enumerate_all(self.nodes, extended)

        total = sum(unnormalised.values())
        if total <= 0.0:
            raise ValueError("Evidence has zero probability under the model.")
        return {state: probability / total for state, probability in unnormalised.items()}

    def probability(self, event: Mapping[str, Value], evidence: Mapping[str, Value] | None = None) -> float:
        """Return ``P(event | evidence)`` for one or more variables."""

        event_dict = dict(event)
        evidence_dict = dict(evidence or {})
        overlap = set(event_dict) & set(evidence_dict)
        for name in overlap:
            if event_dict[name] != evidence_dict[name]:
                return 0.0

        merged = dict(evidence_dict)
        merged.update(event_dict)
        self._validate_evidence(merged)

        numerator = self._enumerate_all(self.nodes, merged)
        denominator = self._enumerate_all(self.nodes, evidence_dict)
        if denominator <= 0.0:
            raise ValueError("Evidence has zero probability under the model.")
        return numerator / denominator

    def joint_probability(self, complete_assignment: Mapping[str, Value]) -> float:
        """Return the joint probability of a complete assignment."""

        assignment = dict(complete_assignment)
        self._validate_evidence(assignment)
        missing = set(self.variable_names) - set(assignment)
        if missing:
            raise ValueError(f"Joint probability requires every variable; missing {sorted(missing)}.")
        probability = 1.0
        for node in self.nodes:
            probability *= node.probability(assignment[node.name], assignment)
        return probability

    def _enumerate_all(self, nodes: Sequence[BayesianNode], assignment: MutableMapping[str, Value]) -> float:
        if not nodes:
            return 1.0
        node = nodes[0]
        rest = nodes[1:]
        if node.name in assignment:
            probability = node.probability(assignment[node.name], assignment)
            return probability * self._enumerate_all(rest, assignment)

        total = 0.0
        for state in node.states:
            assignment[node.name] = state
            total += node.probability(state, assignment) * self._enumerate_all(rest, assignment)
            del assignment[node.name]
        return total

    def _validate_evidence(self, evidence: Mapping[str, Value]) -> None:
        unknown = set(evidence) - set(self.by_name)
        if unknown:
            raise KeyError(f"Unknown evidence variables: {sorted(unknown)}.")
        for name, value in evidence.items():
            if value not in self.by_name[name].states:
                raise ValueError(
                    f"Invalid state {value!r} for {name!r}; expected {self.by_name[name].states!r}."
                )


def binary_node(
    name: str,
    parents: Sequence[str],
    p_true: Mapping[Tuple[bool, ...], float] | float,
) -> BayesianNode:
    """Create a Boolean node from probabilities of its ``True`` state."""

    parent_tuple = tuple(parents)
    if isinstance(p_true, (int, float)):
        if parent_tuple:
            raise ValueError("A scalar prior can only be used for a root node.")
        rows = {(): float(p_true)}
    else:
        rows = {tuple(key): float(value) for key, value in p_true.items()}

    cpt: Dict[Tuple[bool, ...], Dict[bool, float]] = {}
    for key, probability in rows.items():
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f"Probability for {name!r} must be in [0, 1].")
        cpt[key] = {False: 1.0 - probability, True: probability}
    return BayesianNode(name=name, states=(False, True), parents=parent_tuple, cpt=cpt)
