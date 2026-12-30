"""Finite Markov Decision Process and Value Iteration implementation."""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose
from typing import Callable, Dict, Hashable, Mapping, Sequence, Tuple

State = Hashable
Action = Hashable
TransitionMap = Mapping[State, Mapping[Action, Mapping[State, float]]]
RewardFunction = Callable[[State, Action, State], float]


@dataclass(frozen=True)
class ValueIterationResult:
    utilities: Mapping[State, float]
    policy: Mapping[State, Action]
    iterations: int
    residual: float


class MarkovDecisionProcess:
    """A compact MDP with explicit transition probabilities and terminal states."""

    def __init__(
        self,
        states: Sequence[State],
        actions: Sequence[Action],
        transitions: TransitionMap,
        reward: RewardFunction,
        terminal_states: Sequence[State],
        discount: float = 0.95,
    ) -> None:
        self.states = tuple(states)
        self.actions = tuple(actions)
        self.transitions = {
            state: {
                action: dict(next_states)
                for action, next_states in transitions.get(state, {}).items()
            }
            for state in self.states
        }
        self.reward = reward
        self.terminal_states = frozenset(terminal_states)
        self.discount = float(discount)
        self._validate()

    def available_actions(self, state: State) -> Tuple[Action, ...]:
        if state in self.terminal_states:
            return tuple()
        return tuple(action for action in self.actions if action in self.transitions[state])

    def q_value(self, state: State, action: Action, utilities: Mapping[State, float]) -> float:
        if state in self.terminal_states:
            return 0.0
        if action not in self.transitions[state]:
            raise KeyError(f"Action {action!r} is not available in state {state!r}.")
        return sum(
            probability
            * (self.reward(state, action, next_state) + self.discount * utilities[next_state])
            for next_state, probability in self.transitions[state][action].items()
        )

    def value_iteration(
        self,
        tolerance: float = 1e-9,
        max_iterations: int = 10_000,
    ) -> ValueIterationResult:
        if tolerance <= 0.0:
            raise ValueError("Tolerance must be positive.")
        utilities: Dict[State, float] = {state: 0.0 for state in self.states}
        residual = float("inf")
        iteration = 0

        while residual > tolerance and iteration < max_iterations:
            iteration += 1
            updated = dict(utilities)
            residual = 0.0
            for state in self.states:
                if state in self.terminal_states:
                    updated[state] = 0.0
                    continue
                actions = self.available_actions(state)
                if not actions:
                    raise ValueError(f"Non-terminal state {state!r} has no actions.")
                updated[state] = max(self.q_value(state, action, utilities) for action in actions)
                residual = max(residual, abs(updated[state] - utilities[state]))
            utilities = updated

        if iteration >= max_iterations and residual > tolerance:
            raise RuntimeError(
                f"Value Iteration did not converge after {max_iterations} iterations; residual={residual}."
            )

        policy: Dict[State, Action] = {}
        for state in self.states:
            if state in self.terminal_states:
                continue
            actions = self.available_actions(state)
            policy[state] = max(actions, key=lambda action: self.q_value(state, action, utilities))

        return ValueIterationResult(
            utilities=utilities,
            policy=policy,
            iterations=iteration,
            residual=residual,
        )

    def _validate(self) -> None:
        if not self.states or not self.actions:
            raise ValueError("An MDP needs states and actions.")
        if not 0.0 <= self.discount < 1.0:
            raise ValueError("Discount factor must be in [0, 1).")
        unknown_terminals = self.terminal_states - set(self.states)
        if unknown_terminals:
            raise ValueError(f"Unknown terminal states: {unknown_terminals}.")

        for state in self.states:
            rows = self.transitions[state]
            if state in self.terminal_states:
                continue
            if not rows:
                raise ValueError(f"Non-terminal state {state!r} has no transition rows.")
            for action, distribution in rows.items():
                if action not in self.actions:
                    raise ValueError(f"Unknown action {action!r} in state {state!r}.")
                unknown_next = set(distribution) - set(self.states)
                if unknown_next:
                    raise ValueError(
                        f"Transition from {state!r}/{action!r} targets unknown states {unknown_next}."
                    )
                total = sum(float(p) for p in distribution.values())
                if not isclose(total, 1.0, abs_tol=1e-9):
                    raise ValueError(
                        f"Transition probabilities for {state!r}/{action!r} sum to {total}."
                    )
                if any(float(p) < 0.0 for p in distribution.values()):
                    raise ValueError("Transition probabilities cannot be negative.")
