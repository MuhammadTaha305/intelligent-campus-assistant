"""Hidden Markov Model and Forward Algorithm for academic-core occupancy."""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose, log
from random import Random
from typing import Dict, Hashable, List, Mapping, Sequence, Tuple

State = Hashable
Observation = Hashable


@dataclass(frozen=True)
class ForwardResult:
    beliefs: Tuple[Mapping[State, float], ...]
    likelihood: float
    log_likelihood: float


class HiddenMarkovModel:
    """Finite HMM with normalized forward filtering and sequence simulation."""

    def __init__(
        self,
        states: Sequence[State],
        observations: Sequence[Observation],
        initial: Mapping[State, float],
        transition: Mapping[State, Mapping[State, float]],
        emission: Mapping[State, Mapping[Observation, float]],
    ) -> None:
        self.states = tuple(states)
        self.observations = tuple(observations)
        self.initial = {state: float(initial[state]) for state in self.states}
        self.transition = {
            state: {next_state: float(transition[state][next_state]) for next_state in self.states}
            for state in self.states
        }
        self.emission = {
            state: {obs: float(emission[state][obs]) for obs in self.observations}
            for state in self.states
        }
        self._validate()

    def forward(self, observation_sequence: Sequence[Observation]) -> ForwardResult:
        """Run the scaled Forward Algorithm and return posterior beliefs per step."""

        if not observation_sequence:
            return ForwardResult(beliefs=tuple(), likelihood=1.0, log_likelihood=0.0)

        for observation in observation_sequence:
            if observation not in self.observations:
                raise ValueError(f"Unknown HMM observation {observation!r}.")

        beliefs: List[Mapping[State, float]] = []
        previous = dict(self.initial)
        likelihood = 1.0
        log_likelihood = 0.0

        for step, observation in enumerate(observation_sequence):
            if step == 0:
                unnormalised = {
                    state: previous[state] * self.emission[state][observation]
                    for state in self.states
                }
            else:
                unnormalised = {}
                for state in self.states:
                    predicted = sum(
                        previous[prior_state] * self.transition[prior_state][state]
                        for prior_state in self.states
                    )
                    unnormalised[state] = predicted * self.emission[state][observation]

            scale = sum(unnormalised.values())
            if scale <= 0.0:
                raise ValueError("Observation sequence has zero likelihood under the HMM.")
            current = {state: value / scale for state, value in unnormalised.items()}
            beliefs.append(current)
            previous = current
            likelihood *= scale
            log_likelihood += log(scale)

        return ForwardResult(
            beliefs=tuple(beliefs), likelihood=likelihood, log_likelihood=log_likelihood
        )

    def predict_next(self, belief: Mapping[State, float]) -> Dict[State, float]:
        """Predict the next hidden-state distribution from a filtered belief."""

        self._validate_distribution(belief, "belief")
        return {
            next_state: sum(
                float(belief[state]) * self.transition[state][next_state]
                for state in self.states
            )
            for next_state in self.states
        }

    def simulate(self, length: int, rng: Random | None = None) -> Tuple[List[State], List[Observation]]:
        """Generate a hidden-state and observation sequence."""

        if length < 0:
            raise ValueError("Simulation length must be non-negative.")
        rng = rng or Random()
        if length == 0:
            return [], []

        states: List[State] = []
        observations: List[Observation] = []
        current = self._sample(self.initial, rng)
        for index in range(length):
            if index > 0:
                current = self._sample(self.transition[current], rng)
            states.append(current)
            observations.append(self._sample(self.emission[current], rng))
        return states, observations

    @staticmethod
    def _sample(distribution: Mapping[Hashable, float], rng: Random) -> Hashable:
        threshold = rng.random()
        cumulative = 0.0
        last = None
        for value, probability in distribution.items():
            cumulative += probability
            last = value
            if threshold <= cumulative:
                return value
        if last is None:
            raise ValueError("Cannot sample an empty distribution.")
        return last

    def _validate(self) -> None:
        if not self.states or not self.observations:
            raise ValueError("An HMM needs at least one state and observation symbol.")
        if set(self.initial) != set(self.states):
            raise ValueError("Initial distribution must cover every HMM state.")
        self._validate_distribution(self.initial, "initial distribution")
        if set(self.transition) != set(self.states):
            raise ValueError("Transition matrix must contain every source state.")
        if set(self.emission) != set(self.states):
            raise ValueError("Emission matrix must contain every state.")
        for state in self.states:
            if set(self.transition[state]) != set(self.states):
                raise ValueError(f"Transition row for {state!r} is incomplete.")
            self._validate_distribution(self.transition[state], f"transition row {state!r}")
            if set(self.emission[state]) != set(self.observations):
                raise ValueError(f"Emission row for {state!r} is incomplete.")
            self._validate_distribution(self.emission[state], f"emission row {state!r}")

    @staticmethod
    def _validate_distribution(distribution: Mapping[Hashable, float], label: str) -> None:
        total = sum(float(value) for value in distribution.values())
        if not isclose(total, 1.0, abs_tol=1e-9):
            raise ValueError(f"{label} sums to {total}, not 1.")
        if any(float(value) < 0.0 for value in distribution.values()):
            raise ValueError(f"{label} contains a negative probability.")
