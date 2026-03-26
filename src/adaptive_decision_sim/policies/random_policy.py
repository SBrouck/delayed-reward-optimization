from __future__ import annotations

from ..actions import ACTION_SPACE
from ..schemas import Action, ObservableState
from .base import StatelessPolicyBase


class RandomPolicy(StatelessPolicyBase):
    """
    Uniform random over the frozen 10-action space.
    """

    def __init__(self) -> None:
        super().__init__(name="random_policy")

    def select_action(self, state: ObservableState) -> Action:
        if self._rng is None:
            raise RuntimeError("Call policy.reset(seed) before select_action.")
        actions = list(ACTION_SPACE.values())
        return self._rng.choice(actions)

