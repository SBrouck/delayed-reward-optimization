from __future__ import annotations

from ..actions import ACTION_SPACE
from ..schemas import Action, ActionType, ObservableState
from .base import StatelessPolicyBase


class GreedyProxyPolicy(StatelessPolicyBase):
    """
    Greedy short-term optimizer:
    chooses the action with the highest *immediate proxy engagement* score.

    Intentionally ignores:
    - delayed revenue/value maturation
    - fatigue carryover (except insofar as it affects proxy score slightly)
    - complaint risk
    - direct cost

    This baseline is meant to represent real-world pressure to optimize short-horizon metrics.
    """

    def __init__(self) -> None:
        super().__init__(name="greedy_proxy_policy")

    @staticmethod
    def _proxy_score(state: ObservableState, action: Action) -> float:
        # Mirror the simulator's short-term engagement drivers (very rough, deliberately naive):
        # higher pressure and discounts look good short-term; fatigue slightly reduces expected proxy.
        return (
            0.03 * action.pressure_level
            + 0.05 * (action.discount_rate / 0.25)
            - 0.10 * state.fatigue_index
        )

    def select_action(self, state: ObservableState) -> Action:
        # Deterministic argmax for stability.
        best = None
        best_score = float("-inf")
        for a in ACTION_SPACE.values():
            s = self._proxy_score(state, a)
            if s > best_score:
                best_score = s
                best = a
        assert best is not None
        return best

