from __future__ import annotations

from ..actions import ACTION_SPACE
from ..schemas import Action, ActionType, ObservableState
from .base import StatelessPolicyBase


class FixedActionPolicy(StatelessPolicyBase):
    """Always plays the same action (e.g. the best fixed action chosen on development seeds)."""

    def __init__(self, action_type: ActionType) -> None:
        super().__init__(name=f"fixed_{action_type.value}")
        self.action = ACTION_SPACE[action_type]

    def select_action(self, state: ObservableState) -> Action:
        return self.action
