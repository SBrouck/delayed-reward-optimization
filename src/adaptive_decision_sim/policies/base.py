from __future__ import annotations

from dataclasses import dataclass
from random import Random
from typing import Any, Protocol

from ..schemas import Action, ObservableState


class Policy(Protocol):
    name: str

    def reset(self, seed: int) -> None: ...

    def select_action(self, state: ObservableState) -> Action: ...

    # Optional hook for adaptive policies (runner will call if present).
    def update(self, state_before: ObservableState, action: Action, state_after: ObservableState, info: dict[str, Any]) -> None: ...


@dataclass
class StatelessPolicyBase:
    name: str
    _rng: Random | None = None

    def reset(self, seed: int) -> None:
        self._rng = Random(seed)

