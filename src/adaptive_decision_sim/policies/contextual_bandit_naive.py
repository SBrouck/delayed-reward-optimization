from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from ..actions import ACTION_SPACE
from ..schemas import Action, ObservableState
from .contextual_features import featurize
from .lin_ts import LinearThompsonSampler


@dataclass
class ContextualBanditNaiveTS:
    """
    Naive contextual bandit with Thompson Sampling (no delay handling).

    - Chooses actions using a linear TS model on (state, action) features.
    - Updates ONLY when delayed outcomes mature (i.e., when matured_events is non-empty),
      using the observed `reward_per_user` at that time step.
    - No proxy/imputation. No retroactive credit assignment to the original decision time.
    """

    name: str = "contextual_bandit_naive"
    lam: float = 2.0
    sigma: float = 0.6
    featurize_fn: Callable[[ObservableState, Action], list[float]] = featurize
    _model: LinearThompsonSampler | None = None

    def reset(self, seed: int) -> None:
        # Dimension from a representative (state, action) featurization.
        dummy_state = ObservableState(
            time=0,
            cohort_size=10000,
            price_sensitive_share=0.5,
            recent_engagement_proxy=0.2,
            recent_reactivation_rate_7d=0.03,
            recent_revenue_per_eligible_user_30d=0.1,
            fatigue_index=0.2,
            days_since_last_intervention=7,
            seasonality_indicator=0,
        )
        dummy_action = next(iter(ACTION_SPACE.values()))
        dim = len(self.featurize_fn(dummy_state, dummy_action))
        self._model = LinearThompsonSampler(dim=dim, lam=self.lam, sigma=self.sigma)
        self._model.reset(seed=seed)

    def select_action(self, state: ObservableState) -> Action:
        if self._model is None:
            raise RuntimeError("Call reset(seed) before select_action.")
        theta = self._model.sample_theta()
        best_a = None
        best_score = float("-inf")
        for a in ACTION_SPACE.values():
            phi = self.featurize_fn(state, a)
            score = sum(t * p for t, p in zip(theta, phi))
            if score > best_score:
                best_score = score
                best_a = a
        assert best_a is not None
        return best_a

    def update(self, state_before: ObservableState, action: Action, state_after: ObservableState, info: dict) -> None:
        if self._model is None:
            return
        matured = info.get("matured_events", [])
        if not matured:
            return  # no delayed signal observed; naive policy waits
        y = float(info["reward_per_user"])
        phi = self.featurize_fn(state_before, action)
        self._model.update(phi, y)

