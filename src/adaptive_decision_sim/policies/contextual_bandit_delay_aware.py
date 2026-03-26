from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from ..actions import ACTION_SPACE
from ..schemas import Action, ObservableState
from .contextual_features import featurize
from .lin_ts import LinearThompsonSampler


@dataclass
class _PendingDecision:
    phi: list[float]
    proxy_value_per_user: float
    remaining_events: int
    matured_net_per_user: float


@dataclass
class ContextualBanditDelayAwareTS:
    """
    Delay-aware contextual bandit with Thompson Sampling.

    Design (simple + auditable):
    - At decision time t:
        * apply a PARTIAL update using immediate penalties (cost, fatigue) + a small proxy value
          derived from short-horizon operational signals (deliberately imperfect).
    - When delayed outcomes mature later:
        * accumulate the true matured net contribution (value - risk) for the original decision time
        * once all delayed events for that decision have matured (reactivation_7d, revenue_30d, complaint),
          apply a CORRECTION update:
              correction = (matured_value - matured_risk) - proxy_value_used
          on the same (state, action) feature vector.

    This explicitly handles delayed feedback without deep RL or complex credit assignment.
    """

    name: str = "contextual_bandit_delay_aware"
    lam: float = 2.0
    sigma: float = 0.6
    proxy_value_scale: float = 0.25
    featurize_fn: Callable[[ObservableState, Action], list[float]] = featurize
    _model: LinearThompsonSampler | None = None
    _pending: dict[int, _PendingDecision] | None = None  # created_time -> record

    def reset(self, seed: int) -> None:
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
        self._pending = {}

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
        if self._model is None or self._pending is None:
            return

        t = int(info["time"])

        # --- 1) Process matured events arriving now (corrections for past actions) ---
        for ev in info.get("matured_events", []):
            created_time = int(ev["created_time"])
            rec = self._pending.get(created_time)
            if rec is None:
                continue

            ot = ev["outcome_type"]
            v = float(ev["value"])
            if ot == "revenue_30d":
                rec.matured_net_per_user += v
            elif ot == "reactivation_7d":
                rec.matured_net_per_user += 1.5 * v
            elif ot == "complaint":
                # per-user risk contribution mirrors simulator's matured complaint penalty
                risk_per_user = 6.0 * v + 8.0 * max(0.0, v - 0.004)
                rec.matured_net_per_user -= risk_per_user

            rec.remaining_events -= 1
            if rec.remaining_events <= 0:
                correction = rec.matured_net_per_user - rec.proxy_value_per_user
                self._model.update(rec.phi, correction)
                del self._pending[created_time]

        # --- 2) Partial update for the action taken at this step ---
        comps = info["reward_per_user_components"]
        immediate_penalties = -float(comps["cost"]) - float(comps["fatigue"])

        # Proxy value signal: a small, imperfect mapping from operational engagement proxy.
        # This is intentionally not "ground truth"; it's what dashboards often provide quickly.
        proxy_value = self.proxy_value_scale * float(state_after.recent_engagement_proxy)

        partial_target = immediate_penalties + proxy_value
        phi = self.featurize_fn(state_before, action)
        self._model.update(phi, partial_target)

        # Record pending delayed outcomes for later correction (3 events scheduled per decision).
        self._pending[t] = _PendingDecision(
            phi=phi,
            proxy_value_per_user=proxy_value,
            remaining_events=3,
            matured_net_per_user=0.0,
        )

