from __future__ import annotations

import heapq
import math
from random import Random
from typing import Any

from .actions import ACTION_SPACE
from .schemas import (
    Action,
    ActionType,
    LatentState,
    LogRecord,
    ObservableState,
    OutcomeEvent,
    OutcomeType,
    StepInfo,
    StepResult,
)


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


class CohortInterventionSimulator:
    """
    Cohort-level intervention environment with delayed, noisy outcomes.

    Frozen API:
      - reset(seed: int) -> ObservableState
      - step(action: Action) -> tuple[ObservableState, dict]

    Internally we keep a richer StepInfo and a structured log for traceability,
    but `step()` returns (state, info_dict) per the requested interface.
    """

    def __init__(
        self,
        horizon: int = 120,
        cohort_size_range: tuple[int, int] = (8000, 20000),
        observation_noise: dict[str, float] | None = None,
    ) -> None:
        self.horizon = horizon
        self.cohort_size_range = cohort_size_range
        self.observation_noise = observation_noise or {
            "price_sensitive_share": 0.02,
            "engagement_proxy": 0.03,
            "reactivation_rate_7d": 0.01,
            "revenue_30d": 0.05,
            "fatigue": 0.03,
        }

        self._rng: Random | None = None
        self._latent: LatentState | None = None
        self._obs: ObservableState | None = None
        self._event_heap: list[tuple[int, int, OutcomeEvent]] = []
        self._event_seq: int = 0
        self._log: list[LogRecord] = []

        # Rolling observable summaries (policy-facing, delayed/partial by nature)
        self._ema_engagement: float = 0.0
        self._ema_reactivation_7d: float = 0.0
        self._ema_revenue_30d_per_eligible: float = 0.0

        # Dashboard bias / incomplete attribution: the policy sees imperfect ops metrics.
        self._dashboard_bias = {
            "revenue_underreport_mult": 0.92,
            "reactivation_underreport_mult": 0.97,
        }

        # Controlled slow drift (non-stationarity without chaos).
        self._drift_cfg = {
            "reactivation_prob_mean_revert": 0.02,  # pull toward initial baseline
            "reactivation_prob_step_sd": 0.0006,  # small daily random walk
            "lift_scale_step_sd": 0.002,  # slow movement in responsiveness scaling
            "lift_scale_min": 0.85,
            "lift_scale_max": 1.15,
        }
        self._initial_base_reactivation_prob: dict[str, float] | None = None
        self._lift_scale: dict[str, float] = {"price_sensitive": 1.0, "not_price_sensitive": 1.0}

    @property
    def log(self) -> tuple[LogRecord, ...]:
        return tuple(self._log)

    @property
    def pending_events_count(self) -> int:
        return len(self._event_heap)

    def reset(self, seed: int) -> ObservableState:
        self._rng = Random(seed)
        self._event_heap = []
        self._event_seq = 0
        self._log = []

        rng = self._rng
        assert rng is not None

        cohort_size = rng.randint(*self.cohort_size_range)
        # Segment mix varies meaningfully across cohorts to create context-dependent winners.
        price_sensitive_share = _clamp(rng.gauss(0.45, 0.15), 0.10, 0.90)
        day_of_week = 0
        shock = 1.0

        reactivation_lift = self._init_reactivation_lifts(rng)
        complaint_mult = self._init_complaint_multipliers()

        # Organic reactivation is intentionally modest so interventions can be profitable
        # in the right context; this avoids the degenerate regime where "no action" wins always.
        base_reactivation_prob = {
            "price_sensitive": _clamp(rng.gauss(0.022, 0.003), 0.010, 0.050),
            "not_price_sensitive": _clamp(rng.gauss(0.028, 0.004), 0.012, 0.060),
        }
        self._initial_base_reactivation_prob = dict(base_reactivation_prob)
        self._lift_scale = {
            "price_sensitive": _clamp(rng.gauss(1.00, 0.03), 0.92, 1.08),
            "not_price_sensitive": _clamp(rng.gauss(1.00, 0.03), 0.92, 1.08),
        }
        base_revenue_per_reactivated = {
            "price_sensitive": _clamp(rng.gauss(18.0, 2.0), 10.0, 30.0),
            "not_price_sensitive": _clamp(rng.gauss(26.0, 3.0), 14.0, 45.0),
        }

        self._latent = LatentState(
            time=0,
            cohort_size=cohort_size,
            price_sensitive_share=price_sensitive_share,
            fatigue=_clamp(rng.gauss(0.15, 0.05), 0.0, 1.0),
            days_since_last_intervention=7,
            reactivation_lift=reactivation_lift,
            complaint_mult=complaint_mult,
            base_reactivation_prob=base_reactivation_prob,
            base_revenue_per_reactivated=base_revenue_per_reactivated,
            day_of_week=day_of_week,
            shock=shock,
        )

        self._ema_engagement = 0.15
        self._ema_reactivation_7d = (
            price_sensitive_share * base_reactivation_prob["price_sensitive"]
            + (1 - price_sensitive_share) * base_reactivation_prob["not_price_sensitive"]
        )
        self._ema_revenue_30d_per_eligible = 0.0

        self._obs = self._make_observation(matured_events=())
        return self._obs

    def step(self, action: Action) -> tuple[ObservableState, dict[str, Any]]:
        if self._rng is None or self._latent is None or self._obs is None:
            raise RuntimeError("Call reset(seed) before step(action).")

        rng = self._rng
        latent = self._latent
        state_before = self._obs

        # 1) Advance time and process matured events arriving *now* (before applying action).
        #
        # Reward timing is intentionally strict:
        # - cost is immediate (known at action time)
        # - fatigue penalty is immediate (applies now, after action updates fatigue)
        # - value only counts matured delayed outcomes that arrive now (reactivation_7d, revenue_30d)
        # - risk only counts matured complaint outcomes that arrive now
        latent.time += 1
        latent.day_of_week = latent.time % 7
        matured = self._pop_matured_events(now=latent.time)

        # Update rolling observables based on matured outcomes only (partial observability)
        self._ingest_matured_events(matured)

        # 2) Apply action effects: cost (immediate), fatigue (carryover), and schedule delayed outcomes
        cost_total = action.direct_cost_per_user * latent.cohort_size
        latent.fatigue = _clamp(latent.fatigue + action.fatigue_delta - 0.03, 0.0, 1.0)  # small natural decay

        if action.type == ActionType.NO_ACTION:
            latent.days_since_last_intervention += 1
        else:
            latent.days_since_last_intervention = 0

        # Seasonality and shock affect responsiveness but are not directly exposed
        seasonality = self._seasonality_multiplier(latent.day_of_week)
        latent.shock = _clamp(rng.gauss(1.0, 0.06), 0.85, 1.15)
        self._apply_slow_drift(rng=rng, latent=latent)

        # Immediate proxy engagement (observable quickly, noisy)
        proxy_engagement = self._sample_proxy_engagement(
            rng=rng,
            latent=latent,
            action=action,
            seasonality=seasonality,
        )
        self._ema_engagement = 0.7 * self._ema_engagement + 0.3 * proxy_engagement

        # Schedule delayed events (reactivation, revenue, complaints)
        reactivation_rate_7d = self._sample_reactivation_rate_7d(
            rng=rng,
            latent=latent,
            action=action,
            seasonality=seasonality,
        )
        self._schedule_delayed(
            now=latent.time,
            action=action,
            outcome_type=OutcomeType.REACTIVATION_7D,
            value=reactivation_rate_7d,
            delay_days=self._draw_delay_reactivation_7d(rng),
            metadata={"rate": True},
        )

        revenue_30d_per_eligible = self._sample_revenue_30d_per_eligible(
            rng=rng,
            latent=latent,
            action=action,
            reactivation_rate_7d=reactivation_rate_7d,
        )
        self._schedule_delayed(
            now=latent.time,
            action=action,
            outcome_type=OutcomeType.REVENUE_30D,
            value=revenue_30d_per_eligible,
            delay_days=self._draw_delay_revenue_30d(rng),
            metadata={"per_eligible_user": True},
        )

        complaint_rate = self._sample_complaint_rate(
            rng=rng,
            latent=latent,
            action=action,
        )
        self._schedule_delayed(
            now=latent.time,
            action=action,
            outcome_type=OutcomeType.COMPLAINT,
            value=complaint_rate,
            delay_days=self._draw_delay_complaint(rng),
            metadata={"rate": True},
        )

        # 3) Reward is computed per eligible user for scale invariance.
        # We also log total reward/components for business interpretation.
        cohort_size = max(1, latent.cohort_size)
        value_total = self._value_from_matured(matured, cohort_size=latent.cohort_size)
        risk_total = self._risk_from_matured(matured, cohort_size=latent.cohort_size)
        # Fatigue penalty coefficient calibrated to keep fatigue meaningful but not dominant.
        fatigue_total = 0.10 * latent.fatigue * latent.cohort_size

        value_per_user = value_total / cohort_size
        cost_per_user = cost_total / cohort_size
        fatigue_per_user = fatigue_total / cohort_size
        risk_per_user = risk_total / cohort_size

        reward_per_user = value_per_user - cost_per_user - fatigue_per_user - risk_per_user
        reward_total = reward_per_user * cohort_size

        reward_components_per_user = {
            "value": float(value_per_user),
            "cost": float(cost_per_user),
            "fatigue": float(fatigue_per_user),
            "risk": float(risk_per_user),
        }
        reward_components_total = {
            "value": float(value_total),
            "cost": float(cost_total),
            "fatigue": float(fatigue_total),
            "risk": float(risk_total),
        }

        # 4) Emit new observation (noisy, aggregated, partially delayed)
        self._obs = self._make_observation(matured_events=matured)

        info = StepInfo(
            time=latent.time,
            action=action,
            matured_events=matured,
            pending_events_count=self.pending_events_count,
            reward_components_per_user=reward_components_per_user,
            reward_per_user=float(reward_per_user),
            reward_components_total=reward_components_total,
            reward_total=float(reward_total),
        )
        self._log.append(
            LogRecord(
                time=latent.time,
                action=action,
                state_before=state_before,
                matured_events=matured,
                pending_events_count=self.pending_events_count,
                reward_components_per_user=reward_components_per_user,
                reward_per_user=float(reward_per_user),
                reward_components_total=reward_components_total,
                reward_total=float(reward_total),
            )
        )

        # Return dict for easy later JSONL writing; keep structure inspectable.
        return self._obs, self._info_to_dict(info)

    # -----------------------
    # Initialization helpers
    # -----------------------

    def _init_reactivation_lifts(self, rng: Random) -> dict[str, dict[ActionType, float]]:
        """
        Segment-specific action lift coefficients for 7-day reactivation probability.
        Calibrated so that:
          - discounts/bundle have strong lift but also fatigue/cost/risk
          - push strong has lift but high risk/fatigue
          - no-action has no lift
        """
        base = {
            ActionType.NO_ACTION: 0.0,
            ActionType.EMAIL_VALUE_REMINDER: 0.0100,
            ActionType.PUSH_GENTLE_NUDGE: 0.007,
            ActionType.INAPP_FEATURE_HIGHLIGHT: 0.012,
            ActionType.EMAIL_WHATS_NEW_DIGEST: 0.0065,
            ActionType.PUSH_STRONG_REACTIVATION: 0.012,
            ActionType.DISCOUNT_10_7D: 0.030,
            ActionType.DISCOUNT_25_3D: 0.020,
            ActionType.SUPPORT_OUTREACH_OFFER: 0.012,
            ActionType.WINBACK_BUNDLE: 0.024,
        }

        # Segment differentiation (moderate, plausible):
        # - price_sensitive: stronger response to discounts, weaker to pure "pressure"
        # - not_price_sensitive: stronger response to product-value / feature messaging
        ps = {}
        nps = {}
        for a, lift in base.items():
            jitter = rng.gauss(1.0, 0.08)
            if a in {ActionType.DISCOUNT_10_7D, ActionType.DISCOUNT_25_3D, ActionType.WINBACK_BUNDLE}:
                ps[a] = lift * 1.30 * jitter
                nps[a] = lift * 0.90 * jitter
            elif a in {ActionType.EMAIL_VALUE_REMINDER, ActionType.EMAIL_WHATS_NEW_DIGEST, ActionType.INAPP_FEATURE_HIGHLIGHT}:
                ps[a] = lift * 0.95 * jitter
                nps[a] = lift * 1.10 * jitter
            elif a in {ActionType.PUSH_STRONG_REACTIVATION, ActionType.PUSH_GENTLE_NUDGE}:
                ps[a] = lift * 0.90 * jitter
                nps[a] = lift * 1.05 * jitter
            else:
                ps[a] = lift * 1.00 * jitter
                nps[a] = lift * 1.00 * jitter

        return {"price_sensitive": ps, "not_price_sensitive": nps}

    def _init_complaint_multipliers(self) -> dict[str, dict[ActionType, float]]:
        """
        Complaint propensity multipliers per segment/action.
        Higher pressure actions cause more complaints; discounts moderate.
        """
        mult = {
            ActionType.NO_ACTION: 0.3,
            ActionType.EMAIL_VALUE_REMINDER: 0.8,
            ActionType.PUSH_GENTLE_NUDGE: 1.0,
            ActionType.INAPP_FEATURE_HIGHLIGHT: 0.6,
            ActionType.EMAIL_WHATS_NEW_DIGEST: 0.9,
            ActionType.PUSH_STRONG_REACTIVATION: 2.2,
            ActionType.DISCOUNT_10_7D: 1.3,
            ActionType.DISCOUNT_25_3D: 1.4,
            ActionType.SUPPORT_OUTREACH_OFFER: 0.7,
            ActionType.WINBACK_BUNDLE: 2.6,
        }
        # Segment complaint sensitivity differs slightly:
        # - price_sensitive: less annoyed by discounts, more annoyed by push pressure
        # - not_price_sensitive: a bit less sensitive to push, slightly more to repetitive emails
        ps = dict(mult)
        nps = dict(mult)
        for a in (ActionType.DISCOUNT_10_7D, ActionType.DISCOUNT_25_3D, ActionType.WINBACK_BUNDLE):
            ps[a] *= 0.90
        for a in (ActionType.PUSH_GENTLE_NUDGE, ActionType.PUSH_STRONG_REACTIVATION, ActionType.WINBACK_BUNDLE):
            ps[a] *= 1.10
            nps[a] *= 0.95
        for a in (ActionType.EMAIL_VALUE_REMINDER, ActionType.EMAIL_WHATS_NEW_DIGEST):
            nps[a] *= 1.05

        return {"price_sensitive": ps, "not_price_sensitive": nps}

    # -----------------------
    # Observation construction
    # -----------------------

    def _make_observation(self, matured_events: tuple[OutcomeEvent, ...]) -> ObservableState:
        assert self._rng is not None and self._latent is not None
        rng = self._rng
        latent = self._latent

        ps_share_obs = _clamp(
            rng.gauss(latent.price_sensitive_share, self.observation_noise["price_sensitive_share"]),
            0.0,
            1.0,
        )

        # recent_engagement_proxy: fast and noisy, and slightly biased upward when fatigue is high
        # (instrumentation captures "opens/clicks" that inflate under aggressive messaging).
        engagement_bias = 1.0 + 0.04 * latent.fatigue
        engagement_obs = _clamp(
            rng.gauss(self._ema_engagement * engagement_bias, self.observation_noise["engagement_proxy"]),
            0.0,
            1.0,
        )

        # recent_reactivation_rate_7d: delayed and incomplete (matured-only EMA + underreporting).
        react_obs = _clamp(
            rng.gauss(
                self._ema_reactivation_7d * self._dashboard_bias["reactivation_underreport_mult"],
                self.observation_noise["reactivation_rate_7d"],
            ),
            0.0,
            1.0,
        )

        # recent_revenue_per_eligible_user_30d: heavily delayed, underreported, and noisy.
        revenue_obs = max(
            0.0,
            rng.gauss(
                self._ema_revenue_30d_per_eligible * self._dashboard_bias["revenue_underreport_mult"],
                self.observation_noise["revenue_30d"],
            ),
        )

        fatigue_obs = _clamp(
            rng.gauss(latent.fatigue, self.observation_noise["fatigue"]),
            0.0,
            1.0,
        )

        return ObservableState(
            time=latent.time,
            cohort_size=latent.cohort_size,
            price_sensitive_share=ps_share_obs,
            recent_engagement_proxy=engagement_obs,
            recent_reactivation_rate_7d=react_obs,
            recent_revenue_per_eligible_user_30d=revenue_obs,
            fatigue_index=fatigue_obs,
            days_since_last_intervention=latent.days_since_last_intervention,
            seasonality_indicator=latent.day_of_week,
        )

    def _ingest_matured_events(self, events: tuple[OutcomeEvent, ...]) -> None:
        # Only matured outcomes update "recent" observables.
        # Additionally, we simulate imperfect attribution/instrumentation: some matured outcomes
        # are not fully reflected in the policy-facing dashboards.
        assert self._rng is not None
        rng = self._rng
        for ev in events:
            if ev.outcome_type == OutcomeType.REACTIVATION_7D:
                if rng.random() < 0.93:  # occasional missingness
                    self._ema_reactivation_7d = 0.8 * self._ema_reactivation_7d + 0.2 * ev.value
            elif ev.outcome_type == OutcomeType.REVENUE_30D:
                if rng.random() < 0.88:  # revenue attribution is noisier / less complete
                    self._ema_revenue_30d_per_eligible = (
                        0.85 * self._ema_revenue_30d_per_eligible + 0.15 * ev.value
                    )

    def _apply_slow_drift(self, rng: Random, latent: LatentState) -> None:
        """
        Controlled slow drift to avoid a perfectly stationary world.
        - base reactivation probability follows a mean-reverting random walk
        - lift scales per segment drift slowly (responsiveness changes over time)
        """
        if self._initial_base_reactivation_prob is None:
            return

        mr = self._drift_cfg["reactivation_prob_mean_revert"]
        step_sd = self._drift_cfg["reactivation_prob_step_sd"]
        for seg in ("price_sensitive", "not_price_sensitive"):
            x0 = self._initial_base_reactivation_prob[seg]
            x = latent.base_reactivation_prob[seg]
            x = x + mr * (x0 - x) + rng.gauss(0.0, step_sd)
            latent.base_reactivation_prob[seg] = _clamp(x, 0.010, 0.120)

        lift_sd = self._drift_cfg["lift_scale_step_sd"]
        lo = self._drift_cfg["lift_scale_min"]
        hi = self._drift_cfg["lift_scale_max"]
        for seg in ("price_sensitive", "not_price_sensitive"):
            self._lift_scale[seg] = _clamp(self._lift_scale[seg] + rng.gauss(0.0, lift_sd), lo, hi)

    # -----------------------
    # Delayed event queue
    # -----------------------

    def _schedule_delayed(
        self,
        now: int,
        action: Action,
        outcome_type: OutcomeType,
        value: float,
        delay_days: int,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        due = now + int(delay_days)
        self._event_seq += 1
        ev = OutcomeEvent(
            due_time=due,
            created_time=now,
            action_type=action.type,
            outcome_type=outcome_type,
            value=float(value),
            metadata=metadata or {},
        )
        heapq.heappush(self._event_heap, (due, self._event_seq, ev))

    def _pop_matured_events(self, now: int) -> tuple[OutcomeEvent, ...]:
        matured: list[OutcomeEvent] = []
        while self._event_heap and self._event_heap[0][0] <= now:
            _, _, ev = heapq.heappop(self._event_heap)
            matured.append(ev)
        return tuple(matured)

    # Delay distributions are intentionally distinct and bounded:
    # - complaints: most arrive quickly (1-4 days), long tail to ~10 days
    # - 7D reactivation: centered around ~7-9 days, bounded 5..14
    # - 30D revenue: centered around ~30-35 days, bounded 24..50 (longer tail)

    @staticmethod
    def _draw_delay_days(rng: Random, center: float, spread: float, lo: int, hi: int) -> int:
        d = int(round(rng.gauss(center, spread)))
        return int(_clamp(d, lo, hi))

    def _draw_delay_complaint(self, rng: Random) -> int:
        # Skew early: mixture of fast and slower complaint logging.
        if rng.random() < 0.75:
            return self._draw_delay_days(rng, center=2.0, spread=1.2, lo=1, hi=6)
        return self._draw_delay_days(rng, center=5.0, spread=2.0, lo=2, hi=10)

    def _draw_delay_reactivation_7d(self, rng: Random) -> int:
        # Center near 7-9 days; allow mild operational lag.
        if rng.random() < 0.85:
            return self._draw_delay_days(rng, center=7.5, spread=1.8, lo=5, hi=12)
        return self._draw_delay_days(rng, center=10.0, spread=1.8, lo=7, hi=14)

    def _draw_delay_revenue_30d(self, rng: Random) -> int:
        # Longer tail: some revenue recognition arrives late.
        if rng.random() < 0.80:
            return self._draw_delay_days(rng, center=31.0, spread=4.5, lo=24, hi=42)
        return self._draw_delay_days(rng, center=40.0, spread=5.0, lo=30, hi=50)

    # -----------------------
    # Outcome models (interpretable)
    # -----------------------

    @staticmethod
    def _seasonality_multiplier(day_of_week: int) -> float:
        # Mild day-of-week effect: weekends slightly lower.
        return {0: 1.02, 1: 1.00, 2: 1.00, 3: 1.01, 4: 1.00, 5: 0.96, 6: 0.94}[day_of_week]

    def _sample_proxy_engagement(
        self,
        rng: Random,
        latent: LatentState,
        action: Action,
        seasonality: float,
    ) -> float:
        # Engagement proxy reacts quickly to messaging pressure and novelty, but saturates with fatigue.
        base = 0.12 * seasonality * latent.shock
        pressure_boost = 0.03 * action.pressure_level
        discount_boost = 0.05 * (action.discount_rate / 0.25)
        fatigue_drag = 0.10 * latent.fatigue
        x = base + pressure_boost + discount_boost - fatigue_drag
        return _clamp(rng.gauss(x, 0.02), 0.0, 1.0)

    def _sample_reactivation_rate_7d(
        self,
        rng: Random,
        latent: LatentState,
        action: Action,
        seasonality: float,
    ) -> float:
        # Segment mixture + action lift + fatigue drag.
        ps = latent.price_sensitive_share
        nps = 1.0 - ps

        def seg_prob(seg: str) -> float:
            base_p = latent.base_reactivation_prob[seg]
            lift = latent.reactivation_lift[seg][action.type] * self._lift_scale[seg]
            fatigue_drag = 0.020 * latent.fatigue * (1.0 + 0.3 * action.pressure_level)
            p = (base_p + lift) * seasonality * latent.shock - fatigue_drag
            return _clamp(p, 0.0, 0.35)

        p = ps * seg_prob("price_sensitive") + nps * seg_prob("not_price_sensitive")
        # Binomial sampling at cohort level -> rate; gives realistic variance.
        n = latent.cohort_size
        # Approximate binomial with normal for speed; clamp.
        mu = n * p
        var = max(1.0, n * p * (1 - p))
        k = int(round(rng.gauss(mu, math.sqrt(var))))
        k = max(0, min(n, k))
        return k / n

    def _sample_revenue_30d_per_eligible(
        self,
        rng: Random,
        latent: LatentState,
        action: Action,
        reactivation_rate_7d: float,
    ) -> float:
        # Revenue is realized later and is noisy; depends on reactivation and segment mix.
        # Discounts can increase reactivation but reduce revenue per reactivated via margin hit.
        ps = latent.price_sensitive_share
        nps = 1.0 - ps

        base_rev = (
            ps * latent.base_revenue_per_reactivated["price_sensitive"]
            + nps * latent.base_revenue_per_reactivated["not_price_sensitive"]
        )

        # Margin/quality adjustment: aggressive pressure can lower quality of reactivations slightly.
        quality = 1.0 - 0.05 * (action.pressure_level / 3) - 0.04 * (action.discount_rate / 0.25)
        quality = _clamp(quality, 0.75, 1.05)

        expected_per_reactivated = base_rev * quality
        expected_per_eligible = reactivation_rate_7d * expected_per_reactivated

        # Add noise (heteroskedastic: larger cohorts produce more stable estimates).
        noise_sd = 0.15 * expected_per_eligible + 0.20
        return max(0.0, rng.gauss(expected_per_eligible, noise_sd))

    def _sample_complaint_rate(self, rng: Random, latent: LatentState, action: Action) -> float:
        # Complaints increase with pressure and fatigue; mild dependence on segment mix.
        ps = latent.price_sensitive_share
        base = 0.0010  # baseline complaint/unsub rate per day for this cohort

        def seg_mult(seg: str) -> float:
            return latent.complaint_mult[seg][action.type]

        mult = ps * seg_mult("price_sensitive") + (1 - ps) * seg_mult("not_price_sensitive")
        # Fatigue makes users more likely to complain; pressure interacts with fatigue.
        fatigue_factor = 1.0 + (1.0 + 0.4 * action.pressure_level) * latent.fatigue
        p = base * mult * fatigue_factor
        p = _clamp(p, 0.0, 0.04)

        n = latent.cohort_size
        mu = n * p
        var = max(1.0, n * p * (1 - p))
        k = int(round(rng.gauss(mu, math.sqrt(var))))
        k = max(0, min(n, k))
        return k / n

    # -----------------------
    # Reward components from matured events
    # -----------------------

    @staticmethod
    def _value_from_matured(matured: tuple[OutcomeEvent, ...], cohort_size: int) -> float:
        value = 0.0
        for ev in matured:
            if ev.outcome_type == OutcomeType.REVENUE_30D:
                value += ev.value * cohort_size
            elif ev.outcome_type == OutcomeType.REACTIVATION_7D:
                # Small business value for reactivation itself (separate from revenue).
                value += 1.5 * ev.value * cohort_size
        return value

    @staticmethod
    def _risk_from_matured(matured: tuple[OutcomeEvent, ...], cohort_size: int) -> float:
        risk = 0.0
        for ev in matured:
            if ev.outcome_type == OutcomeType.COMPLAINT:
                # Penalize complaints strongly; also add extra penalty above soft threshold.
                complaints = ev.value * cohort_size
                risk += 6.0 * complaints
                if ev.value > 0.004:
                    risk += 8.0 * (ev.value - 0.004) * cohort_size
        return risk

    # -----------------------
    # Serialization helpers
    # -----------------------

    @staticmethod
    def _info_to_dict(info: StepInfo) -> dict[str, Any]:
        # Keep it explicit and stable; don't dump full dataclass nesting with private fields.
        return {
            "time": info.time,
            "action": {
                "type": info.action.type.value,
                "name": info.action.name,
                "channel": info.action.channel.value,
                "pressure_level": info.action.pressure_level,
                "discount_rate": info.action.discount_rate,
                "direct_cost_per_user": info.action.direct_cost_per_user,
                "fatigue_delta": info.action.fatigue_delta,
            },
            "matured_events": [
                {
                    "due_time": ev.due_time,
                    "created_time": ev.created_time,
                    "action_type": ev.action_type.value,
                    "outcome_type": ev.outcome_type.value,
                    "value": ev.value,
                    "metadata": dict(ev.metadata),
                }
                for ev in info.matured_events
            ],
            "pending_events_count": info.pending_events_count,
            "reward_per_user_components": dict(info.reward_components_per_user),
            "reward_per_user": info.reward_per_user,
            "reward_total_components": dict(info.reward_components_total),
            "reward_total": info.reward_total,
        }

    def describe_action(self, action: Action) -> dict[str, Any]:
        """
        Interpretability utility for debugging (NOT for policy learning).
        Returns a concise, stable summary of expected qualitative effects.
        """
        if action.direct_cost_per_user == 0:
            cost_tier = "none"
        elif action.direct_cost_per_user < 0.02:
            cost_tier = "low"
        elif action.direct_cost_per_user < 0.15:
            cost_tier = "med"
        else:
            cost_tier = "high"

        pressure = (
            "none"
            if action.pressure_level == 0
            else "light"
            if action.pressure_level == 1
            else "medium"
            if action.pressure_level == 2
            else "strong"
        )

        if action.type in {ActionType.PUSH_STRONG_REACTIVATION, ActionType.WINBACK_BUNDLE}:
            value_profile = "short-term spike (with risk)"
        elif action.discount_rate > 0:
            value_profile = "value via discounts (costly)"
        elif action.channel.value in {"email", "in_app"}:
            value_profile = "product/value messaging"
        else:
            value_profile = "engagement nudge"

        return {
            "type": action.type.value,
            "name": action.name,
            "channel": action.channel.value,
            "pressure": pressure,
            "discount_rate": action.discount_rate,
            "cost_tier": cost_tier,
            "fatigue_delta": action.fatigue_delta,
            "likely_value_profile": value_profile,
        }


def get_action(action_type: ActionType) -> Action:
    return ACTION_SPACE[action_type]


def all_actions() -> tuple[Action, ...]:
    return tuple(ACTION_SPACE.values())

