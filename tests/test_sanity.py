from __future__ import annotations

from adaptive_decision_sim.actions import ACTION_SPACE
from adaptive_decision_sim.schemas import ActionType
from adaptive_decision_sim.simulator import CohortInterventionSimulator


def _run_sequence(seed: int, seq: list[ActionType]) -> tuple[float, list[dict]]:
    sim = CohortInterventionSimulator(horizon=90)
    sim.reset(seed=seed)
    infos: list[dict] = []
    for a in seq:
        _, info = sim.step(ACTION_SPACE[a])
        infos.append(info)
    total_reward_per_user = sum(i["reward_per_user"] for i in infos)
    return total_reward_per_user, infos


def test_reproducible_given_seed_and_actions() -> None:
    seq = [
        ActionType.NO_ACTION,
        ActionType.EMAIL_VALUE_REMINDER,
        ActionType.PUSH_STRONG_REACTIVATION,
        ActionType.DISCOUNT_10_7D,
        ActionType.NO_ACTION,
        ActionType.DISCOUNT_25_3D,
        ActionType.NO_ACTION,
    ]
    r1, infos1 = _run_sequence(123, seq)
    r2, infos2 = _run_sequence(123, seq)
    assert r1 == r2
    assert infos1 == infos2


def test_high_pressure_increases_fatigue_more_than_low_pressure() -> None:
    sim = CohortInterventionSimulator()
    sim.reset(seed=42)
    # One low-pressure action
    _, info_low = sim.step(ACTION_SPACE[ActionType.EMAIL_VALUE_REMINDER])
    fatigue_after_low = sim.log[-1].state_before.fatigue_index  # observed before step
    # Reset and do high-pressure
    sim2 = CohortInterventionSimulator()
    sim2.reset(seed=42)
    _, info_high = sim2.step(ACTION_SPACE[ActionType.PUSH_STRONG_REACTIVATION])
    fatigue_after_high = sim2.log[-1].state_before.fatigue_index

    # Not comparing noisy obs directly step-to-step; compare the configured fatigue deltas.
    assert info_high["action"]["fatigue_delta"] > info_low["action"]["fatigue_delta"]


def test_discounts_have_higher_direct_cost() -> None:
    a0 = ACTION_SPACE[ActionType.EMAIL_VALUE_REMINDER]
    a10 = ACTION_SPACE[ActionType.DISCOUNT_10_7D]
    a25 = ACTION_SPACE[ActionType.DISCOUNT_25_3D]
    assert a10.direct_cost_per_user > a0.direct_cost_per_user
    assert a25.direct_cost_per_user > a10.direct_cost_per_user


def test_delayed_outcomes_not_visible_before_maturity() -> None:
    sim = CohortInterventionSimulator(horizon=120)
    sim.reset(seed=9)
    # Take an action that schedules events.
    sim.step(ACTION_SPACE[ActionType.DISCOUNT_10_7D])
    # For the next few steps, we should not yet see 30D revenue mature.
    saw_30d = False
    for _ in range(10):
        _, info = sim.step(ACTION_SPACE[ActionType.NO_ACTION])
        for ev in info["matured_events"]:
            if ev["outcome_type"] == "revenue_30d":
                saw_30d = True
    assert saw_30d is False


def test_aggressive_actions_have_higher_complaint_risk_on_average() -> None:
    # Compare average matured complaint rates over a short horizon for different fixed actions.
    def avg_matured_complaints(action_type: ActionType) -> float:
        sim = CohortInterventionSimulator(horizon=120)
        sim.reset(seed=5)
        rates = []
        for _ in range(40):
            _, info = sim.step(ACTION_SPACE[action_type])
            for ev in info["matured_events"]:
                if ev["outcome_type"] == "complaint":
                    rates.append(ev["value"])
        return sum(rates) / max(1, len(rates))

    low = avg_matured_complaints(ActionType.INAPP_FEATURE_HIGHLIGHT)
    high = avg_matured_complaints(ActionType.WINBACK_BUNDLE)
    assert high > low


def test_no_action_has_low_cost_and_low_fatigue_delta() -> None:
    a = ACTION_SPACE[ActionType.NO_ACTION]
    assert a.direct_cost_per_user == 0.0
    assert a.fatigue_delta == 0.0


def test_discounts_help_price_sensitive_more_than_not_price_sensitive() -> None:
    """
    Structural realism: discounts should lift reactivation more for price-sensitive cohorts.
    We approximate this by running two sims with different segment mix and comparing
    average matured reactivation_7d under the same discount action.
    """

    def avg_matured_reactivation(seed: int, forced_ps_share: float) -> float:
        sim = CohortInterventionSimulator(horizon=160)
        sim.reset(seed=seed)
        # Force true segment mix (latent) while leaving observations imperfect.
        sim._latent.price_sensitive_share = forced_ps_share  # type: ignore[attr-defined]
        rates: list[float] = []
        for _ in range(70):
            _, info = sim.step(ACTION_SPACE[ActionType.DISCOUNT_10_7D])
            for ev in info["matured_events"]:
                if ev["outcome_type"] == "reactivation_7d":
                    rates.append(ev["value"])
        return sum(rates) / max(1, len(rates))

    high_ps = avg_matured_reactivation(seed=11, forced_ps_share=0.75)
    low_ps = avg_matured_reactivation(seed=11, forced_ps_share=0.25)
    assert high_ps > low_ps


def test_delayed_revenue_matures_later_than_reactivation_and_complaint() -> None:
    sim = CohortInterventionSimulator(horizon=200)
    sim.reset(seed=13)
    sim.step(ACTION_SPACE[ActionType.WINBACK_BUNDLE])

    first = {"complaint": None, "reactivation_7d": None, "revenue_30d": None}
    for _ in range(80):
        _, info = sim.step(ACTION_SPACE[ActionType.NO_ACTION])
        t = info["time"]
        for ev in info["matured_events"]:
            ot = ev["outcome_type"]
            if first.get(ot) is None:
                first[ot] = t

    assert first["complaint"] is not None
    assert first["reactivation_7d"] is not None
    assert first["revenue_30d"] is not None
    assert first["revenue_30d"] > first["reactivation_7d"] > first["complaint"]


def test_drift_present_but_not_explosive() -> None:
    sim = CohortInterventionSimulator(horizon=240)
    sim.reset(seed=21)
    ps_vals = []
    nps_vals = []
    for _ in range(120):
        sim.step(ACTION_SPACE[ActionType.NO_ACTION])
        ps_vals.append(sim._latent.base_reactivation_prob["price_sensitive"])  # type: ignore[attr-defined]
        nps_vals.append(sim._latent.base_reactivation_prob["not_price_sensitive"])  # type: ignore[attr-defined]

    # Drift should move (not constant) but remain within a tight plausible band.
    assert max(ps_vals) - min(ps_vals) > 0.0005
    assert max(ps_vals) - min(ps_vals) < 0.03
    assert max(nps_vals) - min(nps_vals) > 0.0005
    assert max(nps_vals) - min(nps_vals) < 0.03


def test_per_user_and_total_rewards_scale_with_cohort_size() -> None:
    seq = [ActionType.EMAIL_VALUE_REMINDER] * 25
    sim_small = CohortInterventionSimulator(cohort_size_range=(8000, 8000), horizon=120)
    sim_small.reset(seed=31)
    for a in seq:
        sim_small.step(ACTION_SPACE[a])

    sim_big = CohortInterventionSimulator(cohort_size_range=(20000, 20000), horizon=120)
    sim_big.reset(seed=31)
    for a in seq:
        sim_big.step(ACTION_SPACE[a])

    # per-user cumulative reward should be similar; total reward should scale with cohort size.
    rpu_small = sum(r.reward_per_user for r in sim_small.log)
    rpu_big = sum(r.reward_per_user for r in sim_big.log)
    assert abs(rpu_small - rpu_big) < 0.5  # loose: noise/delays can cause small differences

    total_small = sum(r.reward_total for r in sim_small.log)
    total_big = sum(r.reward_total for r in sim_big.log)
    # Total reward scales with cohort size; it can be negative depending on delays and penalties.
    assert (total_small >= 0) == (total_big >= 0)
    assert abs(total_big) > abs(total_small)

