from __future__ import annotations

from dataclasses import dataclass

from ..actions import ACTION_SPACE
from ..schemas import Action, ActionType
from ..simulator import CohortInterventionSimulator
from ..schemas import OutcomeType


@dataclass(frozen=True)
class BestFixedPolicyInHindsightResult:
    best_action: Action
    cumulative_reward_per_user: float
    cumulative_reward_total: float
    components_total: dict[str, float]
    complaint_rate: float


def _summarize(sim: CohortInterventionSimulator) -> tuple[float, float, dict[str, float], float]:
    log = sim.log
    if not log:
        return 0.0, 0.0, {"value": 0.0, "cost": 0.0, "fatigue": 0.0, "risk": 0.0}, 0.0

    rpu = sum(r.reward_per_user for r in log)
    rtot = sum(r.reward_total for r in log)
    comps = {"value": 0.0, "cost": 0.0, "fatigue": 0.0, "risk": 0.0}
    for r in log:
        for k, v in r.reward_components_total.items():
            comps[k] += float(v)

    # Complaint rate averaged per step (matured complaints only).
    cohort_size = log[0].state_before.cohort_size
    complaint_count = 0.0
    for r in log:
        for ev in r.matured_events:
            if ev.outcome_type == OutcomeType.COMPLAINT:
                complaint_count += ev.value * cohort_size
    complaint_rate = complaint_count / max(1.0, cohort_size * len(log))
    return rpu, rtot, comps, complaint_rate


def best_fixed_policy_in_hindsight(
    seed: int,
    horizon: int,
    simulator_kwargs: dict | None = None,
) -> BestFixedPolicyInHindsightResult:
    """
    Evaluates each single fixed action over the whole run and selects the best in hindsight.
    This is an upper bound for non-adaptive fixed strategies (not implementable online).
    """
    simulator_kwargs = simulator_kwargs or {}

    best_action: Action | None = None
    best_rpu = float("-inf")
    best_rtot = 0.0
    best_comps: dict[str, float] = {"value": 0.0, "cost": 0.0, "fatigue": 0.0, "risk": 0.0}
    best_complaint_rate = 0.0

    for action in ACTION_SPACE.values():
        sim = CohortInterventionSimulator(horizon=horizon, **simulator_kwargs)
        sim.reset(seed=seed)
        for _ in range(horizon):
            sim.step(action)
        rpu, rtot, comps, complaint_rate = _summarize(sim)
        if rpu > best_rpu:
            best_rpu = rpu
            best_action = action
            best_rtot = rtot
            best_comps = comps
            best_complaint_rate = complaint_rate

    assert best_action is not None
    return BestFixedPolicyInHindsightResult(
        best_action=best_action,
        cumulative_reward_per_user=float(best_rpu),
        cumulative_reward_total=float(best_rtot),
        components_total=best_comps,
        complaint_rate=float(best_complaint_rate),
    )

