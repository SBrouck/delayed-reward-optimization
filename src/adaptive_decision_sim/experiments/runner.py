from __future__ import annotations

from dataclasses import dataclass

from ..schemas import OutcomeType
from ..simulator import CohortInterventionSimulator
from ..policies.base import Policy


@dataclass(frozen=True)
class RunSummary:
    policy_name: str
    seed: int
    horizon: int
    cumulative_reward_per_user: float
    cumulative_reward_total: float
    components_total: dict[str, float]
    complaint_rate: float
    action_counts: dict[str, int]


def run_policy(
    policy: Policy,
    seed: int,
    horizon: int,
    simulator_kwargs: dict | None = None,
) -> RunSummary:
    simulator_kwargs = simulator_kwargs or {}
    sim = CohortInterventionSimulator(horizon=horizon, **simulator_kwargs)
    state = sim.reset(seed=seed)

    policy.reset(seed=seed)
    for _ in range(horizon):
        state_before = state
        action = policy.select_action(state_before)
        state_after, info = sim.step(action)
        # Optional learning hook for adaptive policies.
        upd = getattr(policy, "update", None)
        if callable(upd):
            upd(state_before, action, state_after, info)
        state = state_after

    log = sim.log
    rpu = sum(r.reward_per_user for r in log)
    rtot = sum(r.reward_total for r in log)

    comps = {"value": 0.0, "cost": 0.0, "fatigue": 0.0, "risk": 0.0}
    for r in log:
        for k, v in r.reward_components_total.items():
            comps[k] += float(v)

    action_counts: dict[str, int] = {}
    for r in log:
        at = r.action.type.value
        action_counts[at] = action_counts.get(at, 0) + 1

    cohort_size = log[0].state_before.cohort_size if log else 1
    complaint_count = 0.0
    for r in log:
        for ev in r.matured_events:
            if ev.outcome_type == OutcomeType.COMPLAINT:
                complaint_count += ev.value * cohort_size
    complaint_rate = complaint_count / max(1.0, cohort_size * max(1, len(log)))

    return RunSummary(
        policy_name=getattr(policy, "name", policy.__class__.__name__),
        seed=seed,
        horizon=horizon,
        cumulative_reward_per_user=float(rpu),
        cumulative_reward_total=float(rtot),
        components_total=comps,
        complaint_rate=float(complaint_rate),
        action_counts=action_counts,
    )

