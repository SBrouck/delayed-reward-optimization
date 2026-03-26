from __future__ import annotations

from adaptive_decision_sim.actions import ACTION_SPACE
from adaptive_decision_sim.schemas import ActionType
from adaptive_decision_sim.simulator import CohortInterventionSimulator


def main() -> None:
    sim = CohortInterventionSimulator(horizon=60)
    state = sim.reset(seed=7)
    print("Initial observable state:")
    print(state)
    print()

    manual_sequence = [
        ActionType.NO_ACTION,
        ActionType.EMAIL_VALUE_REMINDER,
        ActionType.PUSH_GENTLE_NUDGE,
        ActionType.NO_ACTION,
        ActionType.PUSH_STRONG_REACTIVATION,
        ActionType.DISCOUNT_10_7D,
        ActionType.NO_ACTION,
        ActionType.EMAIL_WHATS_NEW_DIGEST,
        ActionType.DISCOUNT_25_3D,
        ActionType.NO_ACTION,
    ]

    print("Running 10-step manual action sequence...")
    print("-" * 90)
    for i, a in enumerate(manual_sequence, start=1):
        action = ACTION_SPACE[a]
        state, info = sim.step(action)
        print(
            f"t={info['time']:>3} | step={i:>2} | action={action.type.value:<26} | "
            f"pending={info['pending_events_count']:<3} | "
            f"r/u={info['reward_per_user']:>8.4f} | "
            f"reward_total={info['reward_total']:>11.2f} | "
            f"components/u={info['reward_per_user_components']}"
        )
        if info["matured_events"]:
            kinds = [(e["outcome_type"], round(e["value"], 5)) for e in info["matured_events"]]
            print(f"      matured={kinds}")
    print("-" * 90)
    print()

    # Quick reproducibility check: same seed + same sequence => same total reward
    sim2 = CohortInterventionSimulator(horizon=60)
    sim2.reset(seed=7)
    total1 = sum(r.reward_total for r in sim.log)
    for a in manual_sequence:
        sim2.step(ACTION_SPACE[a])
    total2 = sum(r.reward_total for r in sim2.log)
    print(f"Repro check total_reward_1={total1:.6f} total_reward_2={total2:.6f}")


if __name__ == "__main__":
    main()

