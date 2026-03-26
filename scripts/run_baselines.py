from __future__ import annotations

from statistics import mean

from adaptive_decision_sim.experiments.runner import run_policy
from adaptive_decision_sim.policies.best_fixed_in_hindsight import best_fixed_policy_in_hindsight
from adaptive_decision_sim.policies.contextual_bandit_delay_aware import ContextualBanditDelayAwareTS
from adaptive_decision_sim.policies.contextual_bandit_naive import ContextualBanditNaiveTS
from adaptive_decision_sim.policies.greedy_proxy import GreedyProxyPolicy
from adaptive_decision_sim.policies.random_policy import RandomPolicy


def _agg(rows: list[dict]) -> dict:
    return {
        "reward_per_user": mean(r["reward_per_user"] for r in rows),
        "reward_total": mean(r["reward_total"] for r in rows),
        "value_total": mean(r["value_total"] for r in rows),
        "cost_total": mean(r["cost_total"] for r in rows),
        "fatigue_total": mean(r["fatigue_total"] for r in rows),
        "risk_total": mean(r["risk_total"] for r in rows),
        "complaint_rate": mean(r["complaint_rate"] for r in rows),
    }


def main() -> None:
    seeds = [0, 1, 2, 3, 4]
    horizon = 120
    simulator_kwargs = {}

    policies = [
        RandomPolicy(),
        GreedyProxyPolicy(),
        ContextualBanditNaiveTS(),
        ContextualBanditDelayAwareTS(),
    ]

    results: dict[str, list[dict]] = {}
    for p in policies:
        rows = []
        for s in seeds:
            summary = run_policy(p, seed=s, horizon=horizon, simulator_kwargs=simulator_kwargs)
            rows.append(
                {
                    "reward_per_user": summary.cumulative_reward_per_user,
                    "reward_total": summary.cumulative_reward_total,
                    "value_total": summary.components_total["value"],
                    "cost_total": summary.components_total["cost"],
                    "fatigue_total": summary.components_total["fatigue"],
                    "risk_total": summary.components_total["risk"],
                    "complaint_rate": summary.complaint_rate,
                    "action_counts": summary.action_counts,
                }
            )
        results[p.name] = rows

    # Best fixed policy in hindsight (per seed)
    best_fixed_rows = []
    for s in seeds:
        r = best_fixed_policy_in_hindsight(seed=s, horizon=horizon, simulator_kwargs=simulator_kwargs)
        best_fixed_rows.append(
            {
                "reward_per_user": r.cumulative_reward_per_user,
                "reward_total": r.cumulative_reward_total,
                "value_total": r.components_total["value"],
                "cost_total": r.components_total["cost"],
                "fatigue_total": r.components_total["fatigue"],
                "risk_total": r.components_total["risk"],
                "complaint_rate": r.complaint_rate,
                "best_action": r.best_action.type.value,
            }
        )
    results["best_fixed_policy_in_hindsight"] = best_fixed_rows

    print(f"Baseline comparison (seeds={seeds}, horizon={horizon})")
    print()
    header = (
        "policy".ljust(30)
        + " | r/u".rjust(10)
        + " | value($)".rjust(12)
        + " | cost($)".rjust(10)
        + " | fatigue($)".rjust(12)
        + " | risk($)".rjust(10)
        + " | complaint_rate".rjust(16)
    )
    print(header)
    print("-" * len(header))

    def fmt(x: float) -> str:
        return f"{x:,.4f}"

    for name in [
        "random_policy",
        "greedy_proxy_policy",
        "best_fixed_policy_in_hindsight",
        "contextual_bandit_naive",
        "contextual_bandit_delay_aware",
    ]:
        agg = _agg(results[name])
        print(
            name.ljust(30)
            + " | "
            + f"{agg['reward_per_user']:>10.4f}"
            + " | "
            + f"{agg['value_total']:>12.2f}"
            + " | "
            + f"{agg['cost_total']:>10.2f}"
            + " | "
            + f"{agg['fatigue_total']:>12.2f}"
            + " | "
            + f"{agg['risk_total']:>10.2f}"
            + " | "
            + f"{agg['complaint_rate']:>16.5f}"
        )

    # Print best-fixed chosen actions per seed for interpretability.
    print()
    print("Best fixed policy in hindsight (chosen action per seed):")
    for s, row in zip(seeds, results["best_fixed_policy_in_hindsight"]):
        print(f"  seed={s}: {row['best_action']} (r/u={row['reward_per_user']:.4f})")

    # Greedy action distribution (to validate it collapses to aggressive actions)
    print()
    print("Greedy proxy action counts (per seed):")
    for s, row in zip(seeds, results["greedy_proxy_policy"]):
        # show only top-3 actions
        counts = row["action_counts"]
        top = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:3]
        print(f"  seed={s}: top_actions={top}")

    print()
    print("Contextual naive top actions (per seed):")
    for s, row in zip(seeds, results["contextual_bandit_naive"]):
        counts = row["action_counts"]
        top = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:3]
        print(f"  seed={s}: top_actions={top}")

    print()
    print("Delay-aware contextual top actions (per seed):")
    for s, row in zip(seeds, results["contextual_bandit_delay_aware"]):
        counts = row["action_counts"]
        top = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:3]
        print(f"  seed={s}: top_actions={top}")


if __name__ == "__main__":
    main()

