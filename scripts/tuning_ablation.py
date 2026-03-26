from __future__ import annotations

from dataclasses import dataclass
from statistics import mean

from adaptive_decision_sim.experiments.runner import run_policy
from adaptive_decision_sim.policies.best_fixed_in_hindsight import best_fixed_policy_in_hindsight
from adaptive_decision_sim.policies.contextual_bandit_delay_aware import ContextualBanditDelayAwareTS
from adaptive_decision_sim.policies.contextual_bandit_naive import ContextualBanditNaiveTS
from adaptive_decision_sim.policies.contextual_features import featurize, featurize_interactions, featurize_reduced


SEEDS = list(range(10))
SIM_KWARGS = {}


@dataclass(frozen=True)
class Row:
    label: str
    reward_per_user: float


def _print_table(title: str, rows: list[Row]) -> None:
    print(title)
    print("-" * len(title))
    w = max(len(r.label) for r in rows)
    print("config".ljust(w) + " | mean cumulative r/u")
    print("-" * (w + 24))
    for r in rows:
        print(r.label.ljust(w) + f" | {r.reward_per_user:>18.4f}")
    print()


def _mean_rpu_for_policy(policy, horizon: int) -> float:
    vals = []
    for s in SEEDS:
        summary = run_policy(policy, seed=s, horizon=horizon, simulator_kwargs=SIM_KWARGS)
        vals.append(summary.cumulative_reward_per_user)
    return float(mean(vals))


def _mean_rpu_best_fixed(horizon: int) -> float:
    vals = []
    for s in SEEDS:
        r = best_fixed_policy_in_hindsight(seed=s, horizon=horizon, simulator_kwargs=SIM_KWARGS)
        vals.append(r.cumulative_reward_per_user)
    return float(mean(vals))


def horizon_comparison() -> None:
    horizons = [120, 240, 360]
    print(f"Seeds={SEEDS}")
    print()
    rows = []
    for h in horizons:
        best_fixed = _mean_rpu_best_fixed(h)
        naive = _mean_rpu_for_policy(ContextualBanditNaiveTS(), h)
        delay = _mean_rpu_for_policy(ContextualBanditDelayAwareTS(), h)
        rows.append(Row(label=f"h={h} best_fixed_in_hindsight", reward_per_user=best_fixed))
        rows.append(Row(label=f"h={h} contextual_naive", reward_per_user=naive))
        rows.append(Row(label=f"h={h} contextual_delay_aware", reward_per_user=delay))
    _print_table("Horizon comparison", rows)


def tuning_comparison() -> None:
    horizon = 360
    # Small explicit grid (interpretable, not brute-force)
    lams = [1.0, 2.0, 5.0]
    sigmas = [0.4, 0.6, 0.9]
    proxy_scales = [0.10, 0.25, 0.50]

    rows = []
    for lam in lams:
        for sigma in sigmas:
            p = ContextualBanditNaiveTS(lam=lam, sigma=sigma)
            r = _mean_rpu_for_policy(p, horizon)
            rows.append(Row(label=f"naive lam={lam} sigma={sigma}", reward_per_user=r))

    for lam in lams:
        for sigma in sigmas:
            for ps in proxy_scales:
                p = ContextualBanditDelayAwareTS(lam=lam, sigma=sigma, proxy_value_scale=ps)
                r = _mean_rpu_for_policy(p, horizon)
                rows.append(Row(label=f"delay lam={lam} sigma={sigma} proxy={ps}", reward_per_user=r))

    # show best few configs only (keep output compact)
    rows_sorted = sorted(rows, key=lambda x: x.reward_per_user, reverse=True)
    _print_table(
        f"Tuning comparison (h={horizon}, showing top 12 of {len(rows_sorted)})",
        rows_sorted[:12],
    )


def feature_ablation() -> None:
    horizon = 360
    # Fix TS params to a reasonable default for ablation.
    lam = 2.0
    sigma = 0.6
    proxy = 0.25

    rows = []
    rows.append(Row("best_fixed_in_hindsight", _mean_rpu_best_fixed(horizon)))

    rows.append(
        Row(
            "naive full_features",
            _mean_rpu_for_policy(ContextualBanditNaiveTS(lam=lam, sigma=sigma, featurize_fn=featurize), horizon),
        )
    )
    rows.append(
        Row(
            "naive reduced_features",
            _mean_rpu_for_policy(
                ContextualBanditNaiveTS(lam=lam, sigma=sigma, featurize_fn=featurize_reduced), horizon
            ),
        )
    )

    rows.append(
        Row(
            "delay full_features",
            _mean_rpu_for_policy(
                ContextualBanditDelayAwareTS(lam=lam, sigma=sigma, proxy_value_scale=proxy, featurize_fn=featurize),
                horizon,
            ),
        )
    )
    rows.append(
        Row(
            "delay reduced_features",
            _mean_rpu_for_policy(
                ContextualBanditDelayAwareTS(
                    lam=lam, sigma=sigma, proxy_value_scale=proxy, featurize_fn=featurize_reduced
                ),
                horizon,
            ),
        )
    )

    _print_table(f"Feature ablation (h={horizon})", rows)


def interaction_ablation() -> None:
    """
    Final targeted pass: compare current vs richer interaction features
    using the best TS calibration observed so far.
    """
    horizon = 360
    lam = 5.0
    sigma = 0.4
    proxy = 0.5

    rows = []
    rows.append(Row("best_fixed_in_hindsight", _mean_rpu_best_fixed(horizon)))

    rows.append(
        Row(
            "naive current_features (lam=5 sigma=0.4)",
            _mean_rpu_for_policy(ContextualBanditNaiveTS(lam=lam, sigma=sigma, featurize_fn=featurize), horizon),
        )
    )
    rows.append(
        Row(
            "naive interaction_features (lam=5 sigma=0.4)",
            _mean_rpu_for_policy(
                ContextualBanditNaiveTS(lam=lam, sigma=sigma, featurize_fn=featurize_interactions), horizon
            ),
        )
    )

    rows.append(
        Row(
            "delay current_features (lam=5 sigma=0.4 proxy=0.5)",
            _mean_rpu_for_policy(
                ContextualBanditDelayAwareTS(
                    lam=lam, sigma=sigma, proxy_value_scale=proxy, featurize_fn=featurize
                ),
                horizon,
            ),
        )
    )
    rows.append(
        Row(
            "delay interaction_features (lam=5 sigma=0.4 proxy=0.5)",
            _mean_rpu_for_policy(
                ContextualBanditDelayAwareTS(
                    lam=lam, sigma=sigma, proxy_value_scale=proxy, featurize_fn=featurize_interactions
                ),
                horizon,
            ),
        )
    )

    _print_table(f"Interaction feature ablation (h={horizon}, seeds={SEEDS})", rows)


def main() -> None:
    horizon_comparison()
    tuning_comparison()
    feature_ablation()
    interaction_ablation()


if __name__ == "__main__":
    main()

