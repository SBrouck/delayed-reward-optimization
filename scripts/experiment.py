"""
Tune on development seeds, evaluate once on held-out seeds.

    python -m scripts.experiment            # about 3 minutes on 8 cores

Protocol
- Development seeds 0-9 (horizon 360): grid search for each learner and feature map,
  and choice of the best single fixed action (an implementable non-adaptive baseline).
- Test seeds 100-129 (horizon 360): every policy is run once per seed. The best fixed
  action in hindsight is chosen per test seed and is an oracle, not a policy.
- Each seed draws a new simulated world (segment parameters, drift, noise) and seeds
  the policy's own random generator.

Writes results/dev_grid.csv, results/test_runs.csv and results/test_trajectories.csv.
The share of steps spent on the in-app feature highlight (the best fixed action on
development seeds) is logged to show how far each learner is from it.
"""
from __future__ import annotations

import itertools
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import pandas as pd

from adaptive_decision_sim.actions import ACTION_SPACE
from adaptive_decision_sim.policies.contextual_bandit_delay_aware import ContextualBanditDelayAwareTS
from adaptive_decision_sim.policies.contextual_bandit_naive import ContextualBanditNaiveTS
from adaptive_decision_sim.policies.contextual_features import featurize, featurize_interactions
from adaptive_decision_sim.policies.fixed_action import FixedActionPolicy
from adaptive_decision_sim.policies.greedy_proxy import GreedyProxyPolicy
from adaptive_decision_sim.policies.random_policy import RandomPolicy
from adaptive_decision_sim.schemas import ActionType
from adaptive_decision_sim.simulator import CohortInterventionSimulator

HORIZON = 360
DEV_SEEDS = list(range(10))
TEST_SEEDS = list(range(100, 130))
FEATURES = {"base": featurize, "interactions": featurize_interactions}
DEFAULT = {"lam": 2.0, "sigma": 0.6, "proxy_value_scale": 0.25}
GRID_LAM, GRID_SIGMA, GRID_PROXY = [1.0, 2.0, 5.0], [0.4, 0.6, 0.9], [0.10, 0.25, 0.50]
OUT = Path("results")


def make_policy(spec: dict):
    kind = spec["kind"]
    if kind == "random":
        return RandomPolicy()
    if kind == "greedy_proxy":
        return GreedyProxyPolicy()
    if kind == "fixed":
        return FixedActionPolicy(ActionType(spec["action"]))
    f = FEATURES[spec["features"]]
    if kind == "naive":
        return ContextualBanditNaiveTS(lam=spec["lam"], sigma=spec["sigma"], featurize_fn=f)
    if kind == "delay_aware":
        return ContextualBanditDelayAwareTS(lam=spec["lam"], sigma=spec["sigma"],
                                            proxy_value_scale=spec["proxy_value_scale"], featurize_fn=f)
    raise ValueError(kind)


def rollout(args: tuple[dict, int]) -> dict:
    """One episode; returns the per-step reward per eligible user and summary counts."""
    spec, seed = args
    policy = make_policy(spec)
    sim = CohortInterventionSimulator(horizon=HORIZON)
    state = sim.reset(seed=seed)
    policy.reset(seed=seed)
    rewards, actions = [], []
    for _ in range(HORIZON):
        action = policy.select_action(state)
        new_state, info = sim.step(action)
        if callable(getattr(policy, "update", None)):
            policy.update(state, action, new_state, info)
        state = new_state
        rewards.append(info["reward_per_user"])
        actions.append(action.type.value)
    return {**spec, "seed": seed, "rewards": rewards, "cum_reward": sum(rewards),
            "share_inapp_feature_highlight": actions.count("inapp_feature_highlight") / HORIZON}


def run_all(specs: list[dict], seeds: list[int], pool) -> list[dict]:
    return list(pool.map(rollout, [(s, k) for s in specs for k in seeds], chunksize=4))


def learner_grid() -> list[dict]:
    specs = []
    for feats in FEATURES:
        for lam, sigma in itertools.product(GRID_LAM, GRID_SIGMA):
            specs.append({"kind": "naive", "features": feats, "lam": lam, "sigma": sigma})
            for p in GRID_PROXY:
                specs.append({"kind": "delay_aware", "features": feats, "lam": lam, "sigma": sigma,
                              "proxy_value_scale": p})
    return specs


def main() -> None:
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        # 1) Development: grid + fixed actions
        fixed = [{"kind": "fixed", "action": a.value} for a in ACTION_SPACE]
        dev = run_all(learner_grid() + fixed, DEV_SEEDS, pool)
        dev_df = pd.DataFrame([{k: v for k, v in r.items() if k != "rewards"} for r in dev])
        keys = ["kind", "features", "lam", "sigma", "proxy_value_scale", "action"]
        dev_mean = (dev_df.groupby(keys, dropna=False)["cum_reward"].mean().reset_index())
        dev_mean.to_csv(OUT / "dev_grid.csv", index=False, float_format="%.4f")

        chosen: list[tuple[str, dict]] = []
        best_fixed = dev_mean[dev_mean.kind == "fixed"].sort_values("cum_reward").iloc[-1]["action"]
        for kind, feats in itertools.product(["naive", "delay_aware"], FEATURES):
            sub = dev_mean[(dev_mean.kind == kind) & (dev_mean.features == feats)]
            best = sub.sort_values("cum_reward").iloc[-1]
            spec = {"kind": kind, "features": feats, "lam": float(best.lam), "sigma": float(best.sigma)}
            default = {"kind": kind, "features": feats, "lam": DEFAULT["lam"], "sigma": DEFAULT["sigma"]}
            if kind == "delay_aware":
                spec["proxy_value_scale"] = float(best.proxy_value_scale)
                default["proxy_value_scale"] = DEFAULT["proxy_value_scale"]
            chosen += [(f"{kind}/{feats}/default", default), (f"{kind}/{feats}/tuned", spec)]
            print(f"dev best {kind:12s} {feats:12s}: {best.cum_reward:7.2f}  "
                  f"{ {k: spec[k] for k in spec if k not in ('kind', 'features')} }")
        print(f"dev best fixed action: {best_fixed}")

        # 2) Test: each policy once per held-out seed
        policies = [("random", {"kind": "random"}), ("greedy_proxy", {"kind": "greedy_proxy"}),
                    (f"fixed (dev-selected: {best_fixed})", {"kind": "fixed", "action": best_fixed})] + chosen
        test = []
        for label, spec in policies:
            for r in run_all([spec], TEST_SEEDS, pool):
                test.append({"policy": label, **r})
        # Oracle: best fixed action per test seed, in hindsight
        fixed_test = run_all(fixed, TEST_SEEDS, pool)

    fixed_df = pd.DataFrame(fixed_test)
    oracle = fixed_df.loc[fixed_df.groupby("seed")["cum_reward"].idxmax()]
    for _, r in oracle.iterrows():
        test.append({"policy": "oracle: best fixed in hindsight", **r.to_dict()})

    runs = pd.DataFrame([{k: v for k, v in r.items() if k != "rewards"} for r in test])
    runs.to_csv(OUT / "test_runs.csv", index=False, float_format="%.4f")
    traj = pd.DataFrame({p: pd.DataFrame([pd.Series(r["rewards"]).cumsum() for r in test
                                          if r["policy"] == p]).mean() for p in runs.policy.unique()})
    traj.index = traj.index + 1
    traj.index.name = "t"
    traj.to_csv(OUT / "test_trajectories.csv", float_format="%.4f")
    summary = runs.groupby("policy", sort=False).agg(
        mean=("cum_reward", "mean"), sd=("cum_reward", "std"), n=("cum_reward", "count"),
        share_inapp=("share_inapp_feature_highlight", "mean"))
    print(summary.round(2).to_string())


if __name__ == "__main__":
    main()
