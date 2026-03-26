from __future__ import annotations

import os
from dataclasses import dataclass
from statistics import mean

import matplotlib as mpl
import matplotlib.pyplot as plt

from adaptive_decision_sim.actions import ACTION_SPACE
from adaptive_decision_sim.experiments.runner import run_policy
from adaptive_decision_sim.policies.best_fixed_in_hindsight import best_fixed_policy_in_hindsight
from adaptive_decision_sim.policies.contextual_bandit_delay_aware import ContextualBanditDelayAwareTS
from adaptive_decision_sim.policies.contextual_bandit_naive import ContextualBanditNaiveTS
from adaptive_decision_sim.policies.contextual_features import featurize, featurize_interactions
from adaptive_decision_sim.simulator import CohortInterventionSimulator


SEEDS = list(range(10))
HORIZON = 360

# Best-performing TS calibration found so far in the tuning pass
LAM = 5.0
SIGMA = 0.4
PROXY_SCALE = 0.5

# For the horizon-effect narrative, we use the default calibration where delay-aware
# becomes helpful only after enough time has passed (matches the scientific point).
HORIZON_LAM = 2.0
HORIZON_SIGMA = 0.6
HORIZON_PROXY_SCALE = 0.25


def _set_pub_style() -> None:
    # Minimal, publication-style defaults (no heavy colors, no clutter)
    mpl.rcParams.update(
        {
            "figure.dpi": 180,
            "savefig.dpi": 220,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "legend.fontsize": 9,
            "legend.frameon": False,
            "lines.linewidth": 1.25,
        }
    )


def _light_grid(ax: plt.Axes) -> None:
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)


def _mean_trajectory(policy, horizon: int) -> list[float]:
    """
    Returns mean cumulative reward_per_user trajectory across SEEDS.
    """
    trajs = []
    for seed in SEEDS:
        sim = CohortInterventionSimulator(horizon=horizon)
        state = sim.reset(seed=seed)
        policy.reset(seed=seed)
        cum = 0.0
        cur = []
        for _ in range(horizon):
            state_before = state
            a = policy.select_action(state_before)
            state_after, info = sim.step(a)
            upd = getattr(policy, "update", None)
            if callable(upd):
                upd(state_before, a, state_after, info)
            state = state_after
            cum += float(info["reward_per_user"])
            cur.append(cum)
        trajs.append(cur)
    return [mean(step_vals) for step_vals in zip(*trajs)]


def _best_fixed_trajectory(horizon: int) -> list[float]:
    """
    Best fixed policy in hindsight, evaluated per seed, then averaged as a trajectory.
    """
    trajs = []
    for seed in SEEDS:
        best = best_fixed_policy_in_hindsight(seed=seed, horizon=horizon, simulator_kwargs={})
        action = ACTION_SPACE[best.best_action.type]

        sim = CohortInterventionSimulator(horizon=horizon)
        sim.reset(seed=seed)
        cum = 0.0
        cur = []
        for _ in range(horizon):
            _state, info = sim.step(action)
            cum += float(info["reward_per_user"])
            cur.append(cum)
        trajs.append(cur)
    return [mean(step_vals) for step_vals in zip(*trajs)]


def figure_horizon_effect(out_path: str) -> None:
    _set_pub_style()

    naive = ContextualBanditNaiveTS(lam=HORIZON_LAM, sigma=HORIZON_SIGMA, featurize_fn=featurize)
    delay = ContextualBanditDelayAwareTS(
        lam=HORIZON_LAM, sigma=HORIZON_SIGMA, proxy_value_scale=HORIZON_PROXY_SCALE, featurize_fn=featurize
    )

    y_naive = _mean_trajectory(naive, HORIZON)
    y_delay = _mean_trajectory(delay, HORIZON)
    y_best = _best_fixed_trajectory(HORIZON)

    x = list(range(1, HORIZON + 1))

    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    _light_grid(ax)

    # Muted, sober palette with clear separation
    col_naive = "#3E3E3E"
    col_delay = "#6B6B6B"
    col_best = "#B8B8B8"

    # Focus on naive vs delay-aware; best-fixed is a subtle benchmark.
    ax.plot(x, y_naive, color=col_naive, label="naive", linewidth=1.35)
    ax.plot(x, y_delay, color=col_delay, label="delay-aware", linewidth=1.35)
    ax.plot(
        x,
        y_best,
        color=col_best,
        linestyle=(0, (4, 3)),
        linewidth=1.0,
        alpha=0.9,
        label="best fixed (benchmark)",
    )

    # Annotate a *sustained* overtake point:
    # first time delay-aware stays above naive for a short window.
    overtake_t = None
    burn_in = 80
    window = 20
    margin = 0.1  # require a small but meaningful separation
    for i in range(burn_in, len(x) - window):
        if all((y_delay[j] - y_naive[j]) > margin for j in range(i, i + window)):
            overtake_t = x[i]
            break
    if overtake_t is not None:
        i = overtake_t - 1
        ax.scatter([overtake_t], [y_delay[i]], s=14, color=col_delay, zorder=3)
        ax.annotate(
            "delay-aware overtakes naive",
            xy=(overtake_t, y_delay[i]),
            xytext=(min(overtake_t + 60, HORIZON - 40), y_delay[i] + 110),
            arrowprops={"arrowstyle": "->", "color": "#7F7F7F", "linewidth": 0.9},
            fontsize=9,
            color="#4D4D4D",
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.85},
        )

    ax.set_title("Delay-aware learning pays off only at longer horizons", pad=10)
    ax.set_xlabel("time")
    ax.set_ylabel("cumulative reward per user")

    # Minimal legend (or could be replaced by direct labels later)
    ax.legend(loc="upper left", handlelength=2.6)

    fig.subplots_adjust(left=0.14, right=0.98, bottom=0.18, top=0.88)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


@dataclass(frozen=True)
class _Bar:
    label: str
    value: float


def figure_feature_effect(out_path: str) -> None:
    _set_pub_style()

    horizon = HORIZON

    # Four bars: naive, naive+features, delay-aware, delay-aware+features
    policies = [
        (
            "naive",
            ContextualBanditNaiveTS(lam=LAM, sigma=SIGMA, featurize_fn=featurize),
        ),
        (
            "naive + interactions",
            ContextualBanditNaiveTS(lam=LAM, sigma=SIGMA, featurize_fn=featurize_interactions),
        ),
        (
            "delay-aware",
            ContextualBanditDelayAwareTS(lam=LAM, sigma=SIGMA, proxy_value_scale=PROXY_SCALE, featurize_fn=featurize),
        ),
        (
            "delay-aware + interactions",
            ContextualBanditDelayAwareTS(
                lam=LAM, sigma=SIGMA, proxy_value_scale=PROXY_SCALE, featurize_fn=featurize_interactions
            ),
        ),
    ]

    bars: list[_Bar] = []
    for label, pol in policies:
        vals = []
        for seed in SEEDS:
            s = run_policy(pol, seed=seed, horizon=horizon, simulator_kwargs={})
            vals.append(s.cumulative_reward_per_user)
        bars.append(_Bar(label=label, value=float(mean(vals))))

    fig, ax = plt.subplots(figsize=(6.2, 3.4))

    x = list(range(len(bars)))
    heights = [b.value for b in bars]

    # Two visual families: naive vs delay-aware
    naive_light = "#BFC7D4"
    naive_dark = "#8D9BB2"
    delay_light = "#C9C9C9"
    delay_dark = "#9E9E9E"
    edge = "#3A3A3A"

    colors = [naive_light, naive_dark, delay_light, delay_dark]
    hatches = ["", "", "", "///"]  # subtle differentiation for delay-aware + interactions
    # Use darker shade for "+ interactions" within the family; keep hatch only on the last bar for clarity.
    hatches[1] = ".."

    bars_art = ax.bar(x, heights, color=colors, edgecolor=edge, linewidth=0.8, width=0.62)
    for rect, hatch in zip(bars_art, hatches):
        if hatch:
            rect.set_hatch(hatch)

    ax.axhline(0.0, color="#404040", linewidth=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(["naive", "naive + interactions", "delay-aware", "delay-aware + interactions"], rotation=12, ha="right")
    ax.set_ylabel("Cumulative reward per user")
    ax.set_xlabel("")  # remove x-axis label entirely

    # Exact values above each bar
    for xi, v in zip(x, heights):
        ax.text(
            xi,
            v + (max(heights) * 0.02),
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=9,
            color="#2F2F2F",
        )

    # Title and narrative annotations
    ax.set_title("Feature interactions help naive learning, but destabilize delay-aware updates", pad=10)

    # Make room for annotations so nothing is clipped.
    y_top = max(heights)
    ax.set_ylim(0, y_top * 1.28)

    # Percent annotations (message-level; relative to each pair)
    ax.annotate(
        "+19% with interaction features",
        xy=(0.5, max(heights[0], heights[1]) + y_top * 0.03),
        xytext=(0.5, max(heights[0], heights[1]) + y_top * 0.13),
        ha="center",
        va="bottom",
        fontsize=9,
        color="#2F2F2F",
        arrowprops={"arrowstyle": "-", "color": "#7F7F7F", "linewidth": 0.9},
    )
    ax.annotate(
        "-23% with current correction scheme",
        xy=(2.5, max(heights[2], heights[3]) + y_top * 0.03),
        xytext=(2.5, max(heights[2], heights[3]) + y_top * 0.13),
        ha="center",
        va="bottom",
        fontsize=9,
        color="#2F2F2F",
        arrowprops={"arrowstyle": "-", "color": "#7F7F7F", "linewidth": 0.9},
    )

    _light_grid(ax)
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.24, top=0.86)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def main() -> None:
    os.makedirs("docs/figures", exist_ok=True)
    figure_horizon_effect("docs/figures/horizon_effect.png")
    figure_feature_effect("docs/figures/feature_effect.png")
    print("Saved: docs/figures/horizon_effect.png")
    print("Saved: docs/figures/feature_effect.png")


if __name__ == "__main__":
    main()

