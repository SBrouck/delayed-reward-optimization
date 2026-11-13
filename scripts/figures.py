"""
Paper-style figures and the summary table from results/*.csv.

    python -m scripts.figures
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

RES, FIG = Path("results"), Path("figures")
mpl.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9,
    "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "svg.fonttype": "none",
})


def t_ci(x: np.ndarray) -> tuple[float, float, float]:
    m = float(np.mean(x))
    h = float(stats.t.ppf(0.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x)))
    return m, m - h, m + h


def paired_table(runs: pd.DataFrame) -> pd.DataFrame:
    piv = runs.pivot(index="seed", columns="policy", values="cum_reward")
    rows = []
    for feats in ["base", "interactions"]:
        for cfg in ["default", "tuned"]:
            d = piv[f"delay_aware/{feats}/{cfg}"] - piv[f"naive/{feats}/{cfg}"]
            m, lo, hi = t_ci(d.values)
            rows.append({"comparison": f"delay-aware minus naive, {feats}, {cfg}",
                         "mean": m, "ci_lo": lo, "ci_hi": hi})
    for kind in ["naive", "delay_aware"]:
        d = piv[f"{kind}/interactions/tuned"] - piv[f"{kind}/base/tuned"]
        m, lo, hi = t_ci(d.values)
        rows.append({"comparison": f"interactions minus base, {kind.replace('_', '-')}, tuned", "mean": m,
                     "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def fig_trajectories(traj: pd.DataFrame) -> None:
    fixed = [c for c in traj.columns if c.startswith("fixed")][0]
    lines = [
        (fixed, "fixed in-app highlight (chosen on dev seeds)", dict(color="#8c8c8c", lw=1.2)),
        ("naive/base/tuned", "naive TS, tuned", dict(color="#2166ac", lw=1.2)),
        ("delay_aware/base/tuned", "delay-aware TS, tuned", dict(color="#b2182b", lw=1.2)),
        ("naive/base/default", "naive TS, default", dict(color="#2166ac", lw=0.9, ls=(0, (4, 2)))),
        ("delay_aware/base/default", "delay-aware TS, default", dict(color="#b2182b", lw=0.9, ls=(0, (4, 2)))),
        ("random", "uniform random", dict(color="#5aae61", lw=0.9)),
        ("greedy_proxy", "greedy on short-term proxy", dict(color="#9970ab", lw=0.9)),
    ]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.9), gridspec_kw={"width_ratios": [1, 1]})
    for col, lab, st in lines:
        a.plot(traj.index, traj[col], label=lab, **st)
        if col != fixed:
            b.plot(traj.index, traj[col], **st)
    a.set_title("(a) All policies", loc="left")
    b.set_title("(b) Without the fixed action", loc="left")
    for ax in (a, b):
        ax.axhline(0, color="k", lw=0.4)
        ax.set_xlabel("Day")
    a.set_ylabel("Cumulative reward per eligible user")
    fig.legend(*a.get_legend_handles_labels(), ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(FIG / "fig1_test_trajectories.svg", bbox_inches="tight")
    plt.close(fig)


def fig_dev_vs_test(runs: pd.DataFrame, dev: pd.DataFrame, paired: pd.DataFrame) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.8), gridspec_kw={"width_ratios": [1.25, 1]})
    y = np.arange(len(paired))[::-1]
    a.errorbar(paired["mean"], y, xerr=[paired["mean"] - paired["ci_lo"], paired["ci_hi"] - paired["mean"]],
               fmt="o", color="k", ms=3, capsize=2, lw=0.8)
    a.axvline(0, color="k", lw=0.4)
    a.set_yticks(y, [c.replace(", tuned", ", tun.").replace(", default", ", def.") for c in paired["comparison"]])
    a.set_xlabel("Paired difference in cumulative reward (test)")
    a.set_title("(a) Mean and 95% t-interval over 30 seeds", loc="left")

    test_mean = runs.groupby("policy")["cum_reward"].mean()
    for kind, color in [("naive", "#2166ac"), ("delay_aware", "#b2182b")]:
        for feats, marker in [("base", "o"), ("interactions", "s")]:
            for cfg, fill in [("default", "white"), ("tuned", color)]:
                pol = f"{kind}/{feats}/{cfg}"
                spec = runs[runs.policy == pol].iloc[0]
                m = (dev.kind == kind) & (dev.features == feats) & np.isclose(dev.lam, spec.lam) \
                    & np.isclose(dev.sigma, spec.sigma)
                if kind == "delay_aware":
                    m &= np.isclose(dev.proxy_value_scale, spec.proxy_value_scale)
                b.scatter(dev[m].cum_reward.iloc[0], test_mean[pol], marker=marker, s=22,
                          facecolor=fill, edgecolor=color, lw=0.9, zorder=3)
    lim = [30, 90]
    b.plot(lim, lim, color="k", lw=0.4, ls=":")
    b.set_xlim(lim), b.set_ylim(lim)
    b.set_xlabel("Development seeds 0-9")
    b.set_ylabel("Test seeds 100-129")
    b.set_title("(b) Mean cumulative reward", loc="left")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", mec="#2166ac", mfc="#2166ac", label="naive"),
         Line2D([], [], marker="o", ls="", mec="#b2182b", mfc="#b2182b", label="delay-aware"),
         Line2D([], [], marker="s", ls="", mec="k", mfc="white", label="interactions"),
         Line2D([], [], marker="o", ls="", mec="k", mfc="white", label="default (hollow)")]
    b.legend(handles=h, loc="upper left", fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_paired_and_dev_vs_test.svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG.mkdir(exist_ok=True)
    runs = pd.read_csv(RES / "test_runs.csv")
    dev = pd.read_csv(RES / "dev_grid.csv")
    traj = pd.read_csv(RES / "test_trajectories.csv", index_col=0)
    paired = paired_table(runs)
    paired.to_csv(RES / "test_paired_differences.csv", index=False, float_format="%.3f")
    print(paired.round(2).to_string(index=False))
    fig_trajectories(traj)
    fig_dev_vs_test(runs, dev, paired)


if __name__ == "__main__":
    main()
