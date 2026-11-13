# Delay-Aware Credit Assignment for Linear Thompson Sampling in a Synthetic Intervention Simulator

A simulation study of contextual bandits that learn from delayed, censored and noisy outcomes, with hyperparameters tuned on development seeds and results reported on held-out seeds.

## Abstract

A policy chooses one of ten interventions per day (reminder e-mails, push notifications, discounts, ...) for a user cohort. Costs and fatigue are immediate, but reactivation, revenue and complaints only become visible after random delays of 1 to 50 days. We compare two linear Thompson sampling (TS) learners: a naive one that regresses each day's observed reward on that day's decision, and a delay-aware one that applies an immediate partial update, then corrects the original decision once its outcomes have matured. Everything runs in a synthetic simulator written for this study; no real users or product data are involved. Hyperparameters are tuned on 10 development worlds and evaluated once on 30 held-out worlds. Delay-aware updates help with the richer feature map (+12.2 reward per user, 95% CI [0.6, 23.7]) but not with the base map after tuning (−6.5, [−26.1, 13.1]). Both learners recover less than a quarter of the reward of the best fixed action (292.8), which a non-adaptive rule selects on the development worlds and which is also the best fixed action in hindsight on every test world. The main limitation is that all conclusions are properties of this one simulator.

## 1. Simulator

The environment (`src/adaptive_decision_sim/simulator.py`, design notes in `docs/simulator.md`) models one cohort of 8,000 to 20,000 eligible users over 360 days. Each seed draws a new world: segment response rates, revenue scales, a mean-reverting drift of baseline propensities, daily shocks and weekly seasonality.

- **Actions.** Ten fixed interventions with a channel, pressure level, discount rate, direct cost and fatigue increment (`actions.py`).
- **Outcomes.** Each decision schedules three events: 7-day reactivation rate (delay 5-14 days), 30-day revenue per eligible user (24-50 days) and complaint rate (1-10 days).
- **Reward per eligible user on day t.** R_t = V_t − C_t − F_t − K_t. Cost C_t and fatigue penalty F_t are immediate. Value V_t (revenue + 1.5 × reactivation rate) and risk K_t (6 × complaint rate, plus 8 × the excess above 0.4%) count only events that mature on day t, whichever decision produced them.
- **Observation.** The policy sees a noisy dashboard: exponential moving averages of matured outcomes only, with 7% missing attributions, revenue under-reported by 8%, and Gaussian measurement noise. Latent parameters are hidden.

## 2. Policies

| Policy | Learns from |
|---|---|
| Uniform random | nothing |
| Greedy on short-term proxy | a fixed score that favours pressure and discounts (always plays the 25% discount) |
| Fixed action, chosen on dev seeds | nothing; the single action with the highest mean reward on development seeds |
| Naive linear TS | each day's total reward R_t, regressed on that day's (state, action) features |
| Delay-aware linear TS | at decision time, the immediate penalties plus a proxy value (scale × engagement EMA); when all three events of that decision have matured, a correction (matured value − matured risk − proxy) on the same features |
| Oracle: best fixed in hindsight | per test seed, the best of the ten constant policies; an upper reference, not implementable |

Both learners use Bayesian linear regression with prior precision λ and noise scale σ, and one of two feature maps: *base* (17 features: context, action attributes, channel one-hot) or *interactions* (33 features: base plus segment × discount, fatigue × pressure and similar crosses). The delay-aware learner uses the known reward formula to convert matured events into value and risk.

## 3. Protocol

- **Development (seeds 0-9).** For each learner and feature map, grid search over λ ∈ {1, 2, 5}, σ ∈ {0.4, 0.6, 0.9} and, for the delay-aware learner, proxy scale ∈ {0.10, 0.25, 0.50}. The fixed action is also chosen here.
- **Test (seeds 100-129).** Every policy runs once per seed with horizon 360, both with the default setting (λ = 2, σ = 0.6, proxy 0.25) and the tuned one. The metric is cumulative reward per eligible user. Differences are paired by seed (same world) and reported as mean with a 95% t-interval over 30 seeds.

## 4. Results

<p align="center"><img src="figures/fig1_test_trajectories.svg" width="720"></p>

*Figure 1. Mean cumulative reward on the 30 test seeds. Solid: tuned on development seeds; dashed: default hyperparameters. Base feature map.*

| Test seeds 100-129 (mean ± sd) | Base features | Interaction features |
|---|---|---|
| Naive TS, default | 39.0 ± 26.0 | 39.5 ± 34.4 |
| Naive TS, tuned | 64.8 ± 47.9 | 48.1 ± 39.1 |
| Delay-aware TS, default | 41.6 ± 27.7 | 48.2 ± 27.3 |
| Delay-aware TS, tuned | 58.3 ± 41.1 | 60.3 ± 30.1 |

*Table 1. Cumulative reward per eligible user over 360 days. Reference policies: fixed in-app highlight 292.8 ± 51.7, uniform random 22.7 ± 23.7, greedy proxy −84.4 ± 26.7. Source: `results/test_runs.csv`.*

<p align="center"><img src="figures/fig2_paired_and_dev_vs_test.svg" width="720"></p>

*Figure 2. (a) Paired test differences. (b) Mean reward of each configuration on development and test seeds; points below the diagonal did worse on held-out worlds than during tuning.*

**Delay-aware updates help only in some configurations.** With the interaction features, the delay-aware learner beats the naive one by 8.8 (CI [0.5, 17.0]) at default settings and 12.2 ([0.6, 23.7]) after tuning. With the base features the difference is not resolved: +2.6 ([−2.8, 8.1]) at default and −6.5 ([−26.1, 13.1]) after tuning (Fig. 2a).

**Tuning on development seeds overfits.** The tuned naive learner with interaction features scores 85.2 on the development seeds and 48.1 on the test seeds (Fig. 2b). On held-out worlds, adding interaction features to the tuned naive learner changes its reward by −16.7 ([−37.9, 4.5]), whereas on development seeds it appeared to add 19%.

**A fixed action dominates.** The in-app feature highlight is the best fixed action on the development seeds and the best fixed action in hindsight on all 30 test seeds. The learners reach 13% to 22% of its reward. They play it on 16% to 36% of days. Actions also have persistent effects through cohort fatigue, which a contextual bandit that treats each day independently does not model; this is a plausible reason for the gap, not tested here. The greedy proxy policy, which always plays the 25% discount, loses money.

## 5. Limitations

- One hand-written simulator with fixed functional forms. The ranking of policies depends on its calibration, and the dominance of one fixed action suggests the environment offers little that context can exploit.
- The delay-aware learner knows the exact reward formula and the number of events per decision. It also uses a single hand-set proxy (engagement EMA).
- Thompson sampling with a linear reward model is the only learner class; no regret bound, delayed-feedback bandit algorithm from the literature, or reinforcement learning baseline is included.
- 30 test seeds; several intervals are wide.

## Reproducibility

Pure Python for the simulator and policies (no dependencies). The experiment uses pandas, SciPy and Matplotlib, pinned in `pyproject.toml`.

```sh
make env          # uv venv + editable install with pinned extras
make test         # simulator sanity tests (determinism, delays, censoring, fatigue)
make experiment   # dev grid (820 runs) + test runs, about 2 minutes on 8 cores -> results/*.csv
make figures      # figures/*.svg and results/test_paired_differences.csv
make example      # a 10-step episode printed to the terminal
```

| Path | Content |
|---|---|
| `src/adaptive_decision_sim/simulator.py` | Environment, delayed event queue, reward |
| `src/adaptive_decision_sim/actions.py` | Action space |
| `src/adaptive_decision_sim/policies/` | Random, greedy, fixed, naive and delay-aware TS, best fixed in hindsight |
| `scripts/experiment.py` | Development tuning and held-out evaluation |
| `scripts/figures.py` | Figures and paired differences |
| `docs/simulator.md` | Simulator design notes |

Code released under the MIT license.
