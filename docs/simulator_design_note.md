## Simulator design note (Phase 1 hardening)

This simulator is a cohort-level environment for repeated intervention decisions under delayed, noisy outcomes.
It is designed to feel like an operational product setting: the decision policy sees imperfect dashboard metrics, while the simulator maintains latent truth and a delayed outcome pipeline.

### Delay (maturation + censoring)
- Outcomes are created at decision time and scheduled as `OutcomeEvent`s with a future `due_time`.
- At each step, only events with `due_time <= now` become visible (“matured”); all others remain pending (censored).
- Distinct bounded delay distributions:
  - **Complaint**: mostly 1–4 days, with a tail out to ~10 days (fast user reactions + logging lag).
  - **7-day reactivation**: centered ~7–9 days, bounded 5–14 days (needs a week window + operational lag).
  - **30-day revenue**: centered ~30–35 days, bounded 24–50 days (longer window + late recognition tail).

### Noise
- Cohort outcomes (reactivation and complaint) are sampled with cohort-level variability (rate noise from finite samples).
- Revenue per eligible user is noisy and heteroskedastic (bigger expected value → bigger variance).
- Observable state includes explicit measurement noise.

### Drift (slow non-stationarity)
We add small, controlled drift so the world is not perfectly stationary:
- Base segment reactivation probabilities follow a **mean-reverting random walk** (slowly varying baseline propensity).
- Segment responsiveness scales (`lift_scale`) drift slowly within a tight band.
This is gradual enough for policies to learn, but real enough to make “delayed feedback under changing conditions” defensible.

### Segment heterogeneity (two segments, moderate differences)
Segments:
- `price_sensitive`
- `not_price_sensitive`

Differences:
- Price-sensitive users respond more to **discount actions**.
- Not-price-sensitive users respond more to **value/feature messaging** actions.
- Complaint sensitivity differs moderately across segments (e.g., price-sensitive less annoyed by discounts, more annoyed by push pressure).

### Observable vs latent (policy sees imperfect dashboards)
Latent state holds true segment parameters, fatigue, shocks, and drifted baselines.
The policy-facing observable state is compact and imperfect:
- “Recent” metrics are EMAs based on **matured events only** (delayed by construction).
- Some matured outcomes are **missing** from dashboards (imperfect attribution/instrumentation).
- Some metrics are **biased** (e.g., revenue under-reporting; engagement slightly inflated under high fatigue).

### Reward timing (coherent horizons)
Reward is computed with strict timing:
- **Cost**: immediate (at action time).
- **Fatigue penalty**: immediate (applies now, after fatigue updates).
- **Value**: only from **matured** reactivation/revenue outcomes arriving now.
- **Risk**: only from **matured** complaint outcomes arriving now.

For learning/comparison we compute **per-eligible-user reward** (scale-invariant), and log totals separately for business interpretation.

### Intentional simplifications (by design)
- One cohort-level decision per day (no per-user targeting).
- No creative optimization, no channel frequency caps per individual.
- No budget constraints or safety constraints as optimization constraints (only reflected in reward components).
- No policy learning in Phase 1; the simulator is environment-only.

