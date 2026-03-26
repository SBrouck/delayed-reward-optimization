from __future__ import annotations

from ..schemas import Action, ObservableState


def featurize(state: ObservableState, action: Action) -> list[float]:
    """
    Small, interpretable feature vector for (context, action).
    Keeps the model auditable and stable.
    """
    # Context (8)
    x = [
        1.0,  # intercept
        state.price_sensitive_share,
        state.recent_engagement_proxy,
        state.recent_reactivation_rate_7d,
        state.recent_revenue_per_eligible_user_30d,
        state.fatigue_index,
        min(1.0, state.days_since_last_intervention / 14.0),
        state.seasonality_indicator / 6.0,
    ]

    # Action (simple, interpretable)
    x += [
        action.pressure_level / 3.0,
        action.discount_rate / 0.25,
        action.direct_cost_per_user,  # already in $/user units
        action.fatigue_delta,
    ]

    # Channel one-hot (5)
    ch = action.channel.value
    x += [
        1.0 if ch == "none" else 0.0,
        1.0 if ch == "email" else 0.0,
        1.0 if ch == "push" else 0.0,
        1.0 if ch == "in_app" else 0.0,
        1.0 if ch == "support" else 0.0,
    ]
    # Bundle implicitly represented via pressure/discount/cost/fatigue; keep no extra flag.

    return x


def featurize_reduced(state: ObservableState, action: Action) -> list[float]:
    """
    Feature ablation: remove 2 key context signals to test whether context is actually useful.
    Removed:
      - recent_reactivation_rate_7d
      - fatigue_index
    """
    x = [
        1.0,
        state.price_sensitive_share,
        state.recent_engagement_proxy,
        state.recent_revenue_per_eligible_user_30d,
        min(1.0, state.days_since_last_intervention / 14.0),
        state.seasonality_indicator / 6.0,
    ]

    x += [
        action.pressure_level / 3.0,
        action.discount_rate / 0.25,
        action.direct_cost_per_user,
        action.fatigue_delta,
    ]

    ch = action.channel.value
    x += [
        1.0 if ch == "none" else 0.0,
        1.0 if ch == "email" else 0.0,
        1.0 if ch == "push" else 0.0,
        1.0 if ch == "in_app" else 0.0,
        1.0 if ch == "support" else 0.0,
    ]
    return x


def featurize_interactions(state: ObservableState, action: Action) -> list[float]:
    """
    Richer but still interpretable feature map with explicit interaction terms.

    Goal: test whether the main limitation is representation (linear model needs the right crosses)
    rather than policy class.

    Interactions included (examples):
      - price_sensitive_share × discount_level
      - price_sensitive_share × messaging intensity (non-discount)
      - fatigue_index × pressure_level
      - days_since_last_intervention × action attributes
      - recent_engagement_proxy × push/email pressure
      - recent_reactivation_rate_7d × action attributes
    """
    # Base features (reuse original map)
    base = featurize(state, action)

    ps = state.price_sensitive_share
    fat = state.fatigue_index
    dsl = min(1.0, state.days_since_last_intervention / 14.0)
    eng = state.recent_engagement_proxy
    reac = state.recent_reactivation_rate_7d

    pressure = action.pressure_level / 3.0
    discount = action.discount_rate / 0.25
    is_discount = 1.0 if action.discount_rate > 0 else 0.0
    is_messaging = 1.0 if action.discount_rate == 0 and action.channel.value in {"email", "push", "in_app"} else 0.0
    is_push = 1.0 if action.channel.value == "push" else 0.0
    is_email = 1.0 if action.channel.value == "email" else 0.0

    interactions = [
        # Segment-response structure
        ps * discount,
        ps * is_discount,
        ps * is_messaging * pressure,
        (1.0 - ps) * is_messaging * pressure,
        # Fatigue-risk/response structure
        fat * pressure,
        fat * is_push * pressure,
        fat * is_email * pressure,
        # Timing sensitivity
        dsl * pressure,
        dsl * discount,
        dsl * is_messaging,
        # Recent ops signals interacting with action choices
        eng * is_push * pressure,
        eng * is_email * pressure,
        eng * discount,
        reac * pressure,
        reac * discount,
        reac * is_messaging,
    ]

    return base + interactions

