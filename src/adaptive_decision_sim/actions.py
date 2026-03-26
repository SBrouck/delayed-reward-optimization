from __future__ import annotations

from .schemas import Action, ActionType, Channel


def get_action_space() -> dict[ActionType, Action]:
    """
    Frozen action space: exactly 10 interpretable interventions.
    Values below are calibrated to create realistic trade-offs:
    - Higher pressure => higher fatigue and complaint risk
    - Discounts => higher direct cost, higher short-term lift, some fatigue
    - Bundle => strong lift + strong fatigue/cost/risk
    """

    actions: list[Action] = [
        Action(
            type=ActionType.NO_ACTION,
            name="No action",
            channel=Channel.NONE,
            pressure_level=0,
            discount_rate=0.0,
            direct_cost_per_user=0.00,
            fatigue_delta=0.00,
        ),
        Action(
            type=ActionType.EMAIL_VALUE_REMINDER,
            name="Email: product value reminder (low pressure)",
            channel=Channel.EMAIL,
            pressure_level=1,
            discount_rate=0.0,
            direct_cost_per_user=0.01,
            fatigue_delta=0.03,
        ),
        Action(
            type=ActionType.PUSH_GENTLE_NUDGE,
            name="Push: gentle nudge (single notification)",
            channel=Channel.PUSH,
            pressure_level=1,
            discount_rate=0.0,
            direct_cost_per_user=0.005,
            fatigue_delta=0.06,
        ),
        Action(
            type=ActionType.INAPP_FEATURE_HIGHLIGHT,
            name="In-app: feature highlight banner",
            channel=Channel.IN_APP,
            pressure_level=1,
            discount_rate=0.0,
            direct_cost_per_user=0.002,
            fatigue_delta=0.02,
        ),
        Action(
            type=ActionType.EMAIL_WHATS_NEW_DIGEST,
            name="Email: “what’s new” digest",
            channel=Channel.EMAIL,
            pressure_level=1,
            discount_rate=0.0,
            direct_cost_per_user=0.012,
            fatigue_delta=0.03,
        ),
        Action(
            type=ActionType.PUSH_STRONG_REACTIVATION,
            name="Push: strong reactivation prompt",
            channel=Channel.PUSH,
            pressure_level=3,
            discount_rate=0.0,
            direct_cost_per_user=0.007,
            fatigue_delta=0.20,
        ),
        Action(
            type=ActionType.DISCOUNT_10_7D,
            name="Limited-time discount: 10% for 7 days",
            channel=Channel.EMAIL,
            pressure_level=2,
            discount_rate=0.10,
            direct_cost_per_user=0.10,
            fatigue_delta=0.10,
        ),
        Action(
            type=ActionType.DISCOUNT_25_3D,
            name="Limited-time discount: 25% for 3 days",
            channel=Channel.EMAIL,
            pressure_level=2,
            discount_rate=0.25,
            direct_cost_per_user=0.45,
            fatigue_delta=0.15,
        ),
        Action(
            type=ActionType.SUPPORT_OUTREACH_OFFER,
            name="Support outreach offer",
            channel=Channel.SUPPORT,
            pressure_level=1,
            discount_rate=0.0,
            direct_cost_per_user=0.05,
            fatigue_delta=0.04,
        ),
        Action(
            type=ActionType.WINBACK_BUNDLE,
            name="Winback bundle (strong push + email + 10% discount)",
            channel=Channel.BUNDLE,
            pressure_level=3,
            discount_rate=0.10,
            direct_cost_per_user=0.26,
            fatigue_delta=0.28,
        ),
    ]

    space = {a.type: a for a in actions}
    if len(space) != 10:
        raise RuntimeError("Action space must contain exactly 10 unique actions.")
    return space


ACTION_SPACE = get_action_space()

