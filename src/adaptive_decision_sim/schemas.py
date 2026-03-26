from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal


class Channel(str, Enum):
    NONE = "none"
    EMAIL = "email"
    PUSH = "push"
    IN_APP = "in_app"
    SUPPORT = "support"
    BUNDLE = "bundle"


class ActionType(str, Enum):
    NO_ACTION = "no_action"
    EMAIL_VALUE_REMINDER = "email_value_reminder"
    PUSH_GENTLE_NUDGE = "push_gentle_nudge"
    INAPP_FEATURE_HIGHLIGHT = "inapp_feature_highlight"
    EMAIL_WHATS_NEW_DIGEST = "email_whats_new_digest"
    PUSH_STRONG_REACTIVATION = "push_strong_reactivation"
    DISCOUNT_10_7D = "discount_10_7d"
    DISCOUNT_25_3D = "discount_25_3d"
    SUPPORT_OUTREACH_OFFER = "support_outreach_offer"
    WINBACK_BUNDLE = "winback_bundle"


@dataclass(frozen=True)
class Action:
    """
    Explicit, interpretable intervention action.
    This is intentionally NOT a parametric tuple; it's one of 10 concrete actions.
    """

    type: ActionType
    name: str
    channel: Channel
    pressure_level: int  # 0..3 (interpretable: higher => more intrusive)
    discount_rate: float  # 0.0..0.25
    direct_cost_per_user: float  # expected immediate cost, e.g. discount + ops
    fatigue_delta: float  # how much the action increases cohort fatigue


class OutcomeType(str, Enum):
    PROXY_ENGAGEMENT = "proxy_engagement"
    REACTIVATION_7D = "reactivation_7d"
    REVENUE_30D = "revenue_30d"
    COMPLAINT = "complaint"


@dataclass(frozen=True)
class OutcomeEvent:
    """
    A delayed outcome that becomes observable only at due_time.
    `value` is an aggregated cohort outcome (rate or $/user depending on type).
    """

    due_time: int
    created_time: int
    action_type: ActionType
    outcome_type: OutcomeType
    value: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class LatentState:
    """
    Internal simulator state not exposed to the policy.
    """

    time: int
    cohort_size: int
    price_sensitive_share: float  # true segment mix
    fatigue: float  # true fatigue index
    days_since_last_intervention: int
    # Per-segment, per-action responsiveness for 7D reactivation (probability lift scale).
    # Keys: segment in {"price_sensitive","not_price_sensitive"} -> ActionType -> lift coefficient
    reactivation_lift: dict[str, dict[ActionType, float]]
    # Per-segment complaint propensity multipliers by action.
    complaint_mult: dict[str, dict[ActionType, float]]
    # Baselines (can drift stochastically).
    base_reactivation_prob: dict[str, float]  # segment -> base p
    base_revenue_per_reactivated: dict[str, float]  # segment -> $ per reactivated user
    # Shock and seasonality
    day_of_week: int  # 0..6
    shock: float  # transient multiplicative factor


@dataclass(frozen=True)
class ObservableState:
    """
    Compact policy-facing aggregated state (8 features, frozen).
    All fields are observable and may be noisy / partially delayed.
    """

    time: int
    cohort_size: int
    price_sensitive_share: float
    recent_engagement_proxy: float
    recent_reactivation_rate_7d: float
    recent_revenue_per_eligible_user_30d: float
    fatigue_index: float
    days_since_last_intervention: int
    seasonality_indicator: int  # day_of_week 0..6


@dataclass(frozen=True)
class StepInfo:
    """
    Minimal step info (dict-friendly) for traceability.
    """

    time: int
    action: Action
    matured_events: tuple[OutcomeEvent, ...]
    pending_events_count: int
    # Reward timing:
    # - cost: immediate (known at action time)
    # - fatigue penalty: immediate (current fatigue after applying action)
    # - value: only from outcomes that matured *now* (delayed/censored)
    # - risk: only from complaints that matured *now* (delayed/censored)
    #
    # For learning/comparison we expose per-eligible-user reward (scale-invariant),
    # while also logging total ($ / counts) for business interpretation.
    reward_components_per_user: dict[Literal["value", "cost", "fatigue", "risk"], float]
    reward_per_user: float
    reward_components_total: dict[Literal["value", "cost", "fatigue", "risk"], float]
    reward_total: float


@dataclass(frozen=True)
class StepResult:
    state: ObservableState
    info: StepInfo


@dataclass(frozen=True)
class LogRecord:
    time: int
    action: Action
    state_before: ObservableState
    matured_events: tuple[OutcomeEvent, ...]
    pending_events_count: int
    reward_components_per_user: dict[Literal["value", "cost", "fatigue", "risk"], float]
    reward_per_user: float
    reward_components_total: dict[Literal["value", "cost", "fatigue", "risk"], float]
    reward_total: float

