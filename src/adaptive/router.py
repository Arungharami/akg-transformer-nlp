"""Deterministic adaptive routing policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class RoutingDecision:
    selected_model: str
    accepted_lightweight: bool
    abstained: bool
    escalation_reason: str | None


def confidence_cascade(confidence: float, threshold: float, has_strong_model: bool = True) -> RoutingDecision:
    if confidence >= threshold:
        return RoutingDecision("lightweight", True, False, None)
    if has_strong_model:
        return RoutingDecision("strong", False, False, "confidence_below_threshold")
    return RoutingDecision("none", False, True, "confidence_below_threshold_or_unavailable")


def calibrated_confidence_cascade(calibrated_confidence: float, threshold: float, budget_ok: bool) -> RoutingDecision:
    if calibrated_confidence >= threshold:
        return RoutingDecision("lightweight", True, False, None)
    if budget_ok:
        return RoutingDecision("strong", False, False, "calibrated_confidence_below_threshold")
    return RoutingDecision("none", False, True, "strong_model_not_within_resource_budget")


def robustness_aware_route(
    calibrated_confidence: float,
    robustness_risk: float,
    threshold: float,
    robustness_threshold: float,
    budget_ok: bool,
) -> RoutingDecision:
    if calibrated_confidence >= threshold and robustness_risk <= robustness_threshold:
        return RoutingDecision("lightweight", True, False, None)
    if budget_ok:
        return RoutingDecision(
            "strong",
            False,
            False,
            "low_calibrated_confidence_or_elevated_robustness_risk",
        )
    return RoutingDecision("none", False, True, "resource_budget_insufficient")
