"""Deterministic, auditable credit decision logic."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

DecisionTier = Literal["APPROVE", "MANUAL_REVIEW", "DECLINE"]


@dataclass(frozen=True)
class DecisionResult:
    tier: DecisionTier
    reason: str


def evaluate_application(
    prob_default: float,
    prior_default: bool,
    emp_length_missing: bool,
) -> DecisionResult:
    if not (0.0 <= prob_default <= 1.0):
        raise ValueError(f"prob_default must be in [0, 1], got {prob_default}")

    if prob_default >= 0.50 or (prob_default >= 0.35 and prior_default):
        return DecisionResult(
            tier="DECLINE",
            reason="High default probability or elevated risk with prior default on file.",
        )

    if prob_default >= 0.20 or prior_default or emp_length_missing:
        return DecisionResult(
            tier="MANUAL_REVIEW",
            reason="Borderline risk score, prior default history, or missing employment length.",
        )

    return DecisionResult(
        tier="APPROVE",
        reason="Low default risk (<20%) with clean history and verified employment.",
    )