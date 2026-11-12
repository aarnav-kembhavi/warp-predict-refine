"""Deterministic step-count controllers.

Controllers accept the feature vector from :mod:`wpr.eval.features` and do
not inspect generated images or ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch

from ..eval.features import FEATURE_NAMES


class Controller(Protocol):
    def step(self, features: torch.Tensor, state: "ControllerState | None" = None) -> int:
        ...


@dataclass
class ControllerState:
    frames_since_refresh: int = 0
    previous_steps: int = 10
    runtime_residual: float = 0.0


def _feature(features: torch.Tensor, name: str) -> float:
    if features.numel() != len(FEATURE_NAMES):
        raise ValueError(f"expected {len(FEATURE_NAMES)} features, got {features.numel()}")
    return float(features[FEATURE_NAMES.index(name)].item())


def steps_from_features(features: torch.Tensor, *, min_steps: int = 2, max_steps: int = 10) -> dict[str, float]:
    """Expose named feature values for logging and controller debugging."""
    if min_steps < 1 or max_steps < min_steps:
        raise ValueError("invalid step bounds")
    if features.numel() != len(FEATURE_NAMES):
        raise ValueError(f"expected {len(FEATURE_NAMES)} features, got {features.numel()}")
    return {name: float(value) for name, value in zip(FEATURE_NAMES, features.detach().cpu().tolist())}


@dataclass
class RuleController:
    """A transparent geometry rule with constructor-supplied thresholds.

    The defaults are deliberately conservative. They are configuration
    parameters, not fitted values; calibration must happen on training data.
    """

    min_steps: int = 2
    max_steps: int = 10
    valid_threshold: float = 0.9
    motion_threshold: float = 2.0
    edge_threshold: float = 0.15

    def __post_init__(self) -> None:
        if self.min_steps < 1 or self.max_steps < self.min_steps:
            raise ValueError("invalid step bounds")

    def step(self, features: torch.Tensor, state: ControllerState | None = None) -> int:
        values = steps_from_features(features, min_steps=self.min_steps, max_steps=self.max_steps)
        if values["frac_valid"] >= self.valid_threshold and values["motion_mean"] <= self.motion_threshold:
            chosen = self.min_steps
        elif values["frac_valid"] >= self.valid_threshold and values["depth_edge_density"] <= self.edge_threshold:
            chosen = max(self.min_steps, self.max_steps - 2)
        else:
            chosen = self.max_steps
        if state is not None:
            state.previous_steps = chosen
            state.frames_since_refresh = 0 if chosen == self.max_steps else state.frames_since_refresh + 1
        return chosen


@dataclass
class FeedbackController:
    """A feedback-only controller using the measured runtime residual.

    Geometry features are intentionally ignored. This provides the control
    baseline required by the plan.
    """

    target_seconds: float
    min_steps: int = 2
    max_steps: int = 10
    residual_tolerance: float = 0.05

    def __post_init__(self) -> None:
        if self.target_seconds <= 0:
            raise ValueError("target_seconds must be positive")
        if self.min_steps < 1 or self.max_steps < self.min_steps:
            raise ValueError("invalid step bounds")

    def step(self, features: torch.Tensor, state: ControllerState | None = None) -> int:
        values = steps_from_features(features, min_steps=self.min_steps, max_steps=self.max_steps)
        residual = values["runtime_residual"]
        previous = state.previous_steps if state is not None else self.max_steps
        if residual > self.residual_tolerance:
            chosen = max(self.min_steps, previous - 2)
        elif residual < -self.residual_tolerance:
            chosen = min(self.max_steps, previous + 2)
        else:
            chosen = previous
        if state is not None:
            state.previous_steps = chosen
        return chosen
