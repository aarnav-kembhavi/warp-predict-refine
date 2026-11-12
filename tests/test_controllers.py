import pytest
import torch

from wpr.control.controllers import ControllerState, FeedbackController, RuleController
from wpr.eval.features import FEATURE_NAMES


def features(**updates):
    values = torch.zeros(len(FEATURE_NAMES))
    defaults = {"frac_valid": 1.0, "motion_mean": 0.0, "depth_edge_density": 0.0, "runtime_residual": 0.0}
    defaults.update(updates)
    for name, value in defaults.items():
        values[FEATURE_NAMES.index(name)] = value
    return values


def test_rule_controller_selects_low_steps_for_static_valid_frame():
    state = ControllerState()
    controller = RuleController(min_steps=2, max_steps=10)
    assert controller.step(features(), state) == 2
    assert state.previous_steps == 2


def test_rule_controller_selects_full_steps_for_invalid_frame():
    controller = RuleController(min_steps=2, max_steps=10)
    assert controller.step(features(frac_valid=0.2, motion_mean=4.0)) == 10


def test_feedback_controller_moves_by_two_steps():
    state = ControllerState(previous_steps=6)
    controller = FeedbackController(target_seconds=1.0)
    assert controller.step(features(runtime_residual=0.2), state) == 4
    assert controller.step(features(runtime_residual=-0.2), state) == 6


def test_invalid_feature_length_is_rejected():
    with pytest.raises(ValueError):
        RuleController().step(torch.zeros(2))
