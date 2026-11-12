import torch

from wpr.eval.features import FEATURE_NAMES, frame_features
from wpr.reproject.reproject import GBuffer, REASON, WarpResult


def _warp():
    h, w = 4, 4
    reason = torch.zeros(h, w, dtype=torch.uint8)
    reason[0, 0] = REASON["sky"]
    reason[0, 1] = REASON["disoccluded"]
    reason[0, 2] = REASON["out_of_bounds"]
    return WarpResult(
        warped=torch.zeros(3, h, w),
        valid=reason == REASON["valid"],
        reason=reason,
        motion=torch.ones(h, w),
        depth_grad=torch.zeros(h, w),
        spec_risk=torch.ones(h, w),
        grid=torch.zeros(h, w, 2),
    )


def test_frame_features_has_frozen_order_and_state_values():
    pose = torch.eye(4, dtype=torch.float64)
    values = frame_features(_warp(), pose, pose, {"previous_steps": 4})
    assert len(FEATURE_NAMES) == 12
    assert values.shape == (len(FEATURE_NAMES),)
    assert values[FEATURE_NAMES.index("previous_steps")] == 4
    assert torch.isfinite(values).all()
