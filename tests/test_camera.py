"""Exact-answer tests for the camera conventions (see docs/CONVENTIONS.md, "Our conventions")."""

import numpy as np
import pytest

from wpr.raster import camera as cam


def test_look_at_maps_eye_to_origin_and_target_to_minus_z():
    eye = np.array([1.0, 2.0, 3.0])
    target = np.array([1.0, 2.0, -7.0])
    w2c = cam.look_at(eye, target)
    assert np.allclose(w2c @ np.append(eye, 1.0), [0, 0, 0, 1])
    # Target is 10 units straight ahead: camera looks down -Z.
    assert np.allclose(w2c @ np.append(target, 1.0), [0, 0, -10, 1])


def test_look_at_is_rigid_and_right_handed():
    w2c = cam.look_at([3, 1, 2], [0, 0.5, -1], up=(0, 1, 0))
    r = w2c[:3, :3]
    assert np.allclose(r @ r.T, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(r), 1.0)
    # World up projects to camera +Y (positive y component).
    assert (r @ np.array([0.0, 1.0, 0.0]))[1] > 0


def test_intrinsics_from_vertical_fov():
    k = cam.intrinsics(512, 512, fov_y_deg=90.0)
    # tan(45 deg) = 1, so fy = H/2.
    assert np.isclose(k[1, 1], 256.0)
    assert np.isclose(k[0, 0], 256.0)
    assert np.isclose(k[0, 2], 256.0) and np.isclose(k[1, 2], 256.0)


def test_project_center_and_corners():
    k = cam.intrinsics(512, 512, fov_y_deg=90.0)
    w2c = np.eye(4)
    pts = np.array(
        [
            [0.0, 0.0, -5.0],  # optical axis -> image centre
            [5.0, 5.0, -5.0],  # top right corner of the frustum (x right, y up)
            [-5.0, -5.0, -5.0],  # bottom left
        ]
    )
    uv, depth = cam.project(k, w2c, pts)
    assert np.allclose(depth, 5.0)
    assert np.allclose(uv[0], [256.0, 256.0])
    # v grows downward: +y in camera space is the top row (v = 0).
    assert np.allclose(uv[1], [512.0, 0.0])
    assert np.allclose(uv[2], [0.0, 512.0])


def test_unproject_inverts_project():
    rng = np.random.default_rng(0)
    k = cam.intrinsics(640, 480, fov_y_deg=60.0)
    w2c = cam.look_at([0.3, 1.7, 4.0], [0.0, 1.0, 0.0])
    pts = rng.uniform(-2, 2, size=(100, 3))
    uv, depth = cam.project(k, w2c, pts)
    front = depth > 0.1
    back = cam.unproject(k, w2c, uv[front], depth[front])
    assert np.allclose(back, pts[front], atol=1e-9)


def test_perspective_matrix_matches_pinhole_projection():
    w, h = 512, 384
    k = cam.intrinsics(w, h, fov_y_deg=50.0)
    near, far = 0.1, 100.0
    p = cam.perspective(k, w, h, near, far)
    pts_cam = np.array([[0.4, -0.2, -3.0, 1.0], [-1.0, 0.7, -20.0, 1.0]])
    clip = pts_cam @ p.T
    ndc = clip[:, :3] / clip[:, 3:4]
    # Viewport transform: NDC x in [-1,1] -> u in [0,w]; NDC y up -> v down.
    u = (ndc[:, 0] * 0.5 + 0.5) * w
    v = (1.0 - (ndc[:, 1] * 0.5 + 0.5)) * h
    uv, depth = cam.project(k, np.eye(4), pts_cam[:, :3])
    assert np.allclose(np.stack([u, v], axis=1), uv, atol=1e-9)
    # clip.w is linear view depth.
    assert np.allclose(clip[:, 3], depth)
    # Near and far planes map to NDC z = -1 and +1.
    zs = np.array([[0, 0, -near, 1.0], [0, 0, -far, 1.0]]) @ p.T
    assert np.allclose(zs[:, 2] / zs[:, 3], [-1.0, 1.0])


def test_slow_forward_trajectory_moves_along_view_direction():
    poses = cam.trajectory("slow_forward", eye=[0, 1.7, 0], forward=[1, 0, 0], n_frames=30)
    assert poses.shape == (30, 4, 4)
    eyes = np.stack([cam.camera_position(p) for p in poses])
    steps = np.diff(eyes, axis=0)
    # Constant step, purely along +X.
    assert np.allclose(steps, steps[0])
    assert steps[0, 0] > 0 and np.allclose(steps[0, 1:], 0)
    # Orientation never changes.
    assert np.allclose(poses[:, :3, :3], poses[0, :3, :3])


def test_static_trajectory_is_constant():
    poses = cam.trajectory("static", eye=[1, 1.7, 2], forward=[0, 0, -1], n_frames=10)
    assert np.allclose(poses, poses[0])
    assert np.allclose(cam.camera_position(poses[0]), [1, 1.7, 2])


def test_fast_turn_rotates_about_world_up_in_place():
    n = 31
    poses = cam.trajectory("fast_turn", eye=[0, 1.7, 0], forward=[1, 0, 0], n_frames=n)
    eyes = np.stack([cam.camera_position(p) for p in poses])
    assert np.allclose(eyes, eyes[0])  # pure rotation
    fwd = np.stack([-p[2, :3] for p in poses])  # OpenGL camera looks down -Z
    assert np.allclose(fwd[:, 1], 0)  # stays level
    yaw = np.degrees(np.arctan2(-fwd[:, 2], fwd[:, 0]))
    step = np.diff(yaw)
    assert np.allclose(step, cam.FAST_TURN_DEG_PER_FRAME)  # constant rate, counter clockwise seen from above


def test_unknown_trajectory_raises():
    with pytest.raises(KeyError):
        cam.trajectory("nope", eye=[0, 0, 0], forward=[1, 0, 0], n_frames=2)
